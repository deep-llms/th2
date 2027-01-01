"""P5' (P5c) 3-Call Heterogeneous Tri-Modal Workspace Network with Auxiliary Component Supervision,
`1 / sqrt(in)` Initialization, `n_train = 480k` Anti-Memorization Pool, and Fresh-ID Frequency-Table Evaluation.

Created per R57/14 (`temp/council/R57/14_gemini_p5mem.md`) & R60 follow-up WITHOUT modifying `scripts/p5b_workspace.py`:
  1. Preserves `scripts/p5b_workspace.py` Simulator & 3 Heterogeneous Expert Branches (`1 Geom + 1 Grid + 1 Sym`):
       - Imports `p5b_workspace` directly: strict 3-call budget (`3! = 6` schedules, `0 / 6` single schedule satisfies
         both Forward `Sym -> Geom -> Grid` and Inverse `Grid -> Geom -> Sym`), outer-box-only Forward Coulomb motion
         + nonlinear wall-blocked 2D reaction-diffusion, hidden direction token in `Sym` (`sym[:, 0] == TOK_START`),
         and exact `90 / 180 / 270 deg` synchronized OOD rotation invariance.
       - Supports all comparison arms with bit-identical shared initialization & batch stream:
           * `dot_router`    : 3 native experts (`GeomExpertEGNN`, `GridExpert2D`, `SymExpert1D`) on spherical `T_ws` bus
                               with detached schedule router `router_mlp(router_feat.detach())` over the 6 schedules.
           * `lookup_2sched` : Same 3 native experts + `T_ws` bus, 2-schedule table `(lookup_fwd_idx, lookup_inv_idx)`
                               keyed by observable sensor-flux energy `||grid[3]||_2 > 0` (default `(0, 1)`).
           * `fixed_single`  : Same 3 native experts + `T_ws` bus, single fixed 3-call schedule `fixed_sched_idx`.
           * `early_fusion`  : Monolithic 6-layer `EarlyFusion-1D` Transformer over `[12 Particle + 4 Sensor-Anchor +
                               64 Grid + 16 Sym = 96 tokens]`, matched in active depth (6 layers) & total parameters
                               (`4.655M` vs `4.689M` at `d = 192`; note `early_fusion` uses `0.9135` GFLOPs/sample vs
                               `0.4305-0.4309` GFLOPs/sample for 3-call workspace arms, i.e. `2.12x` more FLOPs/sample).
           * `dot_uniform6`  : Optional uniform-6-schedule diagnostic arm (final-checkpoint 6-schedule sweep).
  2. Small Shared Linear Auxiliary Component Head (`loss = 0.70 * CE_answer + 0.30 * L_aux_components`):
       - Attached identically onto the pre-head `2 * d` pooled representation in EVERY arm (`nn.Linear(2 * d, 34)`,
         `+13,090` params at `d = 192`, `< 0.35%`, active ONLY in training loss, unused at inference):
           * All scenes (`2` logits)     : `task_dir in {0, 1}`
           * Forward scenes (`20` logits): un-hashed diffused sensor physical bins `(bin_a[4], bin_b[3], bin_diff[6],
                                           bin_sum[3], bin_e4[4])` — verified to reconstruct 100% of Forward answers
                                           across all `qop in {0, 1, 2}` and invariant to `90/180/270 deg` rotations!
           * Inverse scenes (`12` logits): permutation- & rotation-invariant emitter physical components `(g_star[3],
                                           nb_grp[4], n_dir_bin[3], flux_cmp[2])` — verified to reconstruct 100% of
                                           Inverse answers across all `qop in {0, 1, 2}`!
  3. Proper `1 / sqrt(fan_in)` Initialization (`CrossWorkspaceAdapter` & All Modules):
       - Replaces the `std = 0.02` Bus variance bottleneck (`0.59%`/hop retention) with `1 / sqrt(in_features)` on
         `nn.Linear`, `1 / sqrt(fan_in)` on `nn.Conv2d`, and `1 / sqrt(emb_dim)` + `sqrt(emb_dim)` scaling on embeddings.
  4. R60-Scale Pool (`--n-train 480000` default) & `p5_u12_diag.py`-Style Fresh-ID vs Frequency-Table Evaluation:
       - Pre-generates SHA-256 verified `.npz` caches (`--prep-only --seeds 0,1,2 --n-train 480000 --workers 16`).
       - Evaluates `train_sample` (`4,096`), `id_dev` (`512`), and locked `fresh_id` (`4,096` fresh ID scenes) against
         the Laplace-smoothed `(task_dir, qop)` train frequency table (first `min(48000, n_train)` scenes, exact
         `scripts/p5_u12_diag.py` formula), reporting per-cell & aggregate `CE`, `EM`, and `qop=0` component marginals.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_THIS_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from scripts import p5b_workspace as p5b

EXP_GEOM = p5b.EXP_GEOM
EXP_GRID = p5b.EXP_GRID
EXP_SYM = p5b.EXP_SYM
EXP_NAMES = p5b.EXP_NAMES
ALL_6_SCHEDULES: Tuple[Tuple[int, int, int], ...] = p5b.ALL_6_SCHEDULES_3CALL
N_SCHEDULES = len(ALL_6_SCHEDULES)  # 6
SCHED_IDX_FWD_DEFAULT = 0  # (Sym, Geom, Grid)
SCHED_IDX_INV_DEFAULT = 1  # (Grid, Geom, Sym)

N_WS_SLOTS = 16
VOCAB_SYM = 24
LOCKED_P5C_DATA_SEED = 20270106
DEFAULT_N_TRAIN = 480000
DEFAULT_CACHE_DIR = os.path.join("temp", "p5c_runs", "cache")

ALL_ARMS: Tuple[str, ...] = (
    "dot_router",
    "lookup_2sched",
    "fixed_single",
    "early_fusion",
    "dot_uniform6",
)

# Auxiliary head output slices (`34` logits total):
#   0..2   (2) : task_dir in {0, 1}
#   2..6   (4) : fwd_bin_a in {0..3}
#   6..9   (3) : fwd_bin_b in {0..2}
#   9..15  (6) : fwd_bin_diff in {0..5}
#   15..18 (3) : fwd_bin_sum in {0..2}
#   18..22 (4) : fwd_bin_e4 in {0..3}
#   22..25 (3) : inv_g_star in {0..2}
#   25..29 (4) : inv_nb_grp in {0..3}
#   29..32 (3) : inv_n_dir_bin in {0..2}
#   32..34 (2) : inv_flux_cmp in {0..1}
AUX_SLICES_FWD: Tuple[Tuple[str, int, int], ...] = (
    ("fwd_bin_a", 2, 6),
    ("fwd_bin_b", 6, 9),
    ("fwd_bin_diff", 9, 15),
    ("fwd_bin_sum", 15, 18),
    ("fwd_bin_e4", 18, 22),
)
AUX_SLICES_INV: Tuple[Tuple[str, int, int], ...] = (
    ("inv_g_star", 22, 25),
    ("inv_nb_grp", 25, 29),
    ("inv_n_dir_bin", 29, 32),
    ("inv_flux_cmp", 32, 34),
)
AUX_TOTAL_LOGITS = 34
N_AUX_COLS = 9  # [fwd_a, fwd_b, fwd_diff, fwd_sum, fwd_e4, inv_g, inv_nb, inv_ndir, inv_flux]

_WORLD_CARDINAL_BEACONS = np.array(
    [[3.5, 0.0], [0.0, 3.5], [-3.5, 0.0], [0.0, -3.5]],
    dtype=np.float32,
)


# -----------------------------------------------------------------------------
# 1. Exact Physical Auxiliary Target Extraction & Dataset Caching (`n_train = 480k`)
# -----------------------------------------------------------------------------

def extract_p5b_aux_targets(sc: p5b.P5PrimeScene) -> np.ndarray:
    """Extract the 9 un-hashed intermediate physical component targets (`int64[9]`, inactive direction filled with `-100`)
    for a `p5b.P5PrimeScene` and assert 100% exact reconstruction of `sc.answer`!"""
    out = np.full(N_AUX_COLS, -100, dtype=np.int64)
    g_arg = int(sc.sym_tokens[1]) - p5b.TOK_GRP_BASE
    dir_id = int(sc.sym_tokens[2]) - p5b.TOK_DIR_BASE
    sens_a = int(sc.sym_tokens[3]) - p5b.TOK_SENS_BASE + 1
    sens_b = int(sc.sym_tokens[4]) - p5b.TOK_SENS_BASE + 1
    qop = int(sc.sym_tokens[5]) - p5b.TOK_QOP_BASE

    if sc.task_dir == 0:
        q_mod = sc.charge.copy()
        q_mod[sc.group == g_arg] *= -1
        ux, uy = p5b.DIR_VECTORS[dir_id]
        p_fin, v_fin = p5b.step_particles_outer_box_only(
            sc.pos, sc.vel, q_mod, ext_impulse_vec=(0.95 * ux, 0.95 * uy), n_substeps=2, dt=0.45
        )
        dep = p5b.deposit_charge_cloud_to_grid(p_fin, v_fin, q_mod, sc.cell_centers)
        phi = p5b.diffuse_nonlinear_through_walls(dep, sc.grid[0], sc.grid[1], n_steps=6)
        w_pot = 1.40 + 0.45 * sc.grid[1]
        mask_a = sc.grid[2] == float(sens_a)
        mask_b = sc.grid[2] == float(sens_b)
        r_a = float(np.sum(w_pot[mask_a] * phi[mask_a]))
        r_b = float(np.sum(w_pot[mask_b] * phi[mask_b]))
        e_ab = float(np.sum(np.abs(phi[mask_a | mask_b])))

        b_a, _ = p5b._bin_with_margin(r_a, p5b._FWD_RA_THRESH)         # 0..3
        b_b, _ = p5b._bin_with_margin(r_b, p5b._FWD_RB_THRESH)         # 0..2
        b_d, _ = p5b._bin_with_margin(r_a - r_b, p5b._FWD_DIFF_THRESH) # 0..5
        b_s, _ = p5b._bin_with_margin(r_a + r_b, p5b._FWD_SUM_THRESH)  # 0..2
        b_q, _ = p5b._bin_with_margin(e_ab, p5b._FWD_E_QUART)          # 0..3

        if qop == 0:
            rec_ans = (3 * b_a + b_b) % p5b.N_ANS_CLASSES
        elif qop == 1:
            rec_ans = (2 * b_d + (1 if b_q >= 2 else 0)) % p5b.N_ANS_CLASSES
        else:
            rec_ans = (4 * b_s + b_q) % p5b.N_ANS_CLASSES
        assert rec_ans == int(sc.answer), f"Fwd aux reconstruction mismatch: {rec_ans} != {sc.answer}"
        out[0:5] = (b_a, b_b, b_d, b_s, b_q)
        return out

    # Inverse (`task_dir == 1`)
    post_pos, _ = p5b.step_particles_outer_box_only(
        sc.pos, sc.vel, sc.charge, ext_impulse_vec=(0.0, 0.0), n_substeps=1, dt=0.42
    )
    best_i = int(sc.true_emitter)
    assert 0 <= best_i < p5b.N_PARTICLES
    ux, uy = p5b.DIR_VECTORS[dir_id]
    p_star = post_pos[best_i]
    g_star = int(sc.group[best_i])

    n_dir = 0
    best_nb = -1
    best_nb_d2 = 1e18
    for j in range(p5b.N_PARTICLES):
        if j == best_i:
            continue
        dx = float(post_pos[j, 0] - p_star[0])
        dy = float(post_pos[j, 1] - p_star[1])
        proj = dx * ux + dy * uy
        if int(sc.group[j]) == g_arg and proj > 0.05:
            n_dir += 1
        if proj > 0.05:
            d2 = dx * dx + dy * dy
            if d2 < best_nb_d2:
                best_nb_d2 = d2
                best_nb = j

    nb_grp = int(sc.group[best_nb]) if best_nb >= 0 else 3  # 0..3
    n_dir_bin = min(n_dir, 2)                               # 0..2
    stripped = np.abs(sc.grid[3] - 0.32 * sc.grid[1])
    flux_a = float(np.sum(stripped[sc.grid[2] == float(sens_a)]))
    flux_b = float(np.sum(stripped[sc.grid[2] == float(sens_b)]))
    flux_cmp = 1 if flux_a >= flux_b else 0                 # 0..1

    if qop == 0:
        rec_ans = (4 * g_star + 2 * min(n_dir_bin, 1) + flux_cmp) % p5b.N_ANS_CLASSES
    elif qop == 1:
        rec_ans = (3 * nb_grp + n_dir_bin) % p5b.N_ANS_CLASSES
    else:
        rec_ans = (4 * ((g_star + g_arg) % 3) + 2 * min(n_dir_bin, 1) + flux_cmp) % p5b.N_ANS_CLASSES
    assert rec_ans == int(sc.answer), f"Inv aux reconstruction mismatch: {rec_ans} != {sc.answer}"
    out[5:9] = (g_star, nb_grp, n_dir_bin, flux_cmp)
    return out


def _pack_p5b_scenes(scenes: Sequence[p5b.P5PrimeScene], base_scene_ids: Sequence[int]) -> Dict[str, np.ndarray]:
    n = len(scenes)
    pos = np.zeros((n, p5b.N_PARTICLES, 2), dtype=np.float32)
    vel = np.zeros((n, p5b.N_PARTICLES, 2), dtype=np.float32)
    charge = np.zeros((n, p5b.N_PARTICLES), dtype=np.int8)
    group = np.zeros((n, p5b.N_PARTICLES), dtype=np.int8)
    grid = np.zeros((n, 4, p5b.GRID_SIZE, p5b.GRID_SIZE), dtype=np.float32)
    sym = np.zeros((n, p5b.SYM_LEN), dtype=np.int16)
    anchors = np.zeros((n, p5b.N_SENSORS, 2), dtype=np.float32)
    task_dir = np.zeros(n, dtype=np.int8)
    answer = np.zeros(n, dtype=np.int16)
    aux_targets = np.full((n, N_AUX_COLS), -100, dtype=np.int16)
    scene_id = np.asarray(base_scene_ids, dtype=np.int64)

    for i, sc in enumerate(scenes):
        pos[i] = sc.pos.astype(np.float32)
        vel[i] = sc.vel.astype(np.float32)
        charge[i] = sc.charge.astype(np.int8)
        group[i] = sc.group.astype(np.int8)
        grid[i] = sc.grid.astype(np.float32)
        sym[i] = sc.sym_tokens.astype(np.int16)
        anchors[i] = sc.sensor_anchors.astype(np.float32)
        task_dir[i] = int(sc.task_dir)
        answer[i] = int(sc.answer)
        aux_targets[i] = extract_p5b_aux_targets(sc).astype(np.int16)

    return {
        "pos": pos,
        "vel": vel,
        "charge": charge,
        "group": group,
        "grid": grid,
        "sym": sym,
        "sensor_anchors": anchors,
        "task_dir": task_dir,
        "answer": answer,
        "aux_targets": aux_targets,
        "base_scene_id": scene_id,
    }


def _get_mp_context():
    if torch.cuda.is_initialized():
        return mp.get_context("spawn")
    main_mod = sys.modules.get("__main__")
    if getattr(main_mod, "__file__", None) and "forkserver" in mp.get_all_start_methods():
        return mp.get_context("forkserver")
    return mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")


def _gen_p5c_chunk_worker(args: Tuple[int, int, int, int, int, bool]) -> Tuple[int, Dict[str, np.ndarray]]:
    """Deterministic per-index SeedSequence worker so `workers=1..N` match bit-for-bit!"""
    split_tag, start_i, end_i, data_seed, run_seed, expand_ood_rotations = args
    scenes: List[p5b.P5PrimeScene] = []
    base_ids: List[int] = []

    for glob_i in range(start_i, end_i):
        rng_i = np.random.default_rng(
            np.random.SeedSequence([int(split_tag), int(data_seed), int(run_seed), int(glob_i)])
        )
        t_dir = glob_i % 2
        sc0 = p5b.generate_p5b_scene(t_dir, rng_i, horizontal_0deg=True)
        if expand_ood_rotations:
            for k_rot in (1, 2, 3):
                scenes.append(p5b.rotate_scene_synchronized(sc0, k_rot))
                base_ids.append(glob_i)
        else:
            scenes.append(sc0)
            base_ids.append(glob_i)

    return start_i, _pack_p5b_scenes(scenes, base_ids)


def generate_p5c_dataset(
    split_tag: int,
    n_base_scenes: int,
    data_seed: int = LOCKED_P5C_DATA_SEED,
    run_seed: int = 0,
    expand_ood_rotations: bool = False,
    workers: int = 1,
) -> Dict[str, np.ndarray]:
    n_workers = max(1, int(workers))
    if n_workers == 1 or n_base_scenes <= 16:
        _, out = _gen_p5c_chunk_worker((split_tag, 0, n_base_scenes, data_seed, run_seed, expand_ood_rotations))
        return out

    n_procs = min(n_workers, n_base_scenes)
    n_chunks = min(n_procs * 4, n_base_scenes)
    bounds = np.linspace(0, n_base_scenes, n_chunks + 1, dtype=np.int64)
    tasks = [
        (split_tag, int(bounds[k]), int(bounds[k + 1]), int(data_seed), int(run_seed), expand_ood_rotations)
        for k in range(n_chunks)
        if int(bounds[k + 1]) > int(bounds[k])
    ]
    ctx = _get_mp_context()
    with ctx.Pool(processes=n_procs) as pool:
        parts = pool.map(_gen_p5c_chunk_worker, tasks)
    parts.sort(key=lambda x: x[0])
    keys = list(parts[0][1].keys())
    return {k: np.concatenate([p[1][k] for p in parts], axis=0) for k in keys}


def compute_arrays_sha256(arrays: Dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for key in sorted(arrays.keys()):
        arr = np.ascontiguousarray(arrays[key])
        h.update(f"{key}:{arr.dtype.str}:{arr.shape}:".encode("utf-8"))
        h.update(memoryview(arr))
    return h.hexdigest()


def compute_p5c_lock_sha256(data_seed: int = LOCKED_P5C_DATA_SEED) -> str:
    h = hashlib.sha256()
    h.update(json.dumps({"schedules": [list(s) for s in ALL_6_SCHEDULES], "seed": data_seed}).encode("utf-8"))
    probe = generate_p5c_dataset(9901, n_base_scenes=4, data_seed=data_seed, run_seed=0, expand_ood_rotations=True, workers=1)
    h.update(compute_arrays_sha256(probe).encode("utf-8"))
    return h.hexdigest()[:16]


def save_verified_npz(path: str, arrays: Dict[str, np.ndarray], meta: Dict) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sha = compute_arrays_sha256(arrays)
    full_meta = dict(meta, payload_sha256=sha)
    disk = dict(arrays)
    disk["__meta_json__"] = np.array(json.dumps(full_meta, sort_keys=True))
    tmp = f"{path}.tmp.{os.getpid()}.npz"
    np.savez(tmp, **disk)
    os.replace(tmp, path)
    return sha


def load_verified_npz(path: str, expected: Dict) -> Tuple[Dict[str, np.ndarray], Dict]:
    with np.load(path, allow_pickle=False) as zf:
        if "__meta_json__" not in zf.files:
            raise ValueError(f"Missing __meta_json__ in {path}")
        meta = json.loads(str(zf["__meta_json__"].item()))
        for k, v in expected.items():
            if meta.get(k) != v:
                raise ValueError(f"Cache mismatch on {k} in {path}: expected {v!r}, got {meta.get(k)!r}")
        arrays = {k: zf[k] for k in zf.files if k != "__meta_json__"}
    if compute_arrays_sha256(arrays) != meta.get("payload_sha256"):
        raise ValueError(f"Corrupted payload SHA-256 in {path}")
    return arrays, meta


def prepare_or_load_p5c_caches(
    seed: int,
    n_train: int = DEFAULT_N_TRAIN,
    n_id_dev: int = 512,
    n_ood_dev_base: int = 256,
    n_id_test: int = 512,
    n_ood_test_base: int = 512,
    n_fresh_id: int = 4096,
    data_seed: int = LOCKED_P5C_DATA_SEED,
    cache_dir: str = DEFAULT_CACHE_DIR,
    workers: int = 16,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, np.ndarray]], Dict]:
    t0 = time.time()
    p5c_lock = compute_p5c_lock_sha256(data_seed)

    ev_exp = {
        "kind": "p5c_eval_sets",
        "p5c_lock_sha256": p5c_lock,
        "n_id_dev": n_id_dev,
        "n_ood_dev_base": n_ood_dev_base,
        "n_id_test": n_id_test,
        "n_ood_test_base": n_ood_test_base,
        "n_fresh_id": n_fresh_id,
    }
    sub_names = ("id_dev", "ood_dev", "id_test", "ood_test", "fresh_id")
    ev_hit = False
    if cache_dir:
        efname = (
            f"eval_sets_{p5c_lock}.npz"
            if (n_id_dev, n_ood_dev_base, n_id_test, n_ood_test_base, n_fresh_id) == (512, 256, 512, 512, 4096)
            else f"eval_sets_{n_id_dev}_{n_ood_dev_base}_{n_id_test}_{n_ood_test_base}_{n_fresh_id}_{p5c_lock}.npz"
        )
        epath = os.path.join(cache_dir, efname)
        if os.path.exists(epath):
            flat, emeta = load_verified_npz(epath, ev_exp)
            eval_sets: Optional[Dict[str, Dict[str, np.ndarray]]] = {sn: {} for sn in sub_names}
            for k, arr in flat.items():
                sn, f = k.split("__", 1)
                eval_sets[sn][f] = arr
            ev_sha = emeta["payload_sha256"]
            ev_hit = True
        else:
            eval_sets = None
    else:
        epath = ""
        eval_sets = None

    if eval_sets is None:
        eval_sets = {
            "id_dev": generate_p5c_dataset(2201, n_id_dev, data_seed, 71, expand_ood_rotations=False, workers=workers),
            "ood_dev": generate_p5c_dataset(2202, n_ood_dev_base, data_seed, 72, expand_ood_rotations=True, workers=workers),
            "id_test": generate_p5c_dataset(3301, n_id_test, data_seed, 81, expand_ood_rotations=False, workers=workers),
            "ood_test": generate_p5c_dataset(3302, n_ood_test_base, data_seed, 82, expand_ood_rotations=True, workers=workers),
            "fresh_id": generate_p5c_dataset(4401, n_fresh_id, data_seed, 9071, expand_ood_rotations=False, workers=workers),
        }
        flat_ev = {f"{sn}__{f}": arr for sn, d in eval_sets.items() for f, arr in d.items()}
        ev_sha = save_verified_npz(epath, flat_ev, ev_exp) if epath else compute_arrays_sha256(flat_ev)

    tr_exp = {
        "kind": "p5c_train",
        "p5c_lock_sha256": p5c_lock,
        "seed": int(seed),
        "n_train": int(n_train),
    }
    tr_hit = False
    if cache_dir:
        tfname = f"train_s{seed}_n{n_train}_{p5c_lock}.npz"
        tpath = os.path.join(cache_dir, tfname)
        if os.path.exists(tpath):
            train_ds, tmeta = load_verified_npz(tpath, tr_exp)
            tr_sha = tmeta["payload_sha256"]
            tr_hit = True
        else:
            train_ds = None
    else:
        tpath = ""
        train_ds = None

    if train_ds is None:
        train_ds = generate_p5c_dataset(1101, n_train, data_seed, 100 + seed, expand_ood_rotations=False, workers=workers)
        tr_sha = save_verified_npz(tpath, train_ds, tr_exp) if tpath else compute_arrays_sha256(train_ds)

    info = {
        "p5c_lock_sha256": p5c_lock,
        "train_cache_hit": tr_hit,
        "train_cache_path": tpath,
        "train_payload_sha256": tr_sha,
        "eval_cache_hit": ev_hit,
        "eval_cache_path": epath,
        "eval_payload_sha256": ev_sha,
        "elapsed_sec": round(time.time() - t0, 3),
    }
    return train_ds, eval_sets, info


# -----------------------------------------------------------------------------
# 2. 3 Native Experts + Global Workspace Bus + Shared Aux Head + `1 / sqrt(in)` Init
# -----------------------------------------------------------------------------

@dataclass
class P5cConfig:
    arm: str = "dot_router"  # 'dot_router' | 'lookup_2sched' | 'fixed_single' | 'early_fusion' | 'dot_uniform6'
    d: int = 192
    heads: int = 6
    head_dim: int = 32
    ff: int = 512
    fixed_sched_idx: int = SCHED_IDX_FWD_DEFAULT
    lookup_fwd_idx: int = SCHED_IDX_FWD_DEFAULT
    lookup_inv_idx: int = SCHED_IDX_INV_DEFAULT


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * (x.float() * rms).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d, ff, bias=False)
        self.up_proj = nn.Linear(d, ff, bias=False)
        self.down_proj = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class CrossWorkspaceAdapter(nn.Module):
    """Bidirectional read/write interface between native tokens H_m (B, N_m, d) and Workspace Bus U (B, 16, d),
    initialized with `1 / sqrt(in_features)` so cross-modal signals preserve O(1) variance across every hop!"""

    def __init__(self, d: int, heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.norm_m = RMSNorm(d)
        self.norm_u1 = RMSNorm(d)
        self.q_m = nn.Linear(d, heads * head_dim, bias=False)
        self.kv_u = nn.Linear(d, 2 * heads * head_dim, bias=False)
        self.o_m = nn.Linear(heads * head_dim, d, bias=False)

        self.norm_u2 = RMSNorm(d)
        self.norm_m2 = RMSNorm(d)
        self.q_u = nn.Linear(d, heads * head_dim, bias=False)
        self.kv_m = nn.Linear(d, 2 * heads * head_dim, bias=False)
        self.o_u = nn.Linear(heads * head_dim, d, bias=False)
        self.ws_mlp_norm = RMSNorm(d)
        self.ws_mlp = SwiGLU(d, 2 * d)

    def read_from_bus(self, h_m: torch.Tensor, u_ws: torch.Tensor) -> torch.Tensor:
        b, nm, _ = h_m.shape
        nw = u_ws.shape[1]
        q = self.q_m(self.norm_m(h_m)).view(b, nm, self.heads, self.head_dim).transpose(1, 2)
        kv = self.kv_u(self.norm_u1(u_ws)).view(b, nw, 2, self.heads, self.head_dim)
        k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return h_m + self.o_m(out.transpose(1, 2).contiguous().view(b, nm, self.heads * self.head_dim))

    def write_to_bus(self, u_ws: torch.Tensor, h_m_updated: torch.Tensor) -> torch.Tensor:
        b, nw, _ = u_ws.shape
        nm = h_m_updated.shape[1]
        q = self.q_u(self.norm_u2(u_ws)).view(b, nw, self.heads, self.head_dim).transpose(1, 2)
        kv = self.kv_m(self.norm_m2(h_m_updated)).view(b, nm, 2, self.heads, self.head_dim)
        k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        u_mid = u_ws + self.o_u(out.transpose(1, 2).contiguous().view(b, nw, self.heads * self.head_dim))
        return (u_mid - u_ws) + self.ws_mlp(self.ws_mlp_norm(u_mid))


class GeomExpertEGNN(nn.Module):
    """SE(2)-Equivariant EGNN Expert over 20 geometric nodes (12 particles + 4 sensor centroids + 4 world beacons)."""

    def __init__(self, cfg: P5cConfig):
        super().__init__()
        d = cfg.d
        self.bus_io = CrossWorkspaceAdapter(d, cfg.heads, cfg.head_dim)
        self.n_layers = 2
        self.edge_norms = nn.ModuleList([RMSNorm(2 * d + 4) for _ in range(self.n_layers)])
        self.edge_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * d + 4, d),
                    nn.SiLU(),
                    nn.Linear(d, d),
                    nn.SiLU(),
                )
                for _ in range(self.n_layers)
            ]
        )
        self.coord_weights = nn.ModuleList([nn.Linear(d, 1, bias=False) for _ in range(self.n_layers)])
        self.node_norms = nn.ModuleList([RMSNorm(d) for _ in range(self.n_layers)])
        self.node_mlps = nn.ModuleList([SwiGLU(d, cfg.ff) for _ in range(self.n_layers)])

    def forward(
        self,
        h_geom: torch.Tensor,
        x_geom: torch.Tensor,
        v_geom: torch.Tensor,
        is_particle_mask: torch.Tensor,
        u_ws: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.bus_io.read_from_bus(h_geom, u_ws)
        x = x_geom
        v = v_geom
        n_nodes = h.shape[1]

        for l_idx in range(self.n_layers):
            dx = x.unsqueeze(2) - x.unsqueeze(1)
            dist2 = (dx * dx).sum(dim=-1, keepdim=True)
            inv_r = torch.rsqrt(dist2 + 0.25)
            dx_unit = dx * inv_r
            rad_vi = (dx_unit * v.unsqueeze(2)).sum(dim=-1, keepdim=True)
            rad_vj = (dx_unit * v.unsqueeze(1)).sum(dim=-1, keepdim=True)
            v_norm2 = (v * v).sum(dim=-1, keepdim=True).unsqueeze(2).expand(-1, -1, n_nodes, -1)

            hi = h.unsqueeze(2).expand(-1, -1, n_nodes, -1)
            hj = h.unsqueeze(1).expand(-1, n_nodes, -1, -1)
            edge_in = torch.cat([hi, hj, dist2 * 0.1, inv_r, rad_vi, rad_vj + 0.1 * v_norm2], dim=-1)
            m_ij = self.edge_mlps[l_idx](self.edge_norms[l_idx](edge_in))

            f_coef = torch.tanh(self.coord_weights[l_idx](m_ij)) * inv_r
            f_vec = (f_coef * dx).mean(dim=2)
            pmask = is_particle_mask.to(v.dtype)
            v = v + pmask * (0.35 * f_vec)
            x = x + pmask * (0.35 * v)

            h = h + m_ij.mean(dim=2)
            h = h + self.node_mlps[l_idx](self.node_norms[l_idx](h))

        delta_ws = self.bus_io.write_to_bus(u_ws, h)
        return h, x, v, delta_ws


class GridExpert2D(nn.Module):
    """2D Grid Expert over 8x8 = 64 cells using 2D Conv + Isotropic Euclidean-Distance Spatial Attention."""

    def __init__(self, cfg: P5cConfig):
        super().__init__()
        d = cfg.d
        self.heads = cfg.heads
        self.head_dim = cfg.head_dim
        self.bus_io = CrossWorkspaceAdapter(d, cfg.heads, cfg.head_dim)
        self.n_layers = 2

        self.conv_norms = nn.ModuleList([RMSNorm(d) for _ in range(self.n_layers)])
        self.convs = nn.ModuleList([nn.Conv2d(d, d, kernel_size=3, padding=1, groups=d, bias=False) for _ in range(self.n_layers)])
        self.pw = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(self.n_layers)])

        self.attn_norms = nn.ModuleList([RMSNorm(d) for _ in range(self.n_layers)])
        self.qkv = nn.ModuleList([nn.Linear(d, 3 * cfg.heads * cfg.head_dim, bias=False) for _ in range(self.n_layers)])
        self.o_proj = nn.ModuleList([nn.Linear(cfg.heads * cfg.head_dim, d, bias=False) for _ in range(self.n_layers)])
        self.dist_scale = nn.Parameter(torch.full((self.n_layers, cfg.heads), -0.25))
        self.dist_scale._no_weight_decay = True

        self.mlp_norms = nn.ModuleList([RMSNorm(d) for _ in range(self.n_layers)])
        self.mlps = nn.ModuleList([SwiGLU(d, cfg.ff) for _ in range(self.n_layers)])

        centers = torch.as_tensor(p5b._BASE_CELL_CENTERS.reshape(64, 2), dtype=torch.float32)
        dist_mat = torch.cdist(centers, centers, p=2.0)
        self.register_buffer("grid_dist_mat", dist_mat.view(1, 1, 64, 64), persistent=False)

    def forward(self, h_grid: torch.Tensor, u_ws: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, n, d = h_grid.shape
        h = self.bus_io.read_from_bus(h_grid, u_ws)

        for l_idx in range(self.n_layers):
            c_in = self.conv_norms[l_idx](h).transpose(1, 2).contiguous().view(b, d, p5b.GRID_SIZE, p5b.GRID_SIZE)
            c_out = self.convs[l_idx](c_in).view(b, d, n).transpose(1, 2).contiguous()
            h = h + self.pw[l_idx](F.silu(c_out))

            qkv = self.qkv[l_idx](self.attn_norms[l_idx](h)).view(b, n, 3, self.heads, self.head_dim)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            bias = (self.dist_scale[l_idx].view(1, self.heads, 1, 1) * self.grid_dist_mat).to(q.dtype)
            att = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            h = h + self.o_proj[l_idx](att.transpose(1, 2).contiguous().view(b, n, self.heads * self.head_dim))
            h = h + self.mlps[l_idx](self.mlp_norms[l_idx](h))

        delta_ws = self.bus_io.write_to_bus(u_ws, h)
        return h, delta_ws


class SymExpert1D(nn.Module):
    """1D Symbolic Transformer Expert over 16 unified symbolic tokens (zero explicit direction flag!) with 1D RoPE."""

    def __init__(self, cfg: P5cConfig, max_len: int = p5b.SYM_LEN):
        super().__init__()
        d = cfg.d
        self.heads = cfg.heads
        self.head_dim = cfg.head_dim
        self.bus_io = CrossWorkspaceAdapter(d, cfg.heads, cfg.head_dim)
        self.n_layers = 2

        self.attn_norms = nn.ModuleList([RMSNorm(d) for _ in range(self.n_layers)])
        self.qkv = nn.ModuleList([nn.Linear(d, 3 * cfg.heads * cfg.head_dim, bias=False) for _ in range(self.n_layers)])
        self.o_proj = nn.ModuleList([nn.Linear(cfg.heads * cfg.head_dim, d, bias=False) for _ in range(self.n_layers)])
        self.mlp_norms = nn.ModuleList([RMSNorm(d) for _ in range(self.n_layers)])
        self.mlps = nn.ModuleList([SwiGLU(d, cfg.ff) for _ in range(self.n_layers)])

        inv = 1.0 / (1000.0 ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
        ang = torch.arange(max_len, dtype=torch.float32).unsqueeze(1) * inv.unsqueeze(0)
        ang = torch.cat([ang, ang], dim=-1)
        self.register_buffer("cos_buf", ang.cos().view(1, 1, max_len, cfg.head_dim), persistent=False)
        self.register_buffer("sin_buf", ang.sin().view(1, 1, max_len, cfg.head_dim), persistent=False)

    def _rope(self, z: torch.Tensor) -> torch.Tensor:
        t = z.shape[2]
        cos = self.cos_buf[:, :, :t, :].to(z.dtype)
        sin = self.sin_buf[:, :, :t, :].to(z.dtype)
        half = self.head_dim // 2
        rot = torch.cat([-z[..., half:], z[..., :half]], dim=-1)
        return z * cos + rot * sin

    def forward(self, h_sym: torch.Tensor, u_ws: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, d = h_sym.shape
        h = self.bus_io.read_from_bus(h_sym, u_ws)
        for l_idx in range(self.n_layers):
            qkv = self.qkv[l_idx](self.attn_norms[l_idx](h)).view(b, t, 3, self.heads, self.head_dim)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            q, k = self._rope(q), self._rope(k)
            att = F.scaled_dot_product_attention(q, k, v)
            h = h + self.o_proj[l_idx](att.transpose(1, 2).contiguous().view(b, t, self.heads * self.head_dim))
            h = h + self.mlps[l_idx](self.mlp_norms[l_idx](h))

        delta_ws = self.bus_io.write_to_bus(u_ws, h)
        return h, delta_ws


def _compute_early_fusion_ff(d: int, target_params: int, n_layers: int = 6) -> int:
    """Match 6-layer EarlyFusion-1D total parameters closely (< 2% diff) to 3-call DOT-Workspace."""
    non_ff = 165000 + n_layers * (4 * d * d + 2 * d)
    rem = max(d * n_layers * 3, target_params - non_ff)
    ff = round((rem / float(n_layers)) / (3.0 * d) / 16.0) * 16
    return max(256, int(ff))


class P5cWorkspaceModel(nn.Module):
    """3-call P5' Tri-Modal Global Workspace Model & EarlyFusion-1D with:
      - `1 / sqrt(in)` initialization across all modules (including `CrossWorkspaceAdapter`),
      - identical small linear `aux_head` (`2*d -> 34`) on `pooled` in EVERY arm for intermediate physical supervision."""

    def __init__(self, cfg: P5cConfig, target_ef_params: int = 4650000):
        super().__init__()
        if cfg.arm not in ALL_ARMS:
            raise ValueError(f"Unknown arm: {cfg.arm}")
        self.cfg = cfg
        d = cfg.d

        self.part_charge_emb = nn.Embedding(3, d // 2)
        self.part_group_emb = nn.Embedding(4, d // 2)
        self.node_role_emb = nn.Embedding(9, d)
        self.grid_proj = nn.Linear(10, d)
        self.sym_emb = nn.Embedding(VOCAB_SYM, d)
        self.pool_norm = RMSNorm(2 * d)
        self.head = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.SiLU(),
            nn.Linear(d, p5b.N_ANS_CLASSES),
        )
        self.aux_head = nn.Linear(2 * d, AUX_TOTAL_LOGITS)

        self.register_buffer("beacons_xy", torch.as_tensor(_WORLD_CARDINAL_BEACONS, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "cell_centers_flat",
            torch.as_tensor(p5b._BASE_CELL_CENTERS.reshape(64, 2), dtype=torch.float32),
            persistent=False,
        )

        rng_common = torch.get_rng_state()
        if cfg.arm != "early_fusion":
            self.ws_init_slots = nn.Parameter(torch.zeros(1, N_WS_SLOTS, d))
            self.ws_init_slots._no_weight_decay = True
            self.ws_seed_proj = nn.Linear(3 * d, d, bias=False)

            self.norm_w0_in = RMSNorm(d)
            self.w_anchor_in = nn.Linear(d, d, bias=False)
            self.norm_ws_in = RMSNorm(d)

            self.norm_w0_out = RMSNorm(d)
            self.w_anchor_out = nn.Linear(d, d, bias=False)
            self.norm_ws_out = RMSNorm(d)

            self.geom_expert = GeomExpertEGNN(cfg)
            self.grid_expert = GridExpert2D(cfg)
            self.sym_expert = SymExpert1D(cfg)
            self.alpha = nn.Parameter(torch.ones(3, d))
            self.alpha._no_weight_decay = True

            rng_after_ws = torch.get_rng_state()
            if cfg.arm == "dot_router":
                # Detached schedule router over the 6 3-call schedules (includes non-canceling grid spatial RMS feature)
                self.router_norm = RMSNorm(5 * d)
                self.router_mlp = nn.Sequential(
                    nn.Linear(5 * d, d),
                    nn.SiLU(),
                    nn.Linear(d, N_SCHEDULES),
                )
            else:
                self.router_norm = None
                self.router_mlp = None
            self.ef_ff = 0
            torch.set_rng_state(rng_after_ws)
        else:
            self.ef_part_kin_proj = nn.Linear(4, d)
            self.ef_slot_emb = nn.Parameter(torch.zeros(1, 96, d))
            self.ef_slot_emb._no_weight_decay = True
            n_ef_layers = 6  # matches 3 expert calls x 2 layers = 6 active layers!
            ef_ff = _compute_early_fusion_ff(d, target_params=target_ef_params, n_layers=n_ef_layers)
            self.ef_ff = int(ef_ff)
            self.ef_attn_norms = nn.ModuleList([RMSNorm(d) for _ in range(n_ef_layers)])
            self.ef_qkv = nn.ModuleList([nn.Linear(d, 3 * cfg.heads * cfg.head_dim, bias=False) for _ in range(n_ef_layers)])
            self.ef_o = nn.ModuleList([nn.Linear(cfg.heads * cfg.head_dim, d, bias=False) for _ in range(n_ef_layers)])
            self.ef_mlp_norms = nn.ModuleList([RMSNorm(d) for _ in range(n_ef_layers)])
            self.ef_mlps = nn.ModuleList([SwiGLU(d, ef_ff) for _ in range(n_ef_layers)])
            self.ef_final_norm = RMSNorm(d)
            self.router_norm = None
            self.router_mlp = None

        self._init_weights(rng_common)

    @staticmethod
    def _init_module_1_over_sqrt_in(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=1.0 / math.sqrt(m.in_features))
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            fan_in = m.weight.shape[1] * m.weight.shape[2] * m.weight.shape[3]
            nn.init.normal_(m.weight, std=1.0 / math.sqrt(max(1, fan_in)))
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=1.0 / math.sqrt(m.embedding_dim))

    def _init_weights(self, rng_common: torch.Tensor) -> None:
        torch.set_rng_state(rng_common)
        common_roots = [
            self.part_charge_emb,
            self.part_group_emb,
            self.node_role_emb,
            self.grid_proj,
            self.sym_emb,
            self.head,
            self.aux_head,
        ]
        for root in common_roots:
            for m in root.modules():
                self._init_module_1_over_sqrt_in(m)

        if self.cfg.arm != "early_fusion":
            ws_roots = [
                self.ws_seed_proj,
                self.w_anchor_in,
                self.w_anchor_out,
                self.geom_expert,
                self.grid_expert,
                self.sym_expert,
            ]
            for root in ws_roots:
                for m in root.modules():
                    self._init_module_1_over_sqrt_in(m)
            nn.init.normal_(self.ws_init_slots, std=1.0 / math.sqrt(self.cfg.d))
            # Zero-init workspace anchors (like SandT) so step 0 starts at clean normalized bus state,
            # while CrossWorkspaceAdapter keeps full `1 / sqrt(in_features)` variance propagation!
            nn.init.zeros_(self.w_anchor_in.weight)
            nn.init.zeros_(self.w_anchor_out.weight)
            # Keep coordinate-step weights gentle at step 0 while scaling by 1/sqrt(d)
            for cw in self.geom_expert.coord_weights:
                nn.init.normal_(cw.weight, std=0.05 / math.sqrt(self.cfg.d))

            if self.router_mlp is not None:
                rng_snap = torch.get_rng_state()
                for m in self.router_mlp.modules():
                    self._init_module_1_over_sqrt_in(m)
                torch.set_rng_state(rng_snap)
        else:
            for root in [self.ef_part_kin_proj, self.ef_qkv, self.ef_o, self.ef_mlps]:
                for m in root.modules():
                    self._init_module_1_over_sqrt_in(m)
            nn.init.normal_(self.ef_slot_emb, std=1.0 / math.sqrt(self.cfg.d))

    @staticmethod
    def _unit_rms(x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        return (x.float() * rms).to(x.dtype)

    def _encode_modalities(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        charge: torch.Tensor,
        group: torch.Tensor,
        grid: torch.Tensor,
        sym: torch.Tensor,
        sensor_anchors: torch.Tensor,
    ):
        b = pos.shape[0]
        dev = pos.device
        d = self.cfg.d
        scale_half = math.sqrt(d // 2)
        scale_d = math.sqrt(d)

        c_idx = (charge.long() + 1).clamp(0, 2)
        p_feat = torch.cat(
            [self.part_charge_emb(c_idx) * scale_half, self.part_group_emb(group.long()) * scale_half],
            dim=-1,
        )
        p_roles = torch.zeros((b, 12), dtype=torch.long, device=dev)
        h_part = p_feat + self.node_role_emb(p_roles) * scale_d

        s_roles = torch.arange(1, 5, dtype=torch.long, device=dev).unsqueeze(0).expand(b, 4)
        b_roles = torch.arange(5, 9, dtype=torch.long, device=dev).unsqueeze(0).expand(b, 4)
        non_p_base = torch.cat(
            [
                self.part_charge_emb(torch.ones((b, 8), dtype=torch.long, device=dev)) * scale_half,
                self.part_group_emb(torch.full((b, 8), 3, dtype=torch.long, device=dev)) * scale_half,
            ],
            dim=-1,
        )
        h_geom = torch.cat([h_part, non_p_base + self.node_role_emb(torch.cat([s_roles, b_roles], dim=1)) * scale_d], dim=1)
        beacons_b = self.beacons_xy.unsqueeze(0).expand(b, 4, 2).to(pos.dtype)
        x_geom = torch.cat([pos, sensor_anchors, beacons_b], dim=1)
        v_geom = torch.cat([vel, torch.zeros((b, 8, 2), dtype=vel.dtype, device=dev)], dim=1)
        pmask = torch.cat([torch.ones((1, 12, 1), device=dev), torch.zeros((1, 8, 1), device=dev)], dim=1)

        g_flat = grid.view(b, 4, 64).transpose(1, 2)
        sens_oh = F.one_hot(g_flat[:, :, 2].round().long().clamp(0, 4), num_classes=5).to(pos.dtype)
        c_xy = self.cell_centers_flat.unsqueeze(0).expand(b, 64, 2).to(pos.dtype) / 4.0
        g_feat = torch.cat([g_flat[:, :, 0:2], sens_oh, g_flat[:, :, 3:4], c_xy], dim=-1)
        h_grid = self.grid_proj(g_feat)

        h_sym = self.sym_emb(sym.long()) * scale_d
        return h_geom, x_geom, v_geom, pmask, h_grid, h_sym

    def execute_workspace_schedule_3call(
        self,
        h_geom0: torch.Tensor,
        x_geom0: torch.Tensor,
        v_geom0: torch.Tensor,
        pmask: torch.Tensor,
        h_grid0: torch.Tensor,
        h_sym0: torch.Tensor,
        w0: torch.Tensor,
        a_in: torch.Tensor,
        a_out: torch.Tensor,
        sched_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute per-sample 3-call schedule indices `sched_ids` in {0..5} (`1 Geom + 1 Grid + 1 Sym`)."""
        b, _, d = w0.shape
        h_geom = h_geom0.clone()
        x_geom = x_geom0.clone()
        v_geom = v_geom0.clone()
        h_grid = h_grid0.clone()
        h_sym = h_sym0.clone()
        w = w0

        sched_table = torch.as_tensor(ALL_6_SCHEDULES, dtype=torch.long, device=w0.device)  # (6, 3)
        seq_3 = sched_table[sched_ids]  # (B, 3)
        seq_np = seq_3.detach().cpu().numpy()

        for t in range(3):
            u_ws = self.norm_ws_in(w + a_in)
            delta_w = torch.zeros_like(u_ws)
            alpha_t = torch.zeros((b, 1, d), dtype=w.dtype, device=w.device)
            col = seq_np[:, t]

            for exp_id in (EXP_GEOM, EXP_GRID, EXP_SYM):
                pos_idx = np.flatnonzero(col == exp_id)
                if pos_idx.size == 0:
                    continue
                idx = torch.as_tensor(pos_idx, dtype=torch.long, device=w.device)
                sub_u = u_ws.index_select(0, idx)
                if exp_id == EXP_GEOM:
                    hg, xg, vg, dw = self.geom_expert(
                        h_geom.index_select(0, idx),
                        x_geom.index_select(0, idx),
                        v_geom.index_select(0, idx),
                        pmask,
                        sub_u,
                    )
                    h_geom.index_copy_(0, idx, hg)
                    x_geom.index_copy_(0, idx, xg)
                    v_geom.index_copy_(0, idx, vg)
                elif exp_id == EXP_GRID:
                    hr, dw = self.grid_expert(h_grid.index_select(0, idx), sub_u)
                    h_grid.index_copy_(0, idx, hr)
                else:
                    hs, dw = self.sym_expert(h_sym.index_select(0, idx), sub_u)
                    h_sym.index_copy_(0, idx, hs)

                delta_w.index_copy_(0, idx, dw)
                alpha_t.index_copy_(0, idx, self.alpha[exp_id].view(1, 1, d).expand(idx.numel(), 1, d).to(w.dtype))

            w = self._unit_rms(w + alpha_t * delta_w)

        q_out = self.norm_ws_out(w + a_out)
        pooled = self.pool_norm(torch.cat([q_out.mean(dim=1), h_sym[:, 1:7, :].mean(dim=1)], dim=-1))
        return self.head(pooled), self.aux_head(pooled)

    def forward(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        charge: torch.Tensor,
        group: torch.Tensor,
        grid: torch.Tensor,
        sym: torch.Tensor,
        sensor_anchors: torch.Tensor,
        forced_sched_idx: Optional[torch.Tensor] = None,
        sample_router_eps: float = -1.0,
    ) -> Dict[str, torch.Tensor]:
        b = pos.shape[0]
        dev = pos.device
        h_geom, x_geom, v_geom, pmask, h_grid, h_sym = self._encode_modalities(
            pos, vel, charge, group, grid, sym, sensor_anchors
        )
        # Observable sensor-flux energy indicator `||grid[3]||_2 > 0` (no hidden ground-truth leak!)
        is_inv_obs = grid[:, 3].float().pow(2).sum(dim=(-2, -1)) > 1e-6

        if self.cfg.arm == "early_fusion":
            kin_p = self.ef_part_kin_proj(torch.cat([pos / 4.0, vel / 2.0], dim=-1))
            tok_part = h_geom[:, :12, :] + kin_p
            kin_a = self.ef_part_kin_proj(
                torch.cat([sensor_anchors / 4.0, torch.zeros_like(sensor_anchors)], dim=-1)
            )
            tok_anc = h_geom[:, 12:16, :] + kin_a
            tokens = torch.cat([tok_part, tok_anc, h_grid, h_sym], dim=1) + self.ef_slot_emb.to(pos.dtype)

            for l_idx in range(len(self.ef_qkv)):
                qkv = self.ef_qkv[l_idx](self.ef_attn_norms[l_idx](tokens)).view(
                    b, 96, 3, self.cfg.heads, self.cfg.head_dim
                )
                q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
                att = F.scaled_dot_product_attention(q, k, v)
                tokens = tokens + self.ef_o[l_idx](
                    att.transpose(1, 2).contiguous().view(b, 96, self.cfg.heads * self.cfg.head_dim)
                )
                tokens = tokens + self.ef_mlps[l_idx](self.ef_mlp_norms[l_idx](tokens))

            tokens = self.ef_final_norm(tokens)
            pooled = self.pool_norm(torch.cat([tokens.mean(dim=1), tokens[:, 81:87, :].mean(dim=1)], dim=-1))
            return {
                "logits": self.head(pooled),
                "aux_logits": self.aux_head(pooled),
                "chosen_sched_idx": torch.full((b,), -1, dtype=torch.long, device=dev),
            }

        seed_summary = self.ws_seed_proj(
            torch.cat([h_geom[:, :12, :].mean(dim=1), h_grid.mean(dim=1), h_sym[:, :7, :].mean(dim=1)], dim=-1)
        )
        w0 = self._unit_rms(self.ws_init_slots.to(pos.dtype) + seed_summary.unsqueeze(1))
        a_in = self.w_anchor_in(self.norm_w0_in(w0))
        a_out = self.w_anchor_out(self.norm_w0_out(w0))

        router_logits: Optional[torch.Tensor] = None
        if self.router_mlp is not None and self.router_norm is not None:
            # Detached router summary (includes spatial RMS of h_grid so signed dipole sensor flux never cancels to zero!)
            h_grid_rms = torch.sqrt(h_grid.float().pow(2).mean(dim=1) + 1e-6).to(h_grid.dtype)
            router_feat = torch.cat(
                [h_sym[:, 1:7, :].mean(dim=1), h_sym[:, 5, :], h_grid.mean(dim=1), h_grid_rms, h_geom[:, :12, :].mean(dim=1)],
                dim=-1,
            )
            router_logits = self.router_mlp(self.router_norm(router_feat.detach()))  # (B, 6)

        if forced_sched_idx is not None:
            chosen_idx = forced_sched_idx
        elif self.cfg.arm == "fixed_single":
            chosen_idx = torch.full((b,), int(self.cfg.fixed_sched_idx), dtype=torch.long, device=dev)
        elif self.cfg.arm == "lookup_2sched":
            chosen_idx = torch.where(
                is_inv_obs,
                torch.full((b,), int(self.cfg.lookup_inv_idx), dtype=torch.long, device=dev),
                torch.full((b,), int(self.cfg.lookup_fwd_idx), dtype=torch.long, device=dev),
            )
        elif self.cfg.arm == "dot_uniform6":
            if self.training:
                chosen_idx = torch.randint(0, N_SCHEDULES, (b,), device=dev)
            else:
                chosen_idx = torch.where(
                    is_inv_obs,
                    torch.full((b,), SCHED_IDX_INV_DEFAULT, dtype=torch.long, device=dev),
                    torch.full((b,), SCHED_IDX_FWD_DEFAULT, dtype=torch.long, device=dev),
                )
        elif self.cfg.arm == "dot_router":
            if self.training and sample_router_eps >= 0.0:
                probs = torch.softmax(router_logits.detach().float(), dim=-1)
                pol_idx = torch.multinomial(probs, num_samples=1).squeeze(-1)
                if sample_router_eps > 0.0:
                    rand_idx = torch.randint(0, N_SCHEDULES, (b,), device=dev)
                    use_rand = torch.rand(b, device=dev) < float(sample_router_eps)
                    chosen_idx = torch.where(use_rand, rand_idx, pol_idx)
                else:
                    chosen_idx = pol_idx
            else:
                chosen_idx = router_logits.argmax(dim=-1)
        else:
            raise ValueError(self.cfg.arm)

        logits, aux_logits = self.execute_workspace_schedule_3call(
            h_geom, x_geom, v_geom, pmask, h_grid, h_sym, w0, a_in, a_out, chosen_idx
        )
        ret_ws: Dict[str, torch.Tensor] = {
            "logits": logits,
            "aux_logits": aux_logits,
            "chosen_sched_idx": chosen_idx,
        }
        if router_logits is not None:
            ret_ws["router_logits"] = router_logits
        return ret_ws


# -----------------------------------------------------------------------------
# 3. Unified `0.70 * CE_answer + 0.30 * L_aux_components` Loss & `p5_u12_diag` Eval
# -----------------------------------------------------------------------------

def compute_p5c_per_sample_losses(
    logits: torch.Tensor,
    aux_logits: torch.Tensor,
    answer: torch.Tensor,
    task_dir: torch.Tensor,
    aux_targets: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-sample `(total_loss_vec, ce_answer_vec, l_aux_components_vec)` identically for EVERY arm:
      `total_loss = 0.70 * CE_answer + 0.30 * L_aux_components`."""
    ans_l = answer.long()
    dir_l = task_dir.long()
    aux_l = aux_targets.long()

    ce_ans_vec = F.cross_entropy(logits.float(), ans_l, reduction="none")
    ce_dir_vec = F.cross_entropy(aux_logits[:, 0:2].float(), dir_l, reduction="none")

    b = logits.shape[0]
    comp_vec = torch.zeros(b, dtype=torch.float32, device=logits.device)

    m_fwd = dir_l == 0
    if torch.any(m_fwd):
        acc_f = torch.zeros(int(m_fwd.sum().item()), dtype=torch.float32, device=logits.device)
        for col_i, (_, sl_s, sl_e) in enumerate(AUX_SLICES_FWD):
            acc_f = acc_f + F.cross_entropy(
                aux_logits[m_fwd, sl_s:sl_e].float(), aux_l[m_fwd, col_i], reduction="none"
            )
        comp_vec[m_fwd] = acc_f / float(len(AUX_SLICES_FWD))

    m_inv = dir_l == 1
    if torch.any(m_inv):
        acc_i = torch.zeros(int(m_inv.sum().item()), dtype=torch.float32, device=logits.device)
        for offset_i, (_, sl_s, sl_e) in enumerate(AUX_SLICES_INV):
            col_i = 5 + offset_i
            acc_i = acc_i + F.cross_entropy(
                aux_logits[m_inv, sl_s:sl_e].float(), aux_l[m_inv, col_i], reduction="none"
            )
        comp_vec[m_inv] = acc_i / float(len(AUX_SLICES_INV))

    # 20% latent direction CE + 80% un-hashed physical intermediate component CE
    l_aux_vec = 0.20 * ce_dir_vec + 0.80 * comp_vec
    total_vec = 0.70 * ce_ans_vec + 0.30 * l_aux_vec
    return total_vec, ce_ans_vec, l_aux_vec


def build_optimizer(model: nn.Module, lr: float = 1e-3, weight_decay: float = 0.05) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if getattr(p, "_no_weight_decay", False) or p.ndim < 2 or "norm" in name or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )


def extract_qop_ids_p5b(ds: Dict[str, np.ndarray]) -> np.ndarray:
    """In `p5b_workspace.py`, unified `sym` ALWAYS stores `TOK_QOP_BASE + qop` at `sym[:, 5]` in both directions!"""
    raw = ds["sym"][:, 5].astype(np.int64) - p5b.TOK_QOP_BASE
    return np.clip(raw, 0, 2)


def build_freq_table_p5c(train_ds: Dict[str, np.ndarray], n_ref_cap: int = 48000) -> Dict[Tuple[int, int], np.ndarray]:
    """Exact `p5_u12_diag.py` Laplace-smoothed (+0.5) 12-class frequency table per `(task_dir, qop)` cell,
    computed on the first `min(48000, n_train)` train scenes (invariant across cache sizes >= 48k)."""
    n_use = min(int(n_ref_cap), int(train_ds["answer"].shape[0]))
    sub = {k: train_ds[k][:n_use] for k in ("sym", "task_dir", "answer")}
    qop = extract_qop_ids_p5b(sub)
    dirs = sub["task_dir"].astype(np.int64)
    ans = sub["answer"].astype(np.int64)
    tab: Dict[Tuple[int, int], np.ndarray] = {}
    for d in (0, 1):
        for q in (0, 1, 2):
            m = (dirs == d) & (qop == q)
            if np.any(m):
                cnt = np.bincount(ans[m], minlength=p5b.N_ANS_CLASSES).astype(np.float64) + 0.5
            else:
                cnt = np.ones(p5b.N_ANS_CLASSES, dtype=np.float64)
            tab[(d, q)] = cnt / cnt.sum()
    return tab


def summarise_logits_vs_freq_table(
    logits: torch.Tensor,
    ds: Dict[str, np.ndarray],
    idx: np.ndarray,
    tab: Dict[Tuple[int, int], np.ndarray],
    aux_logits: Optional[torch.Tensor] = None,
) -> Dict:
    """Exact `p5_u12_diag.py`-style evaluation summary comparing model EM & CE against `tab` per `(dir, qop)` cell,
    per direction (`forward`, `inverse`), and `all` (`bidir`), including `qop == 0` marginal component breakdown
    plus direct auxiliary head accuracies if `aux_logits` is supplied."""
    y_np = ds["answer"][idx].astype(np.int64)
    y_t = torch.as_tensor(y_np, dtype=torch.long)
    dirs = ds["task_dir"][idx].astype(np.int64)
    qop = extract_qop_ids_p5b({"sym": ds["sym"][idx]})

    lp = F.log_softmax(logits.float(), dim=-1)
    ce_arr = (-lp.gather(1, y_t[:, None])[:, 0]).cpu().numpy()
    em_arr = (logits.argmax(dim=-1).cpu().numpy() == y_np).astype(np.float64)
    prob = lp.exp().cpu().numpy()

    ce_freq_arr = np.zeros(len(idx), dtype=np.float64)
    em_freq_arr = np.zeros(len(idx), dtype=np.float64)

    res: Dict[str, Dict] = {}
    for d in (0, 1):
        for q in (0, 1, 2):
            m = (dirs == d) & (qop == q)
            if not np.any(m):
                continue
            ft = tab[(d, q)]
            yy = y_np[m]
            ce_f = -np.log(ft[yy])
            em_f = (yy == int(ft.argmax())).astype(np.float64)
            ce_freq_arr[m] = ce_f
            em_freq_arr[m] = em_f

            ce_m_val = float(ce_arr[m].mean())
            ce_f_val = float(ce_f.mean())
            em_m_val = 100.0 * float(em_arr[m].mean())
            em_f_val = 100.0 * float(em_f.mean())
            cell_rec: Dict = {
                "n": int(m.sum()),
                "ce_model": round(ce_m_val, 4),
                "ce_freq": round(ce_f_val, 4),
                "ce_gain_nats": round(ce_f_val - ce_m_val, 4),
                "em_model": round(em_m_val, 2),
                "em_freq_majority": round(em_f_val, 2),
                "em_gain_pts": round(em_m_val - em_f_val, 2),
            }
            if q == 0:
                # Forward qop 0: 3 * bin_a + bin_b -> (y // 3 in 0..3, y % 3 in 0..2)
                # Inverse qop 0: 4 * g_star + (2 * n_dir_bit + flux_bit) -> (y // 4 in 0..2, y % 4 in 0..3)
                comps = (
                    ((lambda z: z // 3, 4), (lambda z: z % 3, 3))
                    if d == 0
                    else ((lambda z: z // 4, 3), (lambda z: z % 4, 4))
                )
                classes = np.arange(p5b.N_ANS_CLASSES)
                for cname, (fn, nv) in zip(("c1", "c2"), comps):
                    cv = fn(classes)
                    pc = np.stack([prob[m][:, cv == v].sum(1) for v in range(nv)], axis=1)
                    fc = np.array([ft[cv == v].sum() for v in range(nv)])
                    yc = fn(yy)
                    cell_rec[f"{cname}_acc_model"] = round(100.0 * float((pc.argmax(1) == yc).mean()), 2)
                    cell_rec[f"{cname}_acc_freq"] = round(100.0 * float((yc == int(fc.argmax())).mean()), 2)
            res[f"dir{d}_qop{q}"] = cell_rec

    for d_name, d_mask in (("forward", dirs == 0), ("inverse", dirs == 1), ("all", np.ones(len(idx), dtype=bool))):
        if not np.any(d_mask):
            continue
        cm = float(ce_arr[d_mask].mean())
        cf = float(ce_freq_arr[d_mask].mean())
        em_m = 100.0 * float(em_arr[d_mask].mean())
        em_f = 100.0 * float(em_freq_arr[d_mask].mean())
        res[d_name] = {
            "n": int(d_mask.sum()),
            "ce_model": round(cm, 4),
            "ce_freq": round(cf, 4),
            "ce_gain_nats": round(cf - cm, 4),
            "em_model": round(em_m, 2),
            "em_freq_majority": round(em_f, 2),
            "em_gain_pts": round(em_m - em_f, 2),
        }

    if aux_logits is not None and "aux_targets" in ds:
        aux_np = aux_logits.detach().cpu().numpy()
        at_np = ds["aux_targets"][idx].astype(np.int64)
        aux_acc: Dict[str, float] = {
            "task_dir_acc_pct": round(100.0 * float((aux_np[:, 0:2].argmax(1) == dirs).mean()), 2)
        }
        mf = dirs == 0
        if np.any(mf):
            for col_i, (nm, s0, s1) in enumerate(AUX_SLICES_FWD):
                aux_acc[f"{nm}_acc_pct"] = round(100.0 * float((aux_np[mf, s0:s1].argmax(1) == at_np[mf, col_i]).mean()), 2)
        mi = dirs == 1
        if np.any(mi):
            for off_i, (nm, s0, s1) in enumerate(AUX_SLICES_INV):
                col_i = 5 + off_i
                aux_acc[f"{nm}_acc_pct"] = round(100.0 * float((aux_np[mi, s0:s1].argmax(1) == at_np[mi, col_i]).mean()), 2)
        res["aux_head_diagnostics"] = aux_acc

    return res


@torch.no_grad()
def evaluate_p5c_model(
    model: P5cWorkspaceModel,
    ds: Dict[str, np.ndarray],
    device: torch.device,
    forced_sched_int: Optional[int] = None,
    forced_lookup_pair: Optional[Tuple[int, int]] = None,
    freq_tab: Optional[Dict[Tuple[int, int], np.ndarray]] = None,
    subset_idx: Optional[np.ndarray] = None,
    batch_size: int = 256,
) -> Dict:
    model.eval()
    idx_all = np.arange(ds["answer"].shape[0]) if subset_idx is None else subset_idx
    n = len(idx_all)
    logits_list: List[torch.Tensor] = []
    aux_list: List[torch.Tensor] = []
    sched_list: List[np.ndarray] = []

    for start in range(0, n, batch_size):
        j = idx_all[start : min(n, start + batch_size)]
        bsz = len(j)
        pos = torch.as_tensor(ds["pos"][j], dtype=torch.float32, device=device)
        vel = torch.as_tensor(ds["vel"][j], dtype=torch.float32, device=device)
        chg = torch.as_tensor(ds["charge"][j], dtype=torch.long, device=device)
        grp = torch.as_tensor(ds["group"][j], dtype=torch.long, device=device)
        grd = torch.as_tensor(ds["grid"][j], dtype=torch.float32, device=device)
        sym = torch.as_tensor(ds["sym"][j], dtype=torch.long, device=device)
        anc = torch.as_tensor(ds["sensor_anchors"][j], dtype=torch.float32, device=device)

        if forced_lookup_pair is not None:
            is_inv_obs = grd[:, 3].float().pow(2).sum(dim=(-2, -1)) > 1e-6
            f_idx = torch.where(
                is_inv_obs,
                torch.full((bsz,), int(forced_lookup_pair[1]), dtype=torch.long, device=device),
                torch.full((bsz,), int(forced_lookup_pair[0]), dtype=torch.long, device=device),
            )
        elif forced_sched_int is not None:
            f_idx = torch.full((bsz,), int(forced_sched_int), dtype=torch.long, device=device)
        else:
            f_idx = None

        out = model(pos, vel, chg, grp, grd, sym, anc, forced_sched_idx=f_idx)
        logits_list.append(out["logits"].float().cpu())
        aux_list.append(out["aux_logits"].float().cpu())
        sched_list.append(out["chosen_sched_idx"].cpu().numpy())

    logits_cat = torch.cat(logits_list, dim=0)
    aux_cat = torch.cat(aux_list, dim=0)
    scheds = np.concatenate(sched_list, axis=0)

    ans = ds["answer"][idx_all].astype(np.int64)
    t_dir = ds["task_dir"][idx_all].astype(np.int64)
    corr = (logits_cat.argmax(dim=-1).numpy() == ans).astype(np.float64)
    ce_mean = float(F.cross_entropy(logits_cat, torch.as_tensor(ans, dtype=torch.long)).item())

    fwd_m = t_dir == 0
    inv_m = t_dir == 1
    acc_fwd = 100.0 * float(corr[fwd_m].mean()) if np.any(fwd_m) else 0.0
    acc_inv = 100.0 * float(corr[inv_m].mean()) if np.any(inv_m) else 0.0
    acc_bidir = 0.5 * (acc_fwd + acc_inv)

    base_ids = ds["base_scene_id"][idx_all]
    uniq_b = sorted(int(b_id) for b_id in set(base_ids.tolist()))
    per_base_acc = [100.0 * float(corr[base_ids == b_id].mean()) for b_id in uniq_b]

    fwd_hist = (
        np.bincount(np.clip(scheds[fwd_m], 0, N_SCHEDULES - 1), minlength=N_SCHEDULES).tolist()
        if (np.any(fwd_m) and len(scheds) > 0 and scheds[0] >= 0)
        else []
    )
    inv_hist = (
        np.bincount(np.clip(scheds[inv_m], 0, N_SCHEDULES - 1), minlength=N_SCHEDULES).tolist()
        if (np.any(inv_m) and len(scheds) > 0 and scheds[0] >= 0)
        else []
    )

    ret: Dict = {
        "ce_answer": round(ce_mean, 4),
        "acc_bidir_equal_mean_pct": round(acc_bidir, 3),
        "acc_forward_pct": round(acc_fwd, 3),
        "acc_inverse_pct": round(acc_inv, 3),
        "expert_calls_per_sample": {"Geom": 1, "Grid": 1, "Sym": 1, "total": 3},
        "fwd_schedule_counts_6": fwd_hist,
        "inv_schedule_counts_6": inv_hist,
        "per_base_scene_acc_pct": [round(v, 4) for v in per_base_acc],
    }
    if freq_tab is not None:
        ret["vs_freq_table"] = summarise_logits_vs_freq_table(logits_cat, ds, idx_all, freq_tab, aux_logits=aux_cat)
    return ret


@torch.no_grad()
def evaluate_all_6_schedules_on_dev(
    model: P5cWorkspaceModel,
    dev_ds: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict:
    per_sched = []
    for s_idx, tup in enumerate(ALL_6_SCHEDULES):
        ev = evaluate_p5c_model(model, dev_ds, device, forced_sched_int=s_idx)
        per_sched.append(
            {
                "sched_idx": s_idx,
                "schedule": [EXP_NAMES[e] for e in tup],
                "ce_answer": ev["ce_answer"],
                "acc_bidir_pct": ev["acc_bidir_equal_mean_pct"],
                "acc_fwd_pct": ev["acc_forward_pct"],
                "acc_inv_pct": ev["acc_inverse_pct"],
            }
        )
    best_single = max(per_sched, key=lambda x: (x["acc_bidir_pct"], -x["ce_answer"]))["sched_idx"]
    best_fwd = max(per_sched, key=lambda x: (x["acc_fwd_pct"], -x["ce_answer"]))["sched_idx"]
    best_inv = max(per_sched, key=lambda x: (x["acc_inv_pct"], -x["ce_answer"]))["sched_idx"]
    return {
        "best_single_sched_idx": best_single,
        "best_single_schedule": [EXP_NAMES[e] for e in ALL_6_SCHEDULES[best_single]],
        "best_lookup_fwd_idx": best_fwd,
        "best_lookup_inv_idx": best_inv,
        "all_6_dev_table": per_sched,
    }


def paired_scene_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_boot: int = 4000,
    seed: int = 901,
) -> Tuple[float, Tuple[float, float], int]:
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = a - b
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = float(diff[idx].mean())
    return float(diff.mean()), (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))), n


def _estimate_gflops_per_sample(arm: str, d: int, heads: int, head_dim: int, ff: int, ef_ff: int) -> float:
    hd = heads * head_dim
    if arm == "early_fusion":
        n_tok, n_lay = 96, 6
        mac_layer = n_tok * (3 * d * hd + hd * d + 3 * d * ef_ff) + 2 * heads * (n_tok * n_tok * head_dim)
        mac_head = 16 * 4 * d + 64 * 10 * d + (2 * d * d + d * p5b.N_ANS_CLASSES)
        return round(2.0 * (n_lay * mac_layer + mac_head) / 1e9, 4)

    nw = N_WS_SLOTS
    def mac_bus(nm: int) -> int:
        read_mac = nm * (d * hd + hd * d) + nw * (2 * d * hd) + 2 * heads * nm * nw * head_dim
        write_mac = nw * (d * hd + hd * d + 3 * d * (2 * d)) + nm * (2 * d * hd) + 2 * heads * nw * nm * head_dim
        return read_mac + write_mac

    mac_geom = mac_bus(20) + 2 * (400 * ((2 * d + 4) * d + d * d + d) + 20 * (3 * d * ff))
    mac_grid = mac_bus(64) + 2 * (64 * (9 * d + d * d + 3 * d * hd + hd * d + 3 * d * ff) + 2 * heads * 64 * 64 * head_dim)
    mac_sym1 = mac_bus(16) + 2 * (16 * (3 * d * hd + hd * d + 3 * d * ff) + 2 * heads * 16 * 16 * head_dim)
    mac_router = (5 * d * d + d * N_SCHEDULES) if arm == "dot_router" else 0
    mac_misc = 64 * 10 * d + 3 * d * d + nw * (2 * d * d) + mac_router + (2 * d * d + d * (p5b.N_ANS_CLASSES + AUX_TOTAL_LOGITS))
    return round(2.0 * (mac_geom + mac_grid + mac_sym1 + mac_misc) / 1e9, 4)


# -----------------------------------------------------------------------------
# 4. Training Pipeline (`18,000` steps, `batch = 256`, `n_train = 480,000`) & Gate
# -----------------------------------------------------------------------------

def train_and_eval_p5c(
    arm: str,
    seed: int = 0,
    steps: int = 18000,
    batch_size: int = 256,
    n_train: int = DEFAULT_N_TRAIN,
    n_id_dev: int = 512,
    n_ood_dev_base: int = 256,
    n_id_test: int = 512,
    n_ood_test_base: int = 512,
    n_fresh_id: int = 4096,
    lr: float = 1e-3,
    d: int = 192,
    heads: int = 6,
    head_dim: int = 32,
    ff: int = 512,
    fixed_sched_idx: int = SCHED_IDX_FWD_DEFAULT,
    lookup_fwd_idx: int = SCHED_IDX_FWD_DEFAULT,
    lookup_inv_idx: int = SCHED_IDX_INV_DEFAULT,
    device_str: str = "cpu",
    cache_dir: str = DEFAULT_CACHE_DIR,
    workers: int = 16,
    ckpt_out: str = "",
    record_first_k_batches: int = 0,
) -> Dict:
    train_ds, eval_sets, cache_info = prepare_or_load_p5c_caches(
        seed=seed,
        n_train=n_train,
        n_id_dev=n_id_dev,
        n_ood_dev_base=n_ood_dev_base,
        n_id_test=n_id_test,
        n_ood_test_base=n_ood_test_base,
        n_fresh_id=n_fresh_id,
        cache_dir=cache_dir,
        workers=workers,
    )
    freq_tab = build_freq_table_p5c(train_ds, n_ref_cap=48000)

    device = torch.device(device_str)
    ref_cfg = P5cConfig(arm="dot_router", d=d, heads=heads, head_dim=head_dim, ff=ff)
    target_ef = sum(p.numel() for p in P5cWorkspaceModel(ref_cfg).parameters() if p.requires_grad)

    torch.manual_seed(30000 + seed)
    np.random.seed(30000 + seed)
    cfg = P5cConfig(
        arm=arm,
        d=d,
        heads=heads,
        head_dim=head_dim,
        ff=ff,
        fixed_sched_idx=fixed_sched_idx,
        lookup_fwd_idx=lookup_fwd_idx,
        lookup_inv_idx=lookup_inv_idx,
    )
    model = P5cWorkspaceModel(cfg, target_ef_params=target_ef).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = build_optimizer(model, lr=lr, weight_decay=0.05)

    # Keep large 480k arrays in CPU pinned/contiguous RAM and move only `batch_size=256` slices per step!
    pos_np = train_ds["pos"]
    vel_np = train_ds["vel"]
    chg_np = train_ds["charge"]
    grp_np = train_ds["group"]
    grd_np = train_ds["grid"]
    sym_np = train_ds["sym"]
    anc_np = train_ds["sensor_anchors"]
    ans_np = train_ds["answer"]
    dir_np = train_ds["task_dir"]
    aux_np = train_ds["aux_targets"]

    warmup = max(1, steps // 20)
    eval_every = max(1, steps // 10)
    batch_rng = np.random.default_rng(60000 + seed)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    best_dev_key: Tuple[bool, float, float] = (False, -1.0, -1e9)
    best_step = 0
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    curve: List[Dict] = []
    recorded_batches: List[List[int]] = []

    timed_200_ms: Optional[float] = None
    t_win: Optional[float] = None
    t_train0 = time.time()

    for step in range(1, steps + 1):
        model.train()
        if step <= warmup:
            cur_lr = lr * (step / float(warmup))
        else:
            prog = (step - warmup) / float(max(1, steps - warmup))
            cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        if step == warmup + 1:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_win = time.time()

        b_idx = batch_rng.integers(0, n_train, size=batch_size)
        if step <= record_first_k_batches:
            recorded_batches.append(b_idx.tolist())

        b_pos = torch.as_tensor(pos_np[b_idx], dtype=torch.float32, device=device)
        b_vel = torch.as_tensor(vel_np[b_idx], dtype=torch.float32, device=device)
        b_chg = torch.as_tensor(chg_np[b_idx], dtype=torch.long, device=device)
        b_grp = torch.as_tensor(grp_np[b_idx], dtype=torch.long, device=device)
        b_grd = torch.as_tensor(grd_np[b_idx], dtype=torch.float32, device=device)
        b_sym = torch.as_tensor(sym_np[b_idx], dtype=torch.long, device=device)
        b_anc = torch.as_tensor(anc_np[b_idx], dtype=torch.float32, device=device)
        b_ans = torch.as_tensor(ans_np[b_idx], dtype=torch.long, device=device)
        b_dir = torch.as_tensor(dir_np[b_idx], dtype=torch.long, device=device)
        b_aux = torch.as_tensor(aux_np[b_idx], dtype=torch.long, device=device)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if arm == "dot_router":
                u_steps = max(1, int(0.20 * steps))
                if step <= u_steps:
                    eps = 1.0
                else:
                    frac = (step - u_steps) / float(max(1, steps - u_steps))
                    eps = 0.30 * (1.0 - frac) + 0.05 * frac
                out = model(b_pos, b_vel, b_chg, b_grp, b_grd, b_sym, b_anc, sample_router_eps=eps)
                tot_vec, ce_ans_vec, l_aux_vec = compute_p5c_per_sample_losses(
                    out["logits"], out["aux_logits"], b_ans, b_dir, b_aux
                )
                task_loss = tot_vec.mean()
                with torch.no_grad():
                    cost_det = tot_vec.detach().float()
                    is_inv_obs = b_grd[:, 3].float().pow(2).sum(dim=(-2, -1)) > 1e-6
                    qop_obs = (b_sym[:, 5] - p5b.TOK_QOP_BASE).clamp(0, 2)
                    adv = torch.zeros_like(cost_det)
                    for inv_flag in (False, True):
                        for q_id in (0, 1, 2):
                            mg = (is_inv_obs == inv_flag) & (qop_obs == q_id)
                            if int(mg.sum().item()) > 1:
                                gv = cost_det[mg]
                                adv[mg] = (gv.mean() - gv) / (gv.std(unbiased=False) + 1e-3)
                    adv = adv.clamp(-3.0, 3.0)
                log_p = F.log_softmax(out["router_logits"].float(), dim=-1)
                p_dist = log_p.exp()
                chosen_lp = log_p.gather(1, out["chosen_sched_idx"].unsqueeze(1)).squeeze(1)
                ent = -(p_dist * log_p).sum(dim=-1).mean()
                router_loss = -(adv * chosen_lp).mean() - 0.015 * ent
                loss = task_loss + 0.12 * router_loss
            else:
                out = model(b_pos, b_vel, b_chg, b_grp, b_grd, b_sym, b_anc)
                tot_vec, ce_ans_vec, l_aux_vec = compute_p5c_per_sample_losses(
                    out["logits"], out["aux_logits"], b_ans, b_dir, b_aux
                )
                task_loss = tot_vec.mean()
                loss = task_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if t_win is not None and step == warmup + 200:
            if device.type == "cuda":
                torch.cuda.synchronize()
            timed_200_ms = 1000.0 * (time.time() - t_win) / 200.0

        if step % eval_every == 0 or step == steps:
            id_ev = evaluate_p5c_model(model, eval_sets["id_dev"], device)
            ood_ev = evaluate_p5c_model(model, eval_sets["ood_dev"], device)
            curve.append(
                {
                    "step": step,
                    "task_loss": round(float(task_loss.item()), 4),
                    "ce_answer": round(float(ce_ans_vec.mean().item()), 4),
                    "l_aux_components": round(float(l_aux_vec.mean().item()), 4),
                    "id_dev_ce": id_ev["ce_answer"],
                    "id_dev_bidir_pct": round(id_ev["acc_bidir_equal_mean_pct"], 2),
                    "ood_dev_bidir_pct": round(ood_ev["acc_bidir_equal_mean_pct"], 2),
                }
            )
            if arm == "dot_uniform6":
                if step == steps:
                    best_step = int(steps)
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                # Select by (non-trivial CE < ln(12)-0.02, acc_bidir, -ce_answer) so early random-init EM noise
                # never overrides later learned checkpoints and exact EM ties break by lower dev CE!
                cur_key = (
                    bool(id_ev["ce_answer"] < 2.465),
                    round(float(id_ev["acc_bidir_equal_mean_pct"]), 4),
                    -round(float(id_ev["ce_answer"]), 6),
                )
                if cur_key >= best_dev_key:
                    best_dev_key = cur_key
                    best_step = int(step)
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_sec = time.time() - t_train0
    if ckpt_out:
        os.makedirs(os.path.dirname(os.path.abspath(ckpt_out)), exist_ok=True)
        torch.save({"cfg": cfg.__dict__, "seed": seed, "best_step": best_step, "state_dict": best_sd}, ckpt_out)
        loaded = torch.load(ckpt_out, map_location="cpu", weights_only=True)
        model.load_state_dict({k: v.to(device) for k, v in loaded["state_dict"].items()})
    else:
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()

    t_ev0 = time.time()
    n_tr_sample = min(4096, n_train)
    tr_sample_idx = np.sort(np.random.default_rng(777).choice(n_train, size=n_tr_sample, replace=False))
    train_sample_ev = evaluate_p5c_model(model, train_ds, device, freq_tab=freq_tab, subset_idx=tr_sample_idx)
    id_dev_final = evaluate_p5c_model(model, eval_sets["id_dev"], device, freq_tab=freq_tab)
    fresh_id_final = evaluate_p5c_model(model, eval_sets["fresh_id"], device, freq_tab=freq_tab)
    ood_dev_final = evaluate_p5c_model(model, eval_sets["ood_dev"], device)
    id_test_final = evaluate_p5c_model(model, eval_sets["id_test"], device, freq_tab=freq_tab)
    ood_test_final = evaluate_p5c_model(model, eval_sets["ood_test"], device)

    dev_6_sweep = None
    dot_modal_pair_ood = None
    dot_self_modal_lookup_ood_test = None
    if arm in ("dot_router", "dot_uniform6"):
        dev_6_sweep = evaluate_all_6_schedules_on_dev(model, eval_sets["id_dev"], device)
        if arm == "dot_router" and ood_test_final["fwd_schedule_counts_6"]:
            mf = int(np.argmax(ood_test_final["fwd_schedule_counts_6"]))
            mi = int(np.argmax(ood_test_final["inv_schedule_counts_6"]))
            dot_modal_pair_ood = [mf, mi]
            dot_self_modal_lookup_ood_test = evaluate_p5c_model(
                model, eval_sets["ood_test"], device, forced_lookup_pair=(mf, mi)
            )
    eval_sec = time.time() - t_ev0

    cfg_dict = dict(cfg.__dict__)
    cfg_dict["early_fusion_ff"] = int(model.ef_ff)
    cfg_dict["approx_gflops_per_sample"] = _estimate_gflops_per_sample(
        arm=arm, d=d, heads=heads, head_dim=head_dim, ff=ff, ef_ff=int(model.ef_ff)
    )
    train_hparams = {
        "steps": int(steps),
        "batch_size": int(batch_size),
        "n_train": int(n_train),
        "lr": float(lr),
        "loss_formula": "0.70 * CE_answer + 0.30 * L_aux_components",
        "init_scheme": "1_over_sqrt_fan_in",
        "n_id_dev": int(n_id_dev),
        "n_ood_dev_base": int(n_ood_dev_base),
        "n_id_test": int(n_id_test),
        "n_ood_test_base": int(n_ood_test_base),
        "n_fresh_id": int(n_fresh_id),
    }

    rep: Dict = {
        "arm": arm,
        "seed": seed,
        "n_params": n_params,
        "cfg": cfg_dict,
        "train_hparams": train_hparams,
        "best_id_dev_step": best_step,
        "saved_ckpt_path": ckpt_out,
        "p5c_lock_sha256": cache_info["p5c_lock_sha256"],
        "cache_info": cache_info,
        "timed_200_ms_per_step": timed_200_ms,
        "train_sec": round(train_sec, 3),
        "eval_sec": round(eval_sec, 3),
        "train_sample_vs_freq_table": train_sample_ev["vs_freq_table"],
        "id_dev_vs_freq_table": id_dev_final["vs_freq_table"],
        "fresh_id_vs_freq_table": fresh_id_final["vs_freq_table"],
        "id_dev": {k: v for k, v in id_dev_final.items() if k not in ("per_base_scene_acc_pct", "vs_freq_table")},
        "fresh_id": {k: v for k, v in fresh_id_final.items() if k not in ("per_base_scene_acc_pct", "vs_freq_table")},
        "ood_rotated_dev": {k: v for k, v in ood_dev_final.items() if k != "per_base_scene_acc_pct"},
        "id_test": id_test_final,
        "ood_rotated_test": ood_test_final,
        "dev_all_6_schedules_sweep": dev_6_sweep,
        "learning_curve": curve,
    }
    if dot_self_modal_lookup_ood_test is not None:
        rep["dot_modal_pair_ood_test"] = dot_modal_pair_ood
        rep["dot_self_modal_lookup_ood_test"] = dot_self_modal_lookup_ood_test
    if record_first_k_batches > 0:
        rep["recorded_batches"] = recorded_batches
    return rep


def _score_ood_pair(a_ood: Dict, b_ood: Dict, min_gain_pts: float) -> Dict:
    d_bi = float(a_ood["acc_bidir_equal_mean_pct"] - b_ood["acc_bidir_equal_mean_pct"])
    d_fw = float(a_ood["acc_forward_pct"] - b_ood["acc_forward_pct"])
    d_in = float(a_ood["acc_inverse_pct"] - b_ood["acc_inverse_pct"])
    _, ci, n_sc = paired_scene_bootstrap_ci(a_ood["per_base_scene_acc_pct"], b_ood["per_base_scene_acc_pct"])
    return {
        "ood_bidir_diff_pts": round(d_bi, 3),
        "ood_fwd_diff_pts": round(d_fw, 3),
        "ood_inv_diff_pts": round(d_in, 3),
        "scene_ci95_pts": [round(ci[0], 3), round(ci[1], 3)],
        "n_base_scenes": n_sc,
        "neither_direction_decreased": bool(d_fw >= 0.0 and d_in >= 0.0),
        "passes_5pt_codex_gate": bool(d_bi >= min_gain_pts and d_fw >= 0.0 and d_in >= 0.0 and ci[0] > 0.0),
    }


def _score_dot_vs_ef_id(dot_rep: Dict, ef_rep: Dict) -> Dict:
    """Report `dot_router - early_fusion` on in-distribution `id_test` (paired scene bootstrap) and `fresh_id` (S4),
    separating 0-deg modular-vs-monolithic representation differences from OOD rotation equivariance."""
    dot_id = dot_rep["id_test"]
    ef_id = ef_rep["id_test"]
    _, ci_id, n_id = paired_scene_bootstrap_ci(dot_id["per_base_scene_acc_pct"], ef_id["per_base_scene_acc_pct"])
    id_test_cmp = {
        "bidir_diff_pts": round(float(dot_id["acc_bidir_equal_mean_pct"] - ef_id["acc_bidir_equal_mean_pct"]), 3),
        "fwd_diff_pts": round(float(dot_id["acc_forward_pct"] - ef_id["acc_forward_pct"]), 3),
        "inv_diff_pts": round(float(dot_id["acc_inverse_pct"] - ef_id["acc_inverse_pct"]), 3),
        "ce_diff_nats": round(float(dot_id["ce_answer"] - ef_id["ce_answer"]), 4),
        "scene_ci95_pts": [round(ci_id[0], 3), round(ci_id[1], 3)],
        "ci_method": "paired_scene_bootstrap",
        "n_base_scenes": n_id,
    }

    dot_fr = dot_rep["fresh_id"]
    ef_fr = ef_rep["fresh_id"]
    d_fr_bi = float(dot_fr["acc_bidir_equal_mean_pct"] - ef_fr["acc_bidir_equal_mean_pct"])
    d_fr_fw = float(dot_fr["acc_forward_pct"] - ef_fr["acc_forward_pct"])
    d_fr_in = float(dot_fr["acc_inverse_pct"] - ef_fr["acc_inverse_pct"])
    d_fr_ce = float(dot_fr["ce_answer"] - ef_fr["ce_answer"])
    dot_fr_tab = dot_rep["fresh_id_vs_freq_table"]
    n_fr_all = int(dot_fr_tab["all"]["n"])

    fresh_cmp: Dict = {
        "bidir_diff_pts": round(d_fr_bi, 3),
        "fwd_diff_pts": round(d_fr_fw, 3),
        "inv_diff_pts": round(d_fr_in, 3),
        "ce_diff_nats": round(d_fr_ce, 4),
        "n_scenes": n_fr_all,
    }
    if "per_base_scene_acc_pct" in dot_fr and "per_base_scene_acc_pct" in ef_fr:
        _, ci_fr, _ = paired_scene_bootstrap_ci(dot_fr["per_base_scene_acc_pct"], ef_fr["per_base_scene_acc_pct"])
        fresh_cmp["scene_ci95_pts"] = [round(ci_fr[0], 3), round(ci_fr[1], 3)]
        fresh_cmp["ci_method"] = "paired_scene_bootstrap"
    else:
        n_fw = max(1, int(dot_fr_tab["forward"]["n"]))
        n_in = max(1, int(dot_fr_tab["inverse"]["n"]))
        p_df = np.clip(float(dot_fr["acc_forward_pct"]) / 100.0, 1e-6, 1.0 - 1e-6)
        p_ef = np.clip(float(ef_fr["acc_forward_pct"]) / 100.0, 1e-6, 1.0 - 1e-6)
        p_di = np.clip(float(dot_fr["acc_inverse_pct"]) / 100.0, 1e-6, 1.0 - 1e-6)
        p_ei = np.clip(float(ef_fr["acc_inverse_pct"]) / 100.0, 1e-6, 1.0 - 1e-6)
        var_fw = (p_df * (1.0 - p_df) + p_ef * (1.0 - p_ef)) / float(n_fw)
        var_in = (p_di * (1.0 - p_di) + p_ei * (1.0 - p_ei)) / float(n_in)
        se_bi_pts = 100.0 * 0.5 * math.sqrt(var_fw + var_in)
        fresh_cmp["unpaired_ci95_approx_pts"] = [
            round(d_fr_bi - 1.96 * se_bi_pts, 3),
            round(d_fr_bi + 1.96 * se_bi_pts, 3),
        ]
        fresh_cmp["ci_method"] = "unpaired_binomial_normal_approx"

    return {
        "note": "In-distribution 0-deg modular_vs_monolithic comparison (separates architecture from OOD rotation equivariance).",
        "id_test": id_test_cmp,
        "fresh_id": fresh_cmp,
    }


def compare_p5c_runs(
    dot_rep: Dict,
    rival_reps: Sequence[Dict],
    uniform6_rep: Optional[Dict] = None,
    min_gain_pts: float = 5.0,
    min_fresh_id_gain_over_freq_pts: float = 10.0,
) -> Dict:
    """Compare `dot_router` against matched rivals (`lookup_2sched`, `fixed_single`, `early_fusion`) + self-modal lookup:
      - S5: rejects any duplicate arm in `rival_reps`.
      - B1 + S1: checks `fresh_id` learnability (`>= freq_majority + 10` pts in BOTH directions):
          * no workspace arm learns, `early_fusion` learns -> `INCONCLUSIVE_ONLY_EF_LEARNS`
          * no arm learns at all                           -> `INCONCLUSIVE_FRESH_ID_BELOW_FREQ_PLUS_10`
          * `lookup_2sched` below floor                    -> `INCONCLUSIVE_RIVAL_UNDERTRAINED`
          * `dot_router` below floor                       -> `INCONCLUSIVE_DOT_UNDERTRAINED`
      - S2: `GO` requires `dot_router` to beat `lookup_2sched`, `fixed_single`, `early_fusion`, AND
        `dot_self_modal_lookup` (`+5.0` pts bidir, neither direction down, paired scene `CI_95% > 0`).
      - B1: computes `lookup_vs_fixed` (`lookup_2sched - fixed_single` on OOD-Rotated test); `KEEP` triggers when
        `dot_router` does not pass against lookup (`lookup_2sched` & `dot_self_modal_lookup`) AND `lookup_beats_fixed`.
      - S4: reports `dot_router - early_fusion` on `fresh_id` and `id_test` alongside OOD-Rotated, labeling EF as
        `modular_vs_monolithic`."""
    if dot_rep.get("arm") != "dot_router":
        raise ValueError("First report must be arm == 'dot_router'!")
    if "dot_self_modal_lookup_ood_test" not in dot_rep:
        raise ValueError("Missing 'dot_self_modal_lookup_ood_test' in dot_router report!")
    seed0 = dot_rep["seed"]
    lock0 = dot_rep["p5c_lock_sha256"]
    tr_sha0 = dot_rep["cache_info"]["train_payload_sha256"]
    ev_sha0 = dot_rep["cache_info"]["eval_payload_sha256"]
    hp0 = dict(dot_rep["train_hparams"])
    arch_keys = ("d", "heads", "head_dim", "ff")
    arch0 = {k: dot_rep["cfg"][k] for k in arch_keys}

    by_arm: Dict[str, Dict] = {}
    for r in rival_reps:
        arm_r = str(r.get("arm"))
        if arm_r == "dot_router":
            raise ValueError("Duplicate arm 'dot_router' provided in rival_reps!")
        if arm_r == "dot_uniform6":
            if uniform6_rep is not None:
                raise ValueError("Duplicate arm 'dot_uniform6' provided to compare_p5c_runs!")
            uniform6_rep = r
            continue
        if arm_r in by_arm:
            raise ValueError(f"Duplicate arm {arm_r!r} provided to compare_p5c_runs!")
        if r.get("seed") != seed0 or r.get("p5c_lock_sha256") != lock0:
            raise ValueError(f"Mismatched seed/lock on {arm_r}!")
        if r["cache_info"]["train_payload_sha256"] != tr_sha0 or r["cache_info"]["eval_payload_sha256"] != ev_sha0:
            raise ValueError(f"Mismatched dataset SHA-256 on {arm_r}!")
        if dict(r.get("train_hparams", {})) != hp0:
            raise ValueError(f"Mismatched train_hparams on {arm_r}!")
        if {k: r["cfg"][k] for k in arch_keys} != arch0:
            raise ValueError(f"Mismatched architecture cfg on {arm_r}!")
        by_arm[arm_r] = r

    for req in ("lookup_2sched", "fixed_single", "early_fusion"):
        if req not in by_arm:
            raise ValueError(f"compare_p5c_runs requires '{req}' report!")

    uniform6_check: Optional[Dict] = None
    if uniform6_rep is not None:
        if uniform6_rep.get("arm") != "dot_uniform6":
            raise ValueError(f"uniform6_rep must have arm == 'dot_uniform6', got {uniform6_rep.get('arm')!r}!")
        if uniform6_rep.get("p5c_lock_sha256") != lock0:
            raise ValueError("Mismatched p5c_lock_sha256 on dot_uniform6!")
        if uniform6_rep["cache_info"]["eval_payload_sha256"] != ev_sha0:
            raise ValueError("Mismatched eval_payload_sha256 on dot_uniform6!")
        if {k: uniform6_rep["cfg"][k] for k in arch_keys} != arch0:
            raise ValueError("Mismatched architecture cfg on dot_uniform6!")
        if dict(uniform6_rep.get("train_hparams", {})) != hp0:
            raise ValueError("Mismatched train_hparams on dot_uniform6!")
        exp_best_single = int(uniform6_rep["dev_all_6_schedules_sweep"]["best_single_sched_idx"])
        used_fixed = int(by_arm["fixed_single"]["cfg"]["fixed_sched_idx"])
        if used_fixed != exp_best_single:
            raise ValueError(
                f"fixed_single used fixed_sched_idx={used_fixed}, "
                f"but dot_uniform6 ID-dev best_single_sched_idx={exp_best_single}!"
            )
        uniform6_check = {
            "uniform6_seed": int(uniform6_rep["seed"]),
            "best_single_sched_idx": exp_best_single,
            "fixed_single_matches_uniform6_best": True,
        }

    # Check Fresh-ID learnability (`>= freq_table + 10` pts in BOTH forward & inverse)
    learnability: Dict[str, Dict] = {}
    for label, r in [("dot_router", dot_rep)] + list(by_arm.items()):
        fr = r["fresh_id_vs_freq_table"]
        fg = float(fr["forward"]["em_gain_pts"])
        ig = float(fr["inverse"]["em_gain_pts"])
        ok = bool(fg >= min_fresh_id_gain_over_freq_pts and ig >= min_fresh_id_gain_over_freq_pts)
        lc = r.get("learning_curve", [])
        last_jump = round(float(lc[-1]["id_dev_bidir_pct"] - lc[-2]["id_dev_bidir_pct"]), 2) if len(lc) >= 2 else 0.0
        learnability[label] = {
            "fresh_id_fwd_em_gain_over_freq_pts": fg,
            "fresh_id_inv_em_gain_over_freq_pts": ig,
            "fresh_id_all_ce_gain_nats": float(fr["all"]["ce_gain_nats"]),
            "best_id_dev_step": int(r.get("best_id_dev_step", 0)),
            "last_dev_jump_pts": last_jump,
            "learns_both_dirs_ge_10pts": ok,
        }

    dot_learns = bool(learnability["dot_router"]["learns_both_dirs_ge_10pts"])
    lookup_learns = bool(learnability["lookup_2sched"]["learns_both_dirs_ge_10pts"])
    fixed_learns = bool(learnability["fixed_single"]["learns_both_dirs_ge_10pts"])
    ef_learns = bool(learnability["early_fusion"]["learns_both_dirs_ge_10pts"])
    any_ws_learns = bool(dot_learns or lookup_learns or fixed_learns)

    role_map = {
        "lookup_2sched": "dynamic_routing_vs_2sched_lookup",
        "fixed_single": "order_sensitivity_vs_single_schedule",
        "early_fusion": "modular_vs_monolithic",
    }
    dot_ood = dot_rep["ood_rotated_test"]
    comps: Dict[str, Dict] = {}
    for arm_r in ("lookup_2sched", "fixed_single", "early_fusion"):
        comps[arm_r] = {
            "comparison_role": role_map[arm_r],
            **_score_ood_pair(dot_ood, by_arm[arm_r]["ood_rotated_test"], min_gain_pts),
        }

    # S2: Self-modal lookup control is a REQUIRED +5 comparison for GO (separates dynamic routing from mixed training)
    sm_ood = dot_rep["dot_self_modal_lookup_ood_test"]
    comps["dot_self_modal_lookup"] = {
        "comparison_role": "dynamic_routing_vs_self_modal_2sched",
        "modal_pair_fwd_inv": dot_rep.get("dot_modal_pair_ood_test"),
        **_score_ood_pair(dot_ood, sm_ood, min_gain_pts),
    }

    # B1: Port `lookup_vs_fixed` from `p5_net.py:1549-1555`
    lookup_vs_fixed = _score_ood_pair(
        by_arm["lookup_2sched"]["ood_rotated_test"],
        by_arm["fixed_single"]["ood_rotated_test"],
        min_gain_pts,
    )
    lookup_beats_fixed = bool(lookup_vs_fixed["passes_5pt_codex_gate"])

    # S4: In-distribution `dot_router - early_fusion` on `id_test` (paired scene bootstrap) and `fresh_id`
    dot_vs_ef_id = _score_dot_vs_ef_id(dot_rep, by_arm["early_fusion"])

    all_pass = all(v["passes_5pt_codex_gate"] for v in comps.values())
    dot_passes_vs_lookup = bool(
        comps["lookup_2sched"]["passes_5pt_codex_gate"]
        and comps["dot_self_modal_lookup"]["passes_5pt_codex_gate"]
    )

    if not any_ws_learns:
        if ef_learns:
            verdict = "INCONCLUSIVE_ONLY_EF_LEARNS"
        else:
            verdict = "INCONCLUSIVE_FRESH_ID_BELOW_FREQ_PLUS_10"
    elif not lookup_learns:
        verdict = "INCONCLUSIVE_RIVAL_UNDERTRAINED"
    elif not dot_learns:
        verdict = "INCONCLUSIVE_DOT_UNDERTRAINED"
    elif all_pass:
        verdict = "GO_DOT_ROUTER_BEATS_ALL_RIVALS_ON_OOD_ROTATED"
    elif (not dot_passes_vs_lookup) and lookup_beats_fixed:
        verdict = "KEEP_TASK_DEPENDENT_3CALL_ORDER_CLOSE_LEARNED_ROUTER"
    else:
        verdict = "NO_GO_CLOSE_P5_PRIME"

    out_cmp: Dict = {
        "seed": seed0,
        "verdict": verdict,
        "fresh_id_learnability": learnability,
        "dot_ood_rotated_test": {k: v for k, v in dot_ood.items() if k != "per_base_scene_acc_pct"},
        "lookup_vs_fixed": lookup_vs_fixed,
        "comparisons": comps,
        "dot_vs_early_fusion_in_distribution": dot_vs_ef_id,
    }
    if uniform6_check is not None:
        out_cmp["uniform6_fixed_schedule_check"] = uniform6_check
    return out_cmp


def print_param_table() -> Dict[str, int]:
    ref_p = sum(p.numel() for p in P5cWorkspaceModel(P5cConfig(arm="dot_router")).parameters() if p.requires_grad)
    out = {}
    for arm in ALL_ARMS:
        m = P5cWorkspaceModel(P5cConfig(arm=arm), target_ef_params=ref_p)
        out[arm] = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return out


# -----------------------------------------------------------------------------
# 5. CPU Unit Tests (Params, Aux Label Exactness, Same Batches Across Arms) & 200-Step Smoke
# -----------------------------------------------------------------------------

class P5cWorkspaceCPUTests(unittest.TestCase):
    def test_params_1sqrt_init_bus_signal_and_se2_equivariance(self):
        p_table = print_param_table()
        # lookup_2sched, fixed_single, dot_uniform6 share identical non-router parameter count (zero dead router params!)
        self.assertEqual(p_table["lookup_2sched"], p_table["fixed_single"])
        self.assertEqual(p_table["lookup_2sched"], p_table["dot_uniform6"])
        # dot_router adds exactly router_norm (5*d) + router_mlp (5*d*d + d + d*6 + 6) = 186,630 params at d=192
        self.assertEqual(p_table["dot_router"] - p_table["lookup_2sched"], 5 * 192 + (5 * 192 * 192 + 192 + 192 * 6 + 6))
        # EarlyFusion-1D matches dot_router within < 2.5%
        rel_ef = abs(p_table["early_fusion"] - p_table["dot_router"]) / float(p_table["dot_router"])
        self.assertLess(rel_ef, 0.025, f"Param mismatch: {p_table}")

        # Verify shared init parity across ALL 5 arms on common encoders + head + aux_head,
        # AND across all 4 workspace arms on experts + bus!
        models = {}
        for arm in ALL_ARMS:
            torch.manual_seed(777)
            models[arm] = P5cWorkspaceModel(P5cConfig(arm=arm, d=64, heads=4, head_dim=16, ff=128), target_ef_params=600000).eval()

        sd_ref = dict(models["fixed_single"].named_parameters())
        for arm in ("dot_router", "lookup_2sched", "fixed_single", "dot_uniform6"):
            sd_c = dict(models[arm].named_parameters())
            for k in sd_ref:
                self.assertEqual(float((sd_c[k].detach() - sd_ref[k].detach()).abs().max()), 0.0)
        sd_ef = dict(models["early_fusion"].named_parameters())
        for k in ("part_charge_emb.weight", "part_group_emb.weight", "node_role_emb.weight",
                  "grid_proj.weight", "sym_emb.weight", "head.0.weight", "head.2.weight", "aux_head.weight"):
            self.assertEqual(float((sd_ef[k].detach() - sd_ref[k].detach()).abs().max()), 0.0)

        # Check 1/sqrt(in_features) empirical std on CrossWorkspaceAdapter (d=64 -> expected std = 1/8 = 0.125 >> old 0.02!)
        q_std = float(models["dot_router"].geom_expert.bus_io.q_u.weight.std().item())
        self.assertGreater(q_std, 0.09)
        self.assertLess(q_std, 0.16)

        # Check healthy O(1) Bus write RMS (`RMS(delta_ws) > 0.25`) AND SE(2) rotation equivariance of GeomExpertEGNN
        ds = generate_p5c_dataset(7101, n_base_scenes=4, expand_ood_rotations=False, workers=1)
        pos = torch.as_tensor(ds["pos"], dtype=torch.float32)
        vel = torch.as_tensor(ds["vel"], dtype=torch.float32)
        chg = torch.as_tensor(ds["charge"], dtype=torch.long)
        grp = torch.as_tensor(ds["group"], dtype=torch.long)
        grd = torch.as_tensor(ds["grid"], dtype=torch.float32)
        sym = torch.as_tensor(ds["sym"], dtype=torch.long)
        anc = torch.as_tensor(ds["sensor_anchors"], dtype=torch.float32)

        m = models["dot_router"]
        with torch.no_grad():
            hg, xg, vg, pmask, _, _ = m._encode_modalities(pos[:2], vel[:2], chg[:2], grp[:2], grd[:2], sym[:2], anc[:2])
            u_ws = m._unit_rms(torch.randn(2, N_WS_SLOTS, 64))
            hg1, x1, _, dw1 = m.geom_expert(hg, xg, vg, pmask, u_ws)
            dw_rms = float(dw1.float().pow(2).mean().sqrt().item())
            self.assertGreater(dw_rms, 0.25, f"Bus delta RMS too small: {dw_rms}")

            theta = 0.93
            rot_m = torch.tensor([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=torch.float32)
            hg2, x2, _, dw2 = m.geom_expert(hg, xg @ rot_m.T, vg @ rot_m.T, pmask, u_ws)
            self.assertLess(float((hg1 - hg2).abs().max()), 1e-5)
            self.assertLess(float((dw1 - dw2).abs().max()), 1e-5)
            self.assertLess(float(((x1 @ rot_m.T) - x2).abs().max()), 1e-5)

    def test_aux_targets_exact_labels_rotation_invariance_and_loss_formula(self):
        rng = np.random.default_rng(2027)
        for t_dir in (0, 1):
            for _ in range(32):
                sc0 = p5b.generate_p5b_scene(t_dir, rng, horizontal_0deg=True)
                aux0 = extract_p5b_aux_targets(sc0)
                qop = int(sc0.sym_tokens[5]) - p5b.TOK_QOP_BASE
                if t_dir == 0:
                    self.assertTrue(np.all(aux0[0:5] >= 0) and np.all(aux0[5:9] == -100))
                    if qop == 0:
                        self.assertEqual(int(aux0[0]), sc0.answer // 3)
                        self.assertEqual(int(aux0[1]), sc0.answer % 3)
                else:
                    self.assertTrue(np.all(aux0[0:5] == -100) and np.all(aux0[5:9] >= 0))
                    self.assertEqual(int(aux0[5]), int(sc0.group[sc0.true_emitter]))
                    if qop == 0:
                        self.assertEqual(int(aux0[5]), sc0.answer // 4)
                        self.assertEqual(2 * min(int(aux0[7]), 1) + int(aux0[8]), sc0.answer % 4)

                # Synchronized 90/180/270 deg rotations MUST preserve ALL auxiliary physical component labels 100%!
                for k_rot in (1, 2, 3):
                    sc_r = p5b.rotate_scene_synchronized(sc0, k_rot)
                    aux_r = extract_p5b_aux_targets(sc_r)
                    self.assertTrue(np.array_equal(aux0, aux_r))

        # Verify exact 0.70 * CE_answer + 0.30 * L_aux_components decomposition & zero-loss oracle logits
        ds = generate_p5c_dataset(7102, n_base_scenes=12, expand_ood_rotations=False, workers=1)
        ans_t = torch.as_tensor(ds["answer"], dtype=torch.long)
        dir_t = torch.as_tensor(ds["task_dir"], dtype=torch.long)
        aux_t = torch.as_tensor(ds["aux_targets"], dtype=torch.long)
        lg_rand = torch.randn(12, p5b.N_ANS_CLASSES)
        ax_rand = torch.randn(12, AUX_TOTAL_LOGITS)
        tot_v, ce_v, la_v = compute_p5c_per_sample_losses(lg_rand, ax_rand, ans_t, dir_t, aux_t)
        self.assertLess(float((tot_v - (0.70 * ce_v + 0.30 * la_v)).abs().max()), 1e-6)

        # Construct ground-truth oracle logits (+20 on true class) -> both CE_answer and L_aux_components -> ~0!
        lg_perf = F.one_hot(ans_t, num_classes=p5b.N_ANS_CLASSES).float() * 20.0
        ax_perf = torch.zeros(12, AUX_TOTAL_LOGITS)
        ax_perf[:, 0:2] = F.one_hot(dir_t, num_classes=2).float() * 20.0
        for i in range(12):
            if int(dir_t[i]) == 0:
                for col_i, (_, s0, s1) in enumerate(AUX_SLICES_FWD):
                    ax_perf[i, s0:s1] = F.one_hot(aux_t[i, col_i], num_classes=s1 - s0).float() * 20.0
            else:
                for off_i, (_, s0, s1) in enumerate(AUX_SLICES_INV):
                    ax_perf[i, s0:s1] = F.one_hot(aux_t[i, 5 + off_i], num_classes=s1 - s0).float() * 20.0
        tot_p, ce_p, la_p = compute_p5c_per_sample_losses(lg_perf, ax_perf, ans_t, dir_t, aux_t)
        self.assertLess(float(tot_p.mean().item()), 1e-5)
        self.assertLess(float(ce_p.mean().item()), 1e-5)
        self.assertLess(float(la_p.mean().item()), 1e-5)

    def test_identical_batches_across_arms_parallel_bit_exact_and_freq_table(self):
        # S6: n_base_scenes = 40 > 16 so the multiprocessing Pool path is genuinely exercised!
        ds1 = generate_p5c_dataset(5601, n_base_scenes=40, expand_ood_rotations=True, workers=1)
        ds4 = generate_p5c_dataset(5601, n_base_scenes=40, expand_ood_rotations=True, workers=4)
        self.assertEqual(ds1["answer"].shape[0], 120)
        self.assertEqual(compute_arrays_sha256(ds1), compute_arrays_sha256(ds4))

        import tempfile
        with tempfile.TemporaryDirectory() as tmpd:
            reps = {}
            for arm in ("dot_router", "lookup_2sched", "fixed_single", "early_fusion"):
                reps[arm] = train_and_eval_p5c(
                    arm=arm,
                    seed=0,
                    steps=6,
                    batch_size=8,
                    n_train=32,
                    n_id_dev=12,
                    n_ood_dev_base=4,
                    n_id_test=12,
                    n_ood_test_base=4,
                    n_fresh_id=24,
                    d=32,
                    heads=4,
                    head_dim=8,
                    ff=64,
                    device_str="cpu",
                    cache_dir=tmpd,
                    workers=1,
                    record_first_k_batches=6,
                )
            ref_batches = reps["dot_router"]["recorded_batches"]
            self.assertEqual(len(ref_batches), 6)
            for arm in ("lookup_2sched", "fixed_single", "early_fusion"):
                self.assertEqual(reps[arm]["recorded_batches"], ref_batches)
                self.assertTrue(reps[arm]["cache_info"]["train_cache_hit"])
                self.assertIn("all", reps[arm]["fresh_id_vs_freq_table"])
                self.assertIn("aux_head_diagnostics", reps[arm]["fresh_id_vs_freq_table"])

            cmp_out = compare_p5c_runs(
                reps["dot_router"], [reps["lookup_2sched"], reps["fixed_single"], reps["early_fusion"]]
            )
            self.assertIn("verdict", cmp_out)

    def test_compare_gate_b1_s1_s2_s4_s5(self):
        """Exhaustively test B1 (KEEP via lookup_vs_fixed + INCONCLUSIVE_ONLY_EF_LEARNS), S1 (both dot & lookup
        required above fresh_id floor), S2 (self-modal lookup required +5 for GO), S4 (dot - EF on id_test &
        fresh_id + modular_vs_monolithic role), S5 (duplicate arm error), and optional dot_uniform6 check."""
        n_ood_base = 64
        n_id_base = 64

        def _make_split(fwd_pct: float, inv_pct: float, per_scene_val: float, ce: float = 1.5) -> Dict:
            return {
                "ce_answer": ce,
                "acc_bidir_equal_mean_pct": 0.5 * (fwd_pct + inv_pct),
                "acc_forward_pct": fwd_pct,
                "acc_inverse_pct": inv_pct,
                "per_base_scene_acc_pct": [float(per_scene_val)] * n_ood_base,
            }

        def _make_rep(
            arm: str,
            fresh_fwd_gain: float,
            fresh_inv_gain: float,
            ood_fwd: float,
            ood_inv: float,
            id_acc: float = 40.0,
            self_modal_acc: Optional[float] = None,
            fixed_idx: int = 0,
        ) -> Dict:
            ood_bi = 0.5 * (ood_fwd + ood_inv)
            rep: Dict = {
                "arm": arm,
                "seed": 0,
                "p5c_lock_sha256": "lock_synth_01",
                "cfg": {"d": 192, "heads": 6, "head_dim": 32, "ff": 512, "fixed_sched_idx": fixed_idx},
                "train_hparams": {"steps": 18000, "batch_size": 256, "n_train": 480000, "lr": 1e-3},
                "best_id_dev_step": 16200,
                "cache_info": {
                    "train_payload_sha256": "sha_tr_01",
                    "eval_payload_sha256": "sha_ev_01",
                },
                "fresh_id_vs_freq_table": {
                    "forward": {"n": 2048, "em_gain_pts": fresh_fwd_gain, "ce_gain_nats": 0.4},
                    "inverse": {"n": 2048, "em_gain_pts": fresh_inv_gain, "ce_gain_nats": 0.4},
                    "all": {"n": 4096, "em_gain_pts": 0.5 * (fresh_fwd_gain + fresh_inv_gain), "ce_gain_nats": 0.4},
                },
                "fresh_id": {
                    "ce_answer": 1.65,
                    "acc_bidir_equal_mean_pct": 13.0 + 0.5 * (fresh_fwd_gain + fresh_inv_gain),
                    "acc_forward_pct": 16.0 + fresh_fwd_gain,
                    "acc_inverse_pct": 10.0 + fresh_inv_gain,
                },
                "id_test": {
                    "ce_answer": 1.60,
                    "acc_bidir_equal_mean_pct": id_acc,
                    "acc_forward_pct": id_acc,
                    "acc_inverse_pct": id_acc,
                    "per_base_scene_acc_pct": [float(id_acc)] * n_id_base,
                },
                "ood_rotated_test": _make_split(ood_fwd, ood_inv, ood_bi),
                "learning_curve": [
                    {"step": 16200, "id_dev_bidir_pct": 42.0},
                    {"step": 18000, "id_dev_bidir_pct": 42.2},
                ],
            }
            if arm == "dot_router" and self_modal_acc is not None:
                rep["dot_modal_pair_ood_test"] = [0, 1]
                rep["dot_self_modal_lookup_ood_test"] = _make_split(self_modal_acc, self_modal_acc, self_modal_acc)
            return rep

        # Case (A) [B1]: router fails to beat lookup (30% vs 45%), lookup beats fixed by +20 (45% vs 25%, CI > 0), EF flat
        dot_a = _make_rep("dot_router", 15.0, 15.0, 30.0, 30.0, id_acc=32.0, self_modal_acc=30.0)
        luk_a = _make_rep("lookup_2sched", 30.0, 30.0, 45.0, 45.0, id_acc=46.0)
        fix_a = _make_rep("fixed_single", 20.0, 2.0, 25.0, 25.0, id_acc=26.0)
        ef_a = _make_rep("early_fusion", 2.0, 2.0, 15.0, 15.0, id_acc=18.0)
        out_a = compare_p5c_runs(dot_a, [luk_a, fix_a, ef_a])
        self.assertEqual(out_a["verdict"], "KEEP_TASK_DEPENDENT_3CALL_ORDER_CLOSE_LEARNED_ROUTER")
        self.assertTrue(out_a["lookup_vs_fixed"]["passes_5pt_codex_gate"])
        # S4 check on Case A
        self.assertEqual(out_a["comparisons"]["early_fusion"]["comparison_role"], "modular_vs_monolithic")
        self.assertAlmostEqual(out_a["dot_vs_early_fusion_in_distribution"]["id_test"]["bidir_diff_pts"], 14.0, places=3)
        self.assertAlmostEqual(out_a["dot_vs_early_fusion_in_distribution"]["fresh_id"]["bidir_diff_pts"], 13.0, places=3)

        # Case (B) [B1]: ONLY early_fusion passes fresh-ID floor, workspace arms all stay below +10
        dot_b = _make_rep("dot_router", 3.0, 4.0, 16.0, 16.0, self_modal_acc=16.0)
        luk_b = _make_rep("lookup_2sched", 5.0, 4.0, 17.0, 17.0)
        fix_b = _make_rep("fixed_single", 2.0, 1.0, 14.0, 14.0)
        ef_b = _make_rep("early_fusion", 22.0, 24.0, 28.0, 28.0)
        out_b = compare_p5c_runs(dot_b, [luk_b, fix_b, ef_b])
        self.assertEqual(out_b["verdict"], "INCONCLUSIVE_ONLY_EF_LEARNS")

        # Case (C) [S2]: dot beats external lookup/fixed/EF by >= +8, BUT fails self-modal lookup (+0.5 < +5)
        dot_c = _make_rep("dot_router", 35.0, 35.0, 53.0, 53.0, self_modal_acc=52.5)
        luk_c = _make_rep("lookup_2sched", 28.0, 28.0, 45.0, 45.0)
        fix_c = _make_rep("fixed_single", 18.0, 2.0, 25.0, 25.0)
        ef_c = _make_rep("early_fusion", 20.0, 20.0, 30.0, 30.0)
        out_c = compare_p5c_runs(dot_c, [luk_c, fix_c, ef_c])
        self.assertFalse(out_c["comparisons"]["dot_self_modal_lookup"]["passes_5pt_codex_gate"])
        self.assertEqual(out_c["verdict"], "KEEP_TASK_DEPENDENT_3CALL_ORDER_CLOSE_LEARNED_ROUTER")

        # Case (C2) [GO]: dot ALSO beats self-modal lookup by >= +5 (+8 pts, CI > 0) -> GO!
        dot_go = _make_rep("dot_router", 35.0, 35.0, 53.0, 53.0, self_modal_acc=45.0)
        out_go = compare_p5c_runs(dot_go, [luk_c, fix_c, ef_c])
        self.assertEqual(out_go["verdict"], "GO_DOT_ROUTER_BEATS_ALL_RIVALS_ON_OOD_ROTATED")

        # Case (D) [S1]: dot passes floor (+30/+30), lookup stays at freq table (+1/+1) -> INCONCLUSIVE_RIVAL_UNDERTRAINED
        dot_d = _make_rep("dot_router", 30.0, 30.0, 48.0, 48.0, self_modal_acc=35.0)
        luk_d = _make_rep("lookup_2sched", 1.0, 1.0, 14.0, 14.0)
        fix_d = _make_rep("fixed_single", 1.0, 1.0, 14.0, 14.0)
        ef_d = _make_rep("early_fusion", 1.0, 1.0, 14.0, 14.0)
        out_d = compare_p5c_runs(dot_d, [luk_d, fix_d, ef_d])
        self.assertEqual(out_d["verdict"], "INCONCLUSIVE_RIVAL_UNDERTRAINED")

        # Case (D2) [S1]: lookup passes floor (+30/+30), dot stays below floor (+4/+4) -> INCONCLUSIVE_DOT_UNDERTRAINED
        dot_d2 = _make_rep("dot_router", 4.0, 4.0, 18.0, 18.0, self_modal_acc=18.0)
        out_d2 = compare_p5c_runs(dot_d2, [luk_c, fix_c, ef_c])
        self.assertEqual(out_d2["verdict"], "INCONCLUSIVE_DOT_UNDERTRAINED")

        # Case (E) [NO_GO]: dot & lookup both pass floor, neither dot beats lookup nor lookup beats fixed
        fix_e = _make_rep("fixed_single", 27.0, 27.0, 44.0, 44.0)
        out_e = compare_p5c_runs(dot_a, [luk_a, fix_e, ef_a])
        self.assertEqual(out_e["verdict"], "NO_GO_CLOSE_P5_PRIME")

        # S5: Duplicate rival arm raises ValueError instead of overwriting
        luk_dup_weak = _make_rep("lookup_2sched", 12.0, 12.0, 10.0, 10.0)
        with self.assertRaises(ValueError):
            compare_p5c_runs(dot_go, [luk_c, fix_c, ef_c, luk_dup_weak])
        with self.assertRaises(ValueError):
            compare_p5c_runs(dot_go, [dot_a, luk_c, fix_c, ef_c])

        # Optional dot_uniform6 schedule verification when included in --compare
        u6 = _make_rep("dot_uniform6", 20.0, 20.0, 35.0, 35.0)
        u6["dev_all_6_schedules_sweep"] = {"best_single_sched_idx": 2}
        fix_ok = _make_rep("fixed_single", 18.0, 2.0, 25.0, 25.0, fixed_idx=2)
        out_u6 = compare_p5c_runs(dot_go, [luk_c, fix_ok, ef_c, u6])
        self.assertTrue(out_u6["uniform6_fixed_schedule_check"]["fixed_single_matches_uniform6_best"])
        with self.assertRaises(ValueError):
            compare_p5c_runs(dot_go, [luk_c, fix_c, ef_c, u6])  # fix_c used fixed_idx=0 != 2


def run_cpu_200step_smoke(workers: int = 8) -> Dict:
    """Run a 200-step CPU smoke test across `dot_router`, `lookup_2sched`, `fixed_single`, and `early_fusion`
    on an isolated smoke cache (`n_train = 2,048`, `n_fresh_id = 512`, `batch = 64`, `d = 96`), reporting
    loss curves (`0.70*CE + 0.30*L_aux`), auxiliary accuracies, and `fresh_id` EM/CE vs frequency table."""
    t0 = time.time()
    smoke_cache = os.path.join("temp", "p5c_runs", "smoke_cache_cpu")
    arms_summary: Dict[str, Dict] = {}
    batch_traces: Dict[str, List[List[int]]] = {}

    for arm in ("dot_router", "lookup_2sched", "fixed_single", "early_fusion"):
        rep = train_and_eval_p5c(
            arm=arm,
            seed=0,
            steps=200,
            batch_size=64,
            n_train=2048,
            n_id_dev=128,
            n_ood_dev_base=64,
            n_id_test=128,
            n_ood_test_base=64,
            n_fresh_id=512,
            lr=1.5e-3,
            d=96,
            heads=4,
            head_dim=24,
            ff=256,
            device_str="cpu",
            cache_dir=smoke_cache,
            workers=workers,
            record_first_k_batches=5,
        )
        batch_traces[arm] = rep["recorded_batches"]
        arms_summary[arm] = {
            "n_params_d96": rep["n_params"],
            "train_sec": rep["train_sec"],
            "best_id_dev_step": rep["best_id_dev_step"],
            "first_eval": rep["learning_curve"][0],
            "last_eval": rep["learning_curve"][-1],
            "train_sample_all": rep["train_sample_vs_freq_table"]["all"],
            "fresh_id_forward": rep["fresh_id_vs_freq_table"]["forward"],
            "fresh_id_inverse": rep["fresh_id_vs_freq_table"]["inverse"],
            "fresh_id_all": rep["fresh_id_vs_freq_table"]["all"],
            "fresh_id_aux_diagnostics": rep["fresh_id_vs_freq_table"]["aux_head_diagnostics"],
            "ood_rotated_test_bidir_pct": rep["ood_rotated_test"]["acc_bidir_equal_mean_pct"],
        }

    ref_b = batch_traces["dot_router"]
    all_same_batches = all(v == ref_b for v in batch_traces.values())
    assert all_same_batches, "Batch sequence mismatch across arms in 200-step CPU smoke!"

    return {
        "status": "CPU_200STEP_SMOKE_OK",
        "elapsed_sec": round(time.time() - t0, 2),
        "param_counts_d192": print_param_table(),
        "identical_batches_across_all_arms": all_same_batches,
        "arms_200steps_d96_b64": arms_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="P5' (P5c) 3-Call Workspace Network + Aux Supervision + 480k Pool")
    ap.add_argument("--test", action="store_true", help="Run CPU unit tests")
    ap.add_argument("--smoke-cpu", action="store_true", help="Run 200-step CPU smoke check across arms")
    ap.add_argument("--params", action="store_true", help="Print d=192 parameter table")
    ap.add_argument("--prep-only", action="store_true", help="Pre-generate SHA-verified disk caches (default 480k) on CPU")
    ap.add_argument("--seeds", type=str, default="", help="Comma-separated seeds for --prep-only (e.g. '0,1,2')")
    ap.add_argument("--cache-dir", type=str, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--train", action="store_true", help="Run P5' training + Fresh-ID / OOD-Rotated evaluation")
    ap.add_argument("--arm", type=str, default="dot_router", choices=ALL_ARMS)
    ap.add_argument("--fixed-sched-idx", type=int, default=SCHED_IDX_FWD_DEFAULT)
    ap.add_argument("--lookup-fwd-idx", type=int, default=SCHED_IDX_FWD_DEFAULT)
    ap.add_argument("--lookup-inv-idx", type=int, default=SCHED_IDX_INV_DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=18000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-train", type=int, default=DEFAULT_N_TRAIN)
    ap.add_argument("--n-fresh-id", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ckpt-out", type=str, default="")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--compare", nargs="+", default=None, help="Compare dot_router JSON against rival JSONs")
    args = ap.parse_args()

    if args.compare:
        with open(args.compare[0], "r", encoding="utf-8") as f:
            dot_r = json.load(f)
        rivs = []
        for p in args.compare[1:]:
            with open(p, "r", encoding="utf-8") as f:
                rivs.append(json.load(f))
        print(json.dumps(compare_p5c_runs(dot_r, rivs), indent=2))
        return

    if args.prep_only:
        s_list = [int(x.strip()) for x in args.seeds.split(",") if x.strip()] if args.seeds else [int(args.seed)]
        infos = []
        for s in s_list:
            _, _, inf = prepare_or_load_p5c_caches(
                seed=s,
                n_train=args.n_train,
                n_fresh_id=args.n_fresh_id,
                cache_dir=args.cache_dir,
                workers=args.workers,
            )
            infos.append({"seed": s, **inf})
        print(json.dumps({"prep_results": infos}, indent=2))
        return

    if args.train:
        ckpt_p = args.ckpt_out
        if not ckpt_p and args.out:
            stem = args.out[:-5] if args.out.endswith(".json") else args.out
            ckpt_p = stem + ".pt"
        rep = train_and_eval_p5c(
            arm=args.arm,
            seed=args.seed,
            steps=args.steps,
            batch_size=args.batch_size,
            n_train=args.n_train,
            n_fresh_id=args.n_fresh_id,
            lr=args.lr,
            fixed_sched_idx=args.fixed_sched_idx,
            lookup_fwd_idx=args.lookup_fwd_idx,
            lookup_inv_idx=args.lookup_inv_idx,
            device_str=args.device,
            cache_dir=args.cache_dir,
            workers=args.workers,
            ckpt_out=ckpt_p,
        )
        txt = json.dumps(rep, indent=2)
        print(txt)
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(txt + "\n")
        return

    if args.params:
        print(json.dumps({"param_counts_d192": print_param_table()}, indent=2))
        if not (args.test or args.smoke_cpu):
            return

    run_default_test = not (args.test or args.smoke_cpu)
    if args.test or run_default_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(P5cWorkspaceCPUTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        if not res.wasSuccessful():
            raise SystemExit(1)

    if args.smoke_cpu:
        smoke_rep = run_cpu_200step_smoke(workers=args.workers)
        txt = json.dumps(smoke_rep, indent=2)
        print(txt)
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(txt + "\n")


if __name__ == "__main__":
    main()
