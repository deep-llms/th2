"""P5 Heterogeneous Tri-Modal Global Workspace Network & Codex Baseline Suite (`DOT-Workspace`).

Implements all R53 Codex neural & evaluation requirements (temp/council/R53/03_codex.md §P5):
  1. Identical Expert Budget Across Both Directions & All Workspace Arms:
       - Every rollout executes the EXACT SAME multiset of 4 expert calls: `1 Geom + 1 Grid + 2 Sym`
         (12 valid distinct 4-step schedules over `{0: Geom, 1: Grid, 2: Sym}`).
       - Uses the exact same 3 native geometric experts (`GeomExpertEGNN` with SE(2)-equivariant message passing +
         world-frame sensor/cardinal anchors, `GridExpert2D` with 2D Conv + isotropic distance-biased Spatial Attention,
         `SymExpert1D` with 1D RoPE Transformer) communicating over the same spherical `Global Workspace Bus` (`T_ws`)
         while retaining each modality's detailed private memory.
  2. Four Required Comparison Arms (Shared Coordinate Reference Anchors & Bit-Identical Shared Initialization):
       - `dot_router`     : Proposed `DOT-Workspace` with a learned schedule router (`router_mlp(router_feat.detach())` so
                            router policy-gradient + entropy updates never touch shared modality encoders; 1 rollout =
                            `1 Geom + 1 Grid + 2 Sym` in both training and test, ~0.4665 GFLOP/sample at d=192). Also
                            evaluated with its own modal schedule per question type forced fixed (`forced_lookup_pair`)
                            on OOD test and gated against that self-modal lookup control.
       - `lookup_2sched`  : Codex's sharpest non-router control — SAME 3 native experts and `T_ws` bus (~0.4665 GFLOP/sample),
                            using a fixed 2-schedule lookup table by question type trained on `(best_lookup_fwd_idx,
                            best_lookup_inv_idx)` selected on `ID-Dev` from `dot_uniform12` (if != `(0, 1)`, train both
                            and keep whichever achieves higher `ID-Dev` accuracy).
       - `fixed_single`   : SAME 3 native experts and `T_ws` bus (~0.4665 GFLOP/sample) trained on the single best schedule
                            `best_single_sched_idx` selected across all 12 valid schedules on `ID-Dev` from `dot_uniform12`.
       - `early_fusion`   : `EarlyFusion-1D` monolithic 8-layer 1D Transformer over `[12 Particle + 4 Sensor-Anchor +
                            64 Grid + 16 Sym = 96 tokens]`, matched in total parameters (`ff = 720`, 4.61M vs 4.64M,
                            -0.70%) and active layer count (8 layers), NOT matched in FLOPs: costs ~0.864 GFLOP/sample
                            (`1.85x` the ~0.4665 GFLOP/sample of the workspace arms).
  3. Synchronized OOD Rotation Generalization (`0 deg` Horizontal Wind-Tunnel Train -> `90, 180, 270 deg` OOD Test):
       - In `0 deg` training & ID evaluation, the apparatus is a horizontal corridor (S1, S2 on Left half x < 0; S3, S4
         on Right half x > 0; central vertical aperture baffle; all 4 directional tokens DIR_E..S active so zero token
         embeddings go untrained).
       - At `OOD-Rotated` Dev & Test, scenes are rotated synchronously by `90, 180, 270 deg` (turning the apparatus into
         unseen vertical bottom-to-top, inverted right-to-left, and vertical top-to-bottom tunnels while preserving
         100% ground-truth answer invariance and 100% inverse uniqueness).
  4. Codex Gate (`compare_p5_runs`):
       - Primary metric: Unweighted mean accuracy (%) across BOTH directions (`0.5 * Acc_Fwd + 0.5 * Acc_Inv`) on
         `OOD-Rotated (90/180/270 deg)`.
       - `GO` for `dot_router`: beats EVERY baseline (`lookup_2sched`, `fixed_single`, `early_fusion`) by `>= +5.0`
         percentage points on bidirectional mean AND neither direction decreases (`diff_fwd >= 0` and `diff_inv >= 0`),
         with 95% paired scene-cluster bootstrap CI > 0.
       - Codex fallback distinction: if `lookup_2sched` ties `dot_router` (`dot - lookup < +5.0`) while `lookup_2sched`
         beats `fixed_single` (`>= +5.0`, neither direction decreases), keep the *task-dependent schedule* conclusion
         and CLOSE the *learned dynamic routing* claim.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import itertools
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

from scripts import p5_workspace as p5w

# Expert IDs: 0 = Geom (1 call), 1 = Grid (1 call), 2 = Sym (2 calls)
EXP_GEOM = 0
EXP_GRID = 1
EXP_SYM = 2
EXP_NAMES = ("Geom", "Grid", "Sym")

# Enumerate all 4! / (1! 1! 2!) = 12 distinct schedules of {1 Geom, 1 Grid, 2 Sym}, placing canonical Forward & Inverse first
def _build_all_12_schedules() -> Tuple[Tuple[int, int, int, int], ...]:
    fwd_nat = (EXP_SYM, EXP_GEOM, EXP_GRID, EXP_SYM)  # Sym -> Geom -> Grid -> Sym
    inv_nat = (EXP_GRID, EXP_GEOM, EXP_SYM, EXP_SYM)  # Grid -> Geom -> Sym -> Sym
    ordered: List[Tuple[int, int, int, int]] = [fwd_nat, inv_nat]
    for p in sorted(set(itertools.permutations((EXP_GEOM, EXP_GRID, EXP_SYM, EXP_SYM), 4))):
        if p not in ordered:
            ordered.append(p)
    assert len(ordered) == 12
    return tuple(ordered)


ALL_12_SCHEDULES: Tuple[Tuple[int, int, int, int], ...] = _build_all_12_schedules()
N_SCHEDULES = len(ALL_12_SCHEDULES)  # 12
SCHED_IDX_FWD_DEFAULT = 0  # (Sym, Geom, Grid, Sym)
SCHED_IDX_INV_DEFAULT = 1  # (Grid, Geom, Sym, Sym)

N_WS_SLOTS = 16
VOCAB_SYM = 24
LOCKED_P5_DATA_SEED = 20270105
DEFAULT_CACHE_DIR = os.path.join("temp", "p5_runs", "cache")

# 4 fixed world-frame cardinal beacons (East, North, West, South at radius 3.5) for SE(2)-equivariant EGNN reference
_WORLD_CARDINAL_BEACONS = np.array(
    [[3.5, 0.0], [0.0, 3.5], [-3.5, 0.0], [0.0, -3.5]],
    dtype=np.float32,
)


# -----------------------------------------------------------------------------
# 1. Canonical 0-Degree Horizontal Tunnel Scene Generator & Synchronized OOD Splits
# -----------------------------------------------------------------------------

def _sample_horizontal_tunnel_grid(rng: np.random.Generator) -> np.ndarray:
    """At 0 deg (train & ID), apparatus is oriented horizontally:
      - Sensors S1, S2 sit in the Left chamber (cols 0..2), S3, S4 sit in the Right chamber (cols 5..7);
      - Central vertical perforated baffle sits along cols 3..4 (5..7 wall cells).
    Under synchronized 90/180/270 deg OOD rotations, this horizontal tunnel becomes vertical/inverted tunnels
    never seen during training, while keeping every token ID (S1..S4, DIR_E..S) 100% trained at 0 deg!"""
    grid = np.zeros((4, p5w.GRID_SIZE, p5w.GRID_SIZE), dtype=np.float64)

    # Left chamber: S1 in top-left (rows 0..3, cols 0..2), S2 in bottom-left (rows 4..7, cols 0..2)
    r_s1, c_s1 = int(rng.integers(0, 3)), int(rng.integers(0, 2))
    r_s2, c_s2 = int(rng.integers(4, 7)), int(rng.integers(0, 2))
    # Right chamber: S3 in top-right (rows 0..3, cols 5..7), S4 in bottom-right (rows 4..7, cols 5..7)
    r_s3, c_s3 = int(rng.integers(0, 3)), int(rng.integers(5, 7))
    r_s4, c_s4 = int(rng.integers(4, 7)), int(rng.integers(5, 7))

    for s_id, (sr, sc) in enumerate(((r_s1, c_s1), (r_s2, c_s2), (r_s3, c_s3), (r_s4, c_s4)), start=1):
        grid[2, sr : sr + 2, sc : sc + 2] = float(s_id)

    # Vertical central baffle cells in cols 3..4
    baffle_candidates = [(r, c) for r in range(1, 7) for c in (3, 4) if grid[2, r, c] == 0.0]
    n_walls = int(rng.integers(5, 8))
    picks = rng.choice(len(baffle_candidates), size=min(n_walls, len(baffle_candidates)), replace=False)
    for idx in picks:
        wr, wc = baffle_candidates[int(idx)]
        grid[0, wr, wc] = 1.0

    grid[1] = rng.choice([-1.0, 0.0, 1.0], size=(p5w.GRID_SIZE, p5w.GRID_SIZE), p=[0.30, 0.40, 0.30])
    grid[1][grid[0] > 0.5] = 0.0
    return grid


def generate_canonical_0deg_scene(task_dir: int, rng: np.random.Generator, min_inv_margin: float = 0.18) -> p5w.TriModalScene:
    """Generate one verified 0-deg horizontal-apparatus scene (`task_dir in {0, 1}`)."""
    for _ in range(128):
        grid = _sample_horizontal_tunnel_grid(rng)
        pos, vel, charge, group = p5w._sample_particles(rng, grid[0])
        sym = np.zeros(p5w.SYM_LEN, dtype=np.int64)
        centers = p5w._BASE_CELL_CENTERS.copy()
        anchors = p5w.compute_sensor_anchors(grid[2], centers)
        axes = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)

        if task_dir == 0:
            g_flip = int(rng.integers(0, p5w.N_GROUPS))
            dir_id = int(rng.integers(0, 4))  # all 4 directions trained at 0 deg!
            s_pair = rng.choice(p5w.N_SENSORS, size=2, replace=False)
            qop = int(rng.integers(0, 3))
            sym[0] = p5w.TOK_TASK_FWD
            sym[1] = p5w.TOK_GRP_BASE + g_flip
            sym[2] = p5w.TOK_DIR_BASE + dir_id
            sym[3] = p5w.TOK_SENS_BASE + int(s_pair[0])
            sym[4] = p5w.TOK_SENS_BASE + int(s_pair[1])
            sym[5] = p5w.TOK_QOP_BASE + qop
            sym[6] = p5w.TOK_END
            ans = p5w.solve_forward_from_observables(pos, vel, charge, group, grid, sym)
            return p5w.TriModalScene(0, pos, vel, charge, group, grid, sym, centers, anchors, axes, ans, -1)

        i_star = int(rng.integers(0, p5w.N_PARTICLES))
        post_pos, _ = p5w.step_particles_physics(pos, vel, charge, grid[0], ext_impulse_vec=(0.0, 0.0), n_substeps=1, dt=0.42)
        grid[3] = p5w.synthesize_emitter_sensor_map(post_pos, charge, i_star, grid, centers)

        qop = int(rng.integers(0, 3))
        dir_id = int(rng.integers(0, 4))
        targ_g = int(rng.integers(0, p5w.N_GROUPS))
        s_ref = int(rng.integers(0, p5w.N_SENSORS))
        sym[0] = p5w.TOK_TASK_INV
        sym[1] = p5w.TOK_QOP_BASE + qop
        sym[2] = p5w.TOK_DIR_BASE + dir_id
        sym[3] = p5w.TOK_GRP_BASE + targ_g
        sym[4] = p5w.TOK_SENS_BASE + s_ref
        sym[5] = p5w.TOK_END

        ans, inf_i, marg = p5w.solve_inverse_from_observables(pos, vel, charge, group, grid, sym, cell_centers=centers)
        if inf_i == i_star and marg >= min_inv_margin:
            return p5w.TriModalScene(1, pos, vel, charge, group, grid, sym, centers, anchors, axes, ans, i_star)

    raise RuntimeError("Failed to generate canonical 0-deg scene!")


def _pack_scenes_to_arrays(scenes: Sequence[p5w.TriModalScene], base_scene_ids: Sequence[int]) -> Dict[str, np.ndarray]:
    n = len(scenes)
    pos = np.zeros((n, p5w.N_PARTICLES, 2), dtype=np.float32)
    vel = np.zeros((n, p5w.N_PARTICLES, 2), dtype=np.float32)
    charge = np.zeros((n, p5w.N_PARTICLES), dtype=np.int64)
    group = np.zeros((n, p5w.N_PARTICLES), dtype=np.int64)
    grid = np.zeros((n, 4, p5w.GRID_SIZE, p5w.GRID_SIZE), dtype=np.float32)
    sym = np.zeros((n, p5w.SYM_LEN), dtype=np.int64)
    anchors = np.zeros((n, p5w.N_SENSORS, 2), dtype=np.float32)
    task_dir = np.zeros(n, dtype=np.int64)
    answer = np.zeros(n, dtype=np.int64)
    scene_id = np.asarray(base_scene_ids, dtype=np.int64)

    for i, sc in enumerate(scenes):
        pos[i] = sc.pos.astype(np.float32)
        vel[i] = sc.vel.astype(np.float32)
        charge[i] = sc.charge
        group[i] = sc.group
        grid[i] = sc.grid.astype(np.float32)
        sym[i] = sc.sym_tokens
        anchors[i] = sc.sensor_anchors.astype(np.float32)
        task_dir[i] = sc.task_dir
        answer[i] = sc.answer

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
        "base_scene_id": scene_id,
    }


def _get_mp_context():
    if torch.cuda.is_initialized():
        return mp.get_context("spawn")
    main_mod = sys.modules.get("__main__")
    if getattr(main_mod, "__file__", None) and "forkserver" in mp.get_all_start_methods():
        return mp.get_context("forkserver")
    return mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")


def _gen_p5_chunk_worker(args: Tuple[int, int, int, int, int, bool]) -> Tuple[int, Dict[str, np.ndarray]]:
    """Deterministic per-index SeedSequence worker so `workers=1..N` match bit-for-bit!"""
    split_tag, start_i, end_i, data_seed, run_seed, expand_ood_rotations = args
    scenes: List[p5w.TriModalScene] = []
    base_ids: List[int] = []

    for glob_i in range(start_i, end_i):
        rng_i = np.random.default_rng(
            np.random.SeedSequence([int(split_tag), int(data_seed), int(run_seed), int(glob_i)])
        )
        t_dir = glob_i % 2  # exact 50% Forward / 50% Inverse balance!
        sc0 = generate_canonical_0deg_scene(t_dir, rng_i)
        if expand_ood_rotations:
            for k_rot in (1, 2, 3):  # unseen 90, 180, 270 deg synchronized rotations!
                scenes.append(p5w.rotate_scene_synchronized(sc0, k_rot))
                base_ids.append(glob_i)
        else:
            scenes.append(sc0)
            base_ids.append(glob_i)

    return start_i, _pack_scenes_to_arrays(scenes, base_ids)


def generate_p5_dataset(
    split_tag: int,
    n_base_scenes: int,
    data_seed: int = LOCKED_P5_DATA_SEED,
    run_seed: int = 0,
    expand_ood_rotations: bool = False,
    workers: int = 1,
) -> Dict[str, np.ndarray]:
    n_workers = max(1, int(workers))
    if n_workers == 1 or n_base_scenes <= 16:
        _, out = _gen_p5_chunk_worker((split_tag, 0, n_base_scenes, data_seed, run_seed, expand_ood_rotations))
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
        parts = pool.map(_gen_p5_chunk_worker, tasks)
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


def compute_p5_lock_sha256(data_seed: int = LOCKED_P5_DATA_SEED) -> str:
    h = hashlib.sha256()
    h.update(json.dumps({"schedules": [list(s) for s in ALL_12_SCHEDULES], "seed": data_seed}).encode("utf-8"))
    probe = generate_p5_dataset(9901, n_base_scenes=4, data_seed=data_seed, run_seed=0, expand_ood_rotations=True, workers=1)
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


def prepare_or_load_p5_caches(
    seed: int,
    n_train: int = 48000,
    n_id_dev: int = 512,
    n_ood_dev_base: int = 256,
    n_id_test: int = 512,
    n_ood_test_base: int = 512,
    data_seed: int = LOCKED_P5_DATA_SEED,
    cache_dir: str = DEFAULT_CACHE_DIR,
    workers: int = 16,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, np.ndarray]], Dict]:
    t0 = time.time()
    p5_lock = compute_p5_lock_sha256(data_seed)

    # 1. Eval sets (shared across all seeds & arms!)
    ev_exp = {
        "kind": "p5_eval_sets",
        "p5_lock_sha256": p5_lock,
        "n_id_dev": n_id_dev,
        "n_ood_dev_base": n_ood_dev_base,
        "n_id_test": n_id_test,
        "n_ood_test_base": n_ood_test_base,
    }
    sub_names = ("id_dev", "ood_dev", "id_test", "ood_test")
    ev_hit = False
    if cache_dir:
        efname = (
            f"eval_sets_{p5_lock}.npz"
            if (n_id_dev, n_ood_dev_base, n_id_test, n_ood_test_base) == (512, 256, 512, 512)
            else f"eval_sets_{n_id_dev}_{n_ood_dev_base}_{n_id_test}_{n_ood_test_base}_{p5_lock}.npz"
        )
        epath = os.path.join(cache_dir, efname)
        if os.path.exists(epath):
            flat, emeta = load_verified_npz(epath, ev_exp)
            eval_sets = {sn: {} for sn in sub_names}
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
            "id_dev": generate_p5_dataset(2201, n_id_dev, data_seed, 71, expand_ood_rotations=False, workers=workers),
            "ood_dev": generate_p5_dataset(2202, n_ood_dev_base, data_seed, 72, expand_ood_rotations=True, workers=workers),
            "id_test": generate_p5_dataset(3301, n_id_test, data_seed, 81, expand_ood_rotations=False, workers=workers),
            "ood_test": generate_p5_dataset(3302, n_ood_test_base, data_seed, 82, expand_ood_rotations=True, workers=workers),
        }
        flat_ev = {f"{sn}__{f}": arr for sn, d in eval_sets.items() for f, arr in d.items()}
        ev_sha = save_verified_npz(epath, flat_ev, ev_exp) if epath else compute_arrays_sha256(flat_ev)

    # 2. Per-seed train set (0 deg horizontal apparatus, 50% Fwd / 50% Inv)
    tr_exp = {
        "kind": "p5_train",
        "p5_lock_sha256": p5_lock,
        "seed": int(seed),
        "n_train": int(n_train),
    }
    tr_hit = False
    if cache_dir:
        tfname = f"train_s{seed}_{p5_lock}.npz" if n_train == 48000 else f"train_s{seed}_n{n_train}_{p5_lock}.npz"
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
        train_ds = generate_p5_dataset(1101, n_train, data_seed, 100 + seed, expand_ood_rotations=False, workers=workers)
        tr_sha = save_verified_npz(tpath, train_ds, tr_exp) if tpath else compute_arrays_sha256(train_ds)

    info = {
        "p5_lock_sha256": p5_lock,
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
# 2. Three Native Geometric Experts + Global Workspace Bus + EarlyFusion-1D
# -----------------------------------------------------------------------------

@dataclass
class P5NetConfig:
    arm: str = "dot_router"  # 'dot_router' | 'lookup_2sched' | 'fixed_single' | 'dot_uniform12' | 'early_fusion'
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
    """Bidirectional read/write interface between a modality's native tokens H_m (B, N_m, d) and Workspace Bus U (B, 16, d)."""

    def __init__(self, d: int, heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        # Modality reads from Workspace Bus
        self.norm_m = RMSNorm(d)
        self.norm_u1 = RMSNorm(d)
        self.q_m = nn.Linear(d, heads * head_dim, bias=False)
        self.kv_u = nn.Linear(d, 2 * heads * head_dim, bias=False)
        self.o_m = nn.Linear(heads * head_dim, d, bias=False)

        # Workspace Bus reads updated Modality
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
        delta = (u_mid - u_ws) + self.ws_mlp(self.ws_mlp_norm(u_mid))
        return delta


class GeomExpertEGNN(nn.Module):
    """SE(2)-Equivariant EGNN Expert over 20 geometric nodes:
    12 particles + 4 sensor centroids (S1..S4) + 4 world cardinal beacons (E, N, W, S).
    Uses ONLY SE(2)-invariant scalars (||dx||^2, dx.v_i, dx.v_j, ||v_i||^2) and equivariant vector updates!"""

    def __init__(self, cfg: P5NetConfig):
        super().__init__()
        d = cfg.d
        self.bus_io = CrossWorkspaceAdapter(d, cfg.heads, cfg.head_dim)
        self.n_layers = 2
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
        for cw in self.coord_weights:
            nn.init.normal_(cw.weight, std=0.002)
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
        # 1. Read symbolic/grid context from Workspace Bus
        h = self.bus_io.read_from_bus(h_geom, u_ws)
        x = x_geom
        v = v_geom
        n_nodes = h.shape[1]

        for l_idx in range(self.n_layers):
            # Pairwise relative vectors dx_ij = x_i - x_j: (B, 20, 20, 2)
            dx = x.unsqueeze(2) - x.unsqueeze(1)
            dist2 = (dx * dx).sum(dim=-1, keepdim=True)  # invariant!
            inv_r = torch.rsqrt(dist2 + 0.25)
            dx_unit = dx * inv_r
            # SE(2)-invariant radial velocity projections & speed
            rad_vi = (dx_unit * v.unsqueeze(2)).sum(dim=-1, keepdim=True)
            rad_vj = (dx_unit * v.unsqueeze(1)).sum(dim=-1, keepdim=True)
            v_norm2 = (v * v).sum(dim=-1, keepdim=True).unsqueeze(2).expand(-1, -1, n_nodes, -1)

            hi = h.unsqueeze(2).expand(-1, -1, n_nodes, -1)
            hj = h.unsqueeze(1).expand(-1, n_nodes, -1, -1)
            edge_in = torch.cat([hi, hj, dist2 * 0.1, inv_r, rad_vi, rad_vj + 0.1 * v_norm2], dim=-1)
            m_ij = self.edge_mlps[l_idx](edge_in)  # (B, 20, 20, d)

            # Equivariant velocity & position update on particles (reference anchors stay fixed!)
            f_coef = torch.tanh(self.coord_weights[l_idx](m_ij)) * inv_r  # (B, 20, 20, 1)
            f_vec = (f_coef * dx).mean(dim=2)  # (B, 20, 2)
            pmask = is_particle_mask.to(v.dtype)
            v = v + pmask * (0.35 * f_vec)
            x = x + pmask * (0.35 * v)

            m_agg = m_ij.mean(dim=2)
            h = h + m_agg
            h = h + self.node_mlps[l_idx](self.node_norms[l_idx](h))

        # 2. Write geometric deductions back to Workspace Bus
        delta_ws = self.bus_io.write_to_bus(u_ws, h)
        return h, x, v, delta_ws


class GridExpert2D(nn.Module):
    """2D Grid Expert over 8x8 = 64 cells using 2D Conv + Isotropic Euclidean-Distance Spatial Attention
    (attention distance bias depends ONLY on ||c_i - c_j||_2 -> 100% invariant under 90/180/270 deg rotations!)."""

    def __init__(self, cfg: P5NetConfig):
        super().__init__()
        d = cfg.d
        self.heads = cfg.heads
        self.head_dim = cfg.head_dim
        self.bus_io = CrossWorkspaceAdapter(d, cfg.heads, cfg.head_dim)
        self.n_layers = 2

        self.conv_norms = nn.ModuleList([RMSNorm(d) for _ in range(self.n_layers)])
        # Isotropic 3x3 Conv2d + 1x1 mixing? Standard 3x3 Conv + isotropic attention learns local wall/flux patterns
        self.convs = nn.ModuleList([nn.Conv2d(d, d, kernel_size=3, padding=1, groups=d, bias=False) for _ in range(self.n_layers)])
        self.pw = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(self.n_layers)])

        self.attn_norms = nn.ModuleList([RMSNorm(d) for _ in range(self.n_layers)])
        self.qkv = nn.ModuleList([nn.Linear(d, 3 * cfg.heads * cfg.head_dim, bias=False) for _ in range(self.n_layers)])
        self.o_proj = nn.ModuleList([nn.Linear(cfg.heads * cfg.head_dim, d, bias=False) for _ in range(self.n_layers)])
        self.dist_scale = nn.Parameter(torch.full((self.n_layers, cfg.heads), -0.25))
        self.dist_scale._no_weight_decay = True

        self.mlp_norms = nn.ModuleList([RMSNorm(d) for _ in range(self.n_layers)])
        self.mlps = nn.ModuleList([SwiGLU(d, cfg.ff) for _ in range(self.n_layers)])

        centers = torch.as_tensor(p5w._BASE_CELL_CENTERS.reshape(64, 2), dtype=torch.float32)
        dist_mat = torch.cdist(centers, centers, p=2.0)  # (64, 64), 100% C_4 rotation-equivariant!
        self.register_buffer("grid_dist_mat", dist_mat.view(1, 1, 64, 64), persistent=False)

    def forward(self, h_grid: torch.Tensor, u_ws: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, n, d = h_grid.shape
        h = self.bus_io.read_from_bus(h_grid, u_ws)

        for l_idx in range(self.n_layers):
            c_in = self.conv_norms[l_idx](h).transpose(1, 2).contiguous().view(b, d, p5w.GRID_SIZE, p5w.GRID_SIZE)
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
    """1D Symbolic Transformer Expert over 16 symbolic proposition tokens with 1D RoPE."""

    def __init__(self, cfg: P5NetConfig, max_len: int = p5w.SYM_LEN):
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


def _compute_early_fusion_ff(d: int, target_params: int, n_layers: int = 8) -> int:
    """Match EarlyFusion-1D total parameters closely (< 2% diff) to DOT-Workspace."""
    # Non-FF params per 1D block: 4 * d^2 + 2 * d; plus input embedders + head (~0.15M)
    non_ff = 150000 + n_layers * (4 * d * d + 2 * d)
    rem = max(d * n_layers * 3, target_params - non_ff)
    ff = round((rem / float(n_layers)) / (3.0 * d) / 16.0) * 16
    return max(256, int(ff))


class TriModalWorkspaceModel(nn.Module):
    """Unified wrapper for `dot_router`, `lookup_2sched`, `fixed_single`, `dot_uniform12`, and `early_fusion`.
    Every workspace arm executes the EXACT SAME 1x rollout (`1 Geom + 1 Grid + 2 Sym = 4` expert calls) per sample
    in BOTH training and inference (`1.00x` training FLOPs and `1.00x` test FLOPs across all arms)."""

    def __init__(self, cfg: P5NetConfig, target_ef_params: int = 3850000):
        super().__init__()
        self.cfg = cfg
        d = cfg.d

        # Shared modality feature encoders (with identical world-frame coordinate anchor access!)
        self.part_charge_emb = nn.Embedding(3, d // 2)  # {-1->0, 0->1, +1->2}
        self.part_group_emb = nn.Embedding(4, d // 2)   # {0,1,2} + 3 for non-particle anchor
        self.node_role_emb = nn.Embedding(9, d)         # 0=particle, 1..4=sensor S1..S4, 5..8=beacon E,N,W,S
        self.grid_proj = nn.Linear(10, d)               # [wall, U, sensor_onehot(5), flux_M, center_x, center_y]
        self.sym_emb = nn.Embedding(VOCAB_SYM, d)

        self.register_buffer("beacons_xy", torch.as_tensor(_WORLD_CARDINAL_BEACONS, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "cell_centers_flat",
            torch.as_tensor(p5w._BASE_CELL_CENTERS.reshape(64, 2), dtype=torch.float32),
            persistent=False,
        )

        if cfg.arm != "early_fusion":
            self.ws_init_slots = nn.Parameter(torch.zeros(1, N_WS_SLOTS, d))
            self.ws_init_slots._no_weight_decay = True
            self.ws_seed_proj = nn.Linear(3 * d, d, bias=False)

            # Spherical Global Workspace Translators T_ws and T_out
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

            self.head = nn.Sequential(
                nn.Linear(2 * d, d),
                nn.SiLU(),
                nn.Linear(d, p5w.N_ANS_CLASSES),
            )

            rng_after_shared = torch.get_rng_state()
            # Schedule router scoring the 12 valid {1 Geom, 1 Grid, 2 Sym} schedules from initial scene summary
            self.router_mlp = nn.Sequential(
                nn.Linear(4 * d, d),
                nn.SiLU(),
                nn.Linear(d, N_SCHEDULES),
            )
            self.ef_ff = 0
            torch.set_rng_state(rng_after_shared)
        else:
            # EarlyFusion-1D: quantizes/embeds continuous particle coords/vels + sensor anchors + 64 grid + 16 sym = 96 tokens
            self.ef_part_kin_proj = nn.Linear(4, d)
            self.ef_slot_emb = nn.Parameter(torch.zeros(1, 96, d))
            self.ef_slot_emb._no_weight_decay = True
            n_ef_layers = 8  # matches 4 expert calls x 2 layers = 8 active layers (at 1.85x FLOPs/sample when d=192, ff=720)
            ef_ff = _compute_early_fusion_ff(d, target_params=target_ef_params, n_layers=n_ef_layers)
            self.ef_ff = int(ef_ff)
            self.ef_attn_norms = nn.ModuleList([RMSNorm(d) for _ in range(n_ef_layers)])
            self.ef_qkv = nn.ModuleList([nn.Linear(d, 3 * cfg.heads * cfg.head_dim, bias=False) for _ in range(n_ef_layers)])
            self.ef_o = nn.ModuleList([nn.Linear(cfg.heads * cfg.head_dim, d, bias=False) for _ in range(n_ef_layers)])
            self.ef_mlp_norms = nn.ModuleList([RMSNorm(d) for _ in range(n_ef_layers)])
            self.ef_mlps = nn.ModuleList([SwiGLU(d, ef_ff) for _ in range(n_ef_layers)])
            self.ef_final_norm = RMSNorm(d)
            self.head = nn.Sequential(
                nn.Linear(2 * d, d),
                nn.SiLU(),
                nn.Linear(d, p5w.N_ANS_CLASSES),
            )

        self._init_weights()

    def _init_weights(self) -> None:
        shared = [self.part_charge_emb, self.part_group_emb, self.node_role_emb, self.grid_proj, self.sym_emb, self.head]
        if self.cfg.arm != "early_fusion":
            shared.extend(
                [
                    self.ws_seed_proj,
                    self.w_anchor_in,
                    self.w_anchor_out,
                    self.geom_expert,
                    self.grid_expert,
                    self.sym_expert,
                ]
            )
        else:
            shared.extend([self.ef_part_kin_proj, self.ef_qkv, self.ef_o, self.ef_mlps])

        for root in shared:
            for m in root.modules():
                if isinstance(m, (nn.Linear, nn.Conv2d, nn.Embedding)):
                    nn.init.normal_(m.weight, std=0.02)
                    if getattr(m, "bias", None) is not None:
                        nn.init.zeros_(m.bias)
        if self.cfg.arm != "early_fusion":
            nn.init.normal_(self.ws_init_slots, std=0.02)
            for cw in self.geom_expert.coord_weights:
                nn.init.normal_(cw.weight, std=0.002)
            rng_snap = torch.get_rng_state()
            for m in self.router_mlp.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            torch.set_rng_state(rng_snap)
        else:
            nn.init.normal_(self.ef_slot_emb, std=0.02)

    @staticmethod
    def _unit_rms(x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), (x.shape[-1],), eps=1e-6).to(x.dtype)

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

        # 1. Geom tokens: 12 particles + 4 sensor anchors + 4 cardinal beacons = 20 nodes
        c_idx = (charge + 1).clamp(0, 2)
        p_feat = torch.cat([self.part_charge_emb(c_idx), self.part_group_emb(group)], dim=-1)
        p_roles = torch.zeros((b, 12), dtype=torch.long, device=dev)
        h_part = p_feat + self.node_role_emb(p_roles)

        s_roles = torch.arange(1, 5, dtype=torch.long, device=dev).unsqueeze(0).expand(b, 4)
        b_roles = torch.arange(5, 9, dtype=torch.long, device=dev).unsqueeze(0).expand(b, 4)
        non_p_base = torch.cat(
            [
                self.part_charge_emb(torch.ones((b, 8), dtype=torch.long, device=dev)),
                self.part_group_emb(torch.full((b, 8), 3, dtype=torch.long, device=dev)),
            ],
            dim=-1,
        )
        h_geom = torch.cat([h_part, non_p_base + self.node_role_emb(torch.cat([s_roles, b_roles], dim=1))], dim=1)
        beacons_b = self.beacons_xy.unsqueeze(0).expand(b, 4, 2).to(pos.dtype)
        x_geom = torch.cat([pos, sensor_anchors, beacons_b], dim=1)  # (B, 20, 2)
        v_geom = torch.cat([vel, torch.zeros((b, 8, 2), dtype=vel.dtype, device=dev)], dim=1)
        pmask = torch.cat(
            [torch.ones((1, 12, 1), device=dev), torch.zeros((1, 8, 1), device=dev)],
            dim=1,
        )

        # 2. Grid tokens: 8x8 -> 64 cells with [wall(1), U(1), sensor_onehot(5), flux_M(1), center_xy(2)] = 10 dims
        g_flat = grid.view(b, 4, 64).transpose(1, 2)  # (B, 64, 4)
        sens_oh = F.one_hot(g_flat[:, :, 2].round().long().clamp(0, 4), num_classes=5).to(pos.dtype)
        c_xy = self.cell_centers_flat.unsqueeze(0).expand(b, 64, 2).to(pos.dtype) / 4.0
        g_feat = torch.cat([g_flat[:, :, 0:2], sens_oh, g_flat[:, :, 3:4], c_xy], dim=-1)  # (B, 64, 10)
        h_grid = self.grid_proj(g_feat)

        # 3. Sym tokens: (B, 16, d)
        h_sym = self.sym_emb(sym)
        return h_geom, x_geom, v_geom, pmask, h_grid, h_sym

    def execute_workspace_schedule(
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
    ) -> torch.Tensor:
        """Execute per-sample 4-step schedule indices `sched_ids` in {0..11} (every schedule runs 1G + 1R + 2S!)."""
        b, _, d = w0.shape
        h_geom = h_geom0.clone()
        x_geom = x_geom0.clone()
        v_geom = v_geom0.clone()
        h_grid = h_grid0.clone()
        h_sym = h_sym0.clone()
        w = w0

        sched_table = torch.as_tensor(ALL_12_SCHEDULES, dtype=torch.long, device=w0.device)  # (12, 4)
        seq_4 = sched_table[sched_ids]  # (B, 4) in {0, 1, 2}
        seq_np = seq_4.detach().cpu().numpy()

        for t in range(4):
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
        pooled = torch.cat([q_out.mean(dim=1), h_sym[:, 0, :]], dim=-1)
        return self.head(pooled)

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

        if self.cfg.arm == "early_fusion":
            # [12 particle tokens + 4 sensor anchor tokens + 64 grid tokens + 16 sym tokens = 96 1D tokens]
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
            logits = self.head(torch.cat([tokens.mean(dim=1), tokens[:, 80, :]], dim=-1))
            return {
                "logits": logits,
                "chosen_sched_idx": torch.full((b,), -1, dtype=torch.long, device=dev),
            }

        # Initialize Global Workspace Bus W_0 (B, 16, d)
        seed_summary = self.ws_seed_proj(
            torch.cat([h_geom[:, :12, :].mean(dim=1), h_grid.mean(dim=1), h_sym.mean(dim=1)], dim=-1)
        )
        w0 = self._unit_rms(self.ws_init_slots.to(pos.dtype) + seed_summary.unsqueeze(1))
        a_in = self.w_anchor_in(self.norm_w0_in(w0))
        a_out = self.w_anchor_out(self.norm_w0_out(w0))

        # Router reads ONLY detached input summaries so REINFORCE + entropy gradients NEVER update shared encoders!
        router_feat = torch.cat(
            [h_sym[:, 0, :], h_sym.mean(dim=1), h_grid.mean(dim=1), h_geom[:, :12, :].mean(dim=1)],
            dim=-1,
        )
        router_logits = self.router_mlp(router_feat.detach())  # (B, 12)

        if forced_sched_idx is not None:
            chosen_idx = forced_sched_idx
        elif self.cfg.arm == "fixed_single":
            chosen_idx = torch.full((b,), int(self.cfg.fixed_sched_idx), dtype=torch.long, device=dev)
        elif self.cfg.arm == "lookup_2sched":
            # Question-type 2-schedule table from observable first token (`TOK_TASK_FWD` vs `TOK_TASK_INV`)
            is_inv = sym[:, 0] == p5w.TOK_TASK_INV
            chosen_idx = torch.where(
                is_inv,
                torch.full((b,), int(self.cfg.lookup_inv_idx), dtype=torch.long, device=dev),
                torch.full((b,), int(self.cfg.lookup_fwd_idx), dtype=torch.long, device=dev),
            )
        elif self.cfg.arm == "dot_uniform12":
            if self.training:
                chosen_idx = torch.randint(0, N_SCHEDULES, (b,), device=dev)
            else:
                # Never route dot_uniform12 via untrained router_mlp! Default eval uses canonical 2-schedule (0, 1)
                # unless an explicit forced_sched_idx / forced_lookup_pair is supplied during the 12-schedule sweep.
                is_inv = sym[:, 0] == p5w.TOK_TASK_INV
                chosen_idx = torch.where(
                    is_inv,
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

        logits1 = self.execute_workspace_schedule(
            h_geom, x_geom, v_geom, pmask, h_grid, h_sym, w0, a_in, a_out, chosen_idx
        )
        out_dict: Dict[str, torch.Tensor] = {
            "logits": logits1,
            "router_logits": router_logits,
            "chosen_sched_idx": chosen_idx,
        }
        return out_dict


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


# -----------------------------------------------------------------------------
# 3. Evaluation, Dev Schedule Selection, and Codex Bidirectional Gate
# -----------------------------------------------------------------------------

@torch.no_grad()
def evaluate_p5_model(
    model: TriModalWorkspaceModel,
    ds: Dict[str, np.ndarray],
    device: torch.device,
    forced_sched_int: Optional[int] = None,
    forced_lookup_pair: Optional[Tuple[int, int]] = None,
    batch_size: int = 256,
) -> Dict:
    model.eval()
    n = ds["answer"].shape[0]
    corr_list: List[np.ndarray] = []
    sched_list: List[np.ndarray] = []

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        pos = torch.as_tensor(ds["pos"][start:end], dtype=torch.float32, device=device)
        vel = torch.as_tensor(ds["vel"][start:end], dtype=torch.float32, device=device)
        chg = torch.as_tensor(ds["charge"][start:end], dtype=torch.long, device=device)
        grp = torch.as_tensor(ds["group"][start:end], dtype=torch.long, device=device)
        grd = torch.as_tensor(ds["grid"][start:end], dtype=torch.float32, device=device)
        sym = torch.as_tensor(ds["sym"][start:end], dtype=torch.long, device=device)
        anc = torch.as_tensor(ds["sensor_anchors"][start:end], dtype=torch.float32, device=device)
        ans = ds["answer"][start:end]

        if forced_lookup_pair is not None:
            is_inv = sym[:, 0] == p5w.TOK_TASK_INV
            f_idx = torch.where(
                is_inv,
                torch.full((end - start,), int(forced_lookup_pair[1]), dtype=torch.long, device=device),
                torch.full((end - start,), int(forced_lookup_pair[0]), dtype=torch.long, device=device),
            )
        elif forced_sched_int is not None:
            f_idx = torch.full((end - start,), int(forced_sched_int), dtype=torch.long, device=device)
        else:
            f_idx = None
        out = model(pos, vel, chg, grp, grd, sym, anc, forced_sched_idx=f_idx)
        pred = out["logits"].argmax(dim=-1).cpu().numpy()
        corr_list.append((pred == ans).astype(np.float64))
        sched_list.append(out["chosen_sched_idx"].cpu().numpy())

    corr = np.concatenate(corr_list, axis=0)
    scheds = np.concatenate(sched_list, axis=0)
    t_dir = ds["task_dir"]
    fwd_m = t_dir == 0
    inv_m = t_dir == 1

    acc_fwd = 100.0 * float(corr[fwd_m].mean()) if np.any(fwd_m) else 0.0
    acc_inv = 100.0 * float(corr[inv_m].mean()) if np.any(inv_m) else 0.0
    acc_bidir = 0.5 * (acc_fwd + acc_inv)

    # Cluster accuracy by independent base_scene_id (each OOD base scene generated 3 rotated variants 90/180/270!)
    base_ids = ds["base_scene_id"]
    uniq_b = sorted(int(b_id) for b_id in set(base_ids.tolist()))
    per_base_acc = [100.0 * float(corr[base_ids == b_id].mean()) for b_id in uniq_b]

    # Top schedule frequencies per direction
    fwd_hist = np.bincount(np.clip(scheds[fwd_m], 0, N_SCHEDULES - 1), minlength=N_SCHEDULES).tolist() if (np.any(fwd_m) and scheds[0] >= 0) else []
    inv_hist = np.bincount(np.clip(scheds[inv_m], 0, N_SCHEDULES - 1), minlength=N_SCHEDULES).tolist() if (np.any(inv_m) and scheds[0] >= 0) else []

    return {
        "acc_bidir_equal_mean_pct": acc_bidir,
        "acc_forward_pct": acc_fwd,
        "acc_inverse_pct": acc_inv,
        "expert_calls_per_sample": {"Geom": 1, "Grid": 1, "Sym": 2, "total": 4},
        "fwd_schedule_counts_12": fwd_hist,
        "inv_schedule_counts_12": inv_hist,
        "per_base_scene_acc_pct": [round(v, 4) for v in per_base_acc],
    }


def _extract_qop_ids(ds: Dict[str, np.ndarray]) -> np.ndarray:
    """Extract question-operator ID `qop in {0, 1, 2}` from observable input `sym` tokens:
    Fwd (`task_dir == 0`) stores `TOK_QOP_BASE + qop` at `sym[:, 5]`; Inv (`task_dir == 1`) at `sym[:, 1]`."""
    sym = ds["sym"]
    t_dir = ds["task_dir"]
    raw = np.where(t_dir == 0, sym[:, 5], sym[:, 1]) - p5w.TOK_QOP_BASE
    return np.clip(raw, 0, 2).astype(np.int64)


def evaluate_train_majority_baselines(
    train_ds: Dict[str, np.ndarray],
    eval_ds: Dict[str, np.ndarray],
) -> Dict:
    """Codex R55/03 learnability baseline: fit majority answer class strictly on `train_ds` by `(task_dir, qop)`
    (and also by `task_dir` alone for reference), then score on `eval_ds` (e.g. `ID-Dev`)."""
    tr_dir = train_ds["task_dir"]
    tr_qop = _extract_qop_ids(train_ds)
    tr_ans = train_ds["answer"]

    # 1. Primary (R55/03): majority class on train per (task_dir, qop)
    table_dq: Dict[Tuple[int, int], int] = {}
    for d_val in (0, 1):
        m_d = tr_dir == d_val
        fallback_c = int(np.bincount(tr_ans[m_d], minlength=p5w.N_ANS_CLASSES).argmax()) if np.any(m_d) else 0
        for q_val in (0, 1, 2):
            m_dq = m_d & (tr_qop == q_val)
            if np.any(m_dq):
                table_dq[(d_val, q_val)] = int(np.bincount(tr_ans[m_dq], minlength=p5w.N_ANS_CLASSES).argmax())
            else:
                table_dq[(d_val, q_val)] = fallback_c

    ev_dir = eval_ds["task_dir"]
    ev_qop = _extract_qop_ids(eval_ds)
    ev_ans = eval_ds["answer"]
    pred_dq = np.array([table_dq[(int(d), int(q))] for d, q in zip(ev_dir, ev_qop)], dtype=np.int64)
    corr_dq = (pred_dq == ev_ans).astype(np.float64)
    fwd_m = ev_dir == 0
    inv_m = ev_dir == 1
    acc_fwd_dq = 100.0 * float(corr_dq[fwd_m].mean()) if np.any(fwd_m) else 0.0
    acc_inv_dq = 100.0 * float(corr_dq[inv_m].mean()) if np.any(inv_m) else 0.0

    # 2. Secondary reference: majority class on train per task_dir only
    maj_fwd_c = int(np.bincount(tr_ans[tr_dir == 0], minlength=p5w.N_ANS_CLASSES).argmax()) if np.any(tr_dir == 0) else 0
    maj_inv_c = int(np.bincount(tr_ans[tr_dir == 1], minlength=p5w.N_ANS_CLASSES).argmax()) if np.any(tr_dir == 1) else 0
    pred_d = np.where(ev_dir == 0, maj_fwd_c, maj_inv_c)
    corr_d = (pred_d == ev_ans).astype(np.float64)
    acc_fwd_d = 100.0 * float(corr_d[fwd_m].mean()) if np.any(fwd_m) else 0.0
    acc_inv_d = 100.0 * float(corr_d[inv_m].mean()) if np.any(inv_m) else 0.0

    return {
        "by_dir_and_qop_from_train": {
            "acc_bidir_equal_mean_pct": round(0.5 * (acc_fwd_dq + acc_inv_dq), 3),
            "acc_forward_pct": round(acc_fwd_dq, 3),
            "acc_inverse_pct": round(acc_inv_dq, 3),
            "train_majority_class_map": {f"dir{d}_qop{q}": c for (d, q), c in sorted(table_dq.items())},
        },
        "by_dir_only_from_train": {
            "acc_bidir_equal_mean_pct": round(0.5 * (acc_fwd_d + acc_inv_d), 3),
            "acc_forward_pct": round(acc_fwd_d, 3),
            "acc_inverse_pct": round(acc_inv_d, 3),
            "train_majority_classes": {"fwd": maj_fwd_c, "inv": maj_inv_c},
        },
    }


def evaluate_r55_step1_uniform12_screening(
    model: TriModalWorkspaceModel,
    train_ds: Dict[str, np.ndarray],
    eval_sets: Dict[str, Dict[str, np.ndarray]],
    dev_12_sweep: Dict,
    device: torch.device,
    min_learn_over_maj_pts: float = 10.0,
    min_lookup_gain_pts: float = 5.0,
) -> Dict:
    """Execute the full R55 + R55/03 Step-1 screening protocol on the FINAL `dot_uniform12` checkpoint:
      - Lock `best_single_sched_idx` and `(best_lookup_fwd_idx, best_lookup_inv_idx)` from `ID-Dev` 12-schedule sweep.
      - Compare against `train`-derived `(task_dir, qop)` majority-class baseline on `ID-Dev` (`>= +10` pts each dir).
      - Evaluate BOTH locked `best_single` and locked `best_lookup_2sched` on `OOD-Rotated Dev` (screening) AND
        `OOD-Rotated Test` (confirmation), keeping `per_base_scene_acc_pct` for paired scene-cluster 95% bootstrap CI.
      - Also evaluate Codex R55/03 diagnostic schedule `Sym -> Grid -> Geom -> Sym` on `OOD-Rotated Dev`."""
    bs = int(dev_12_sweep["best_single_sched_idx"])
    bf = int(dev_12_sweep["best_lookup_fwd_idx"])
    bi = int(dev_12_sweep["best_lookup_inv_idx"])
    sggs_idx = ALL_12_SCHEDULES.index((EXP_SYM, EXP_GRID, EXP_GEOM, EXP_SYM))

    maj_id_dev = evaluate_train_majority_baselines(train_ds, eval_sets["id_dev"])
    maj_dq = maj_id_dev["by_dir_and_qop_from_train"]

    id_dev_single = evaluate_p5_model(model, eval_sets["id_dev"], device, forced_sched_int=bs)
    id_dev_lookup = evaluate_p5_model(model, eval_sets["id_dev"], device, forced_lookup_pair=(bf, bi))

    ood_dev_single = evaluate_p5_model(model, eval_sets["ood_dev"], device, forced_sched_int=bs)
    ood_dev_lookup = evaluate_p5_model(model, eval_sets["ood_dev"], device, forced_lookup_pair=(bf, bi))
    ood_dev_diag_sggs = evaluate_p5_model(model, eval_sets["ood_dev"], device, forced_sched_int=sggs_idx)

    ood_test_single = evaluate_p5_model(model, eval_sets["ood_test"], device, forced_sched_int=bs)
    ood_test_lookup = evaluate_p5_model(model, eval_sets["ood_test"], device, forced_lookup_pair=(bf, bi))

    # Learnability check on ID-Dev (>= +10 pts over train (dir, qop) majority in EACH direction!)
    lkp_fwd_margin = float(id_dev_lookup["acc_forward_pct"] - maj_dq["acc_forward_pct"])
    lkp_inv_margin = float(id_dev_lookup["acc_inverse_pct"] - maj_dq["acc_inverse_pct"])
    sng_fwd_margin = float(id_dev_single["acc_forward_pct"] - maj_dq["acc_forward_pct"])
    sng_inv_margin = float(id_dev_single["acc_inverse_pct"] - maj_dq["acc_inverse_pct"])

    lookup_learns_both = bool(lkp_fwd_margin >= min_learn_over_maj_pts and lkp_inv_margin >= min_learn_over_maj_pts)
    single_learns_both = bool(sng_fwd_margin >= min_learn_over_maj_pts and sng_inv_margin >= min_learn_over_maj_pts)

    def _diff_summary(lkp_ev: Dict, ref_ev: Dict) -> Dict:
        d_bi = float(lkp_ev["acc_bidir_equal_mean_pct"] - ref_ev["acc_bidir_equal_mean_pct"])
        d_fw = float(lkp_ev["acc_forward_pct"] - ref_ev["acc_forward_pct"])
        d_in = float(lkp_ev["acc_inverse_pct"] - ref_ev["acc_inverse_pct"])
        _, ci, n_sc = paired_scene_bootstrap_ci(
            lkp_ev["per_base_scene_acc_pct"], ref_ev["per_base_scene_acc_pct"]
        )
        return {
            "bidir_diff_pts": round(d_bi, 3),
            "fwd_diff_pts": round(d_fw, 3),
            "inv_diff_pts": round(d_in, 3),
            "scene_ci95_pts": [round(ci[0], 3), round(ci[1], 3)],
            "n_base_scenes": n_sc,
            "neither_direction_decreased": bool(d_fw >= 0.0 and d_in >= 0.0),
            "passes_5pt_gate": bool(d_bi >= min_lookup_gain_pts and d_fw >= 0.0 and d_in >= 0.0 and ci[0] > 0.0),
        }

    ood_dev_lkp_vs_single = _diff_summary(ood_dev_lookup, ood_dev_single)
    ood_dev_lkp_vs_diag_sggs = _diff_summary(ood_dev_lookup, ood_dev_diag_sggs)
    ood_test_lkp_vs_single = _diff_summary(ood_test_lookup, ood_test_single)

    ci_high_dev = float(ood_dev_lkp_vs_single["scene_ci95_pts"][1])
    if not lookup_learns_both:
        step1_verdict = "INCONCLUSIVE_ID_DEV_BELOW_MAJORITY_PLUS_10"
    elif ood_dev_lkp_vs_single["passes_5pt_gate"]:
        step1_verdict = "PASS_STEP1_OPEN_DEDICATED_TRAINING_ARMS"
    elif single_learns_both and ci_high_dev < min_lookup_gain_pts:
        step1_verdict = "STOP_P5_BATCH_SINGLE_SCHEDULE_SUFFICIENT_AT_THIS_CHECKPOINT"
    else:
        step1_verdict = "STOP_P5_BATCH_GATE_FAILED_SINGLE_SUFFICIENCY_UNDECIDED"

    return {
        "checkpoint_used": "final_step_locked_r55",
        "step1_verdict": step1_verdict,
        "locked_best_single_idx": bs,
        "locked_best_single_schedule": [EXP_NAMES[e] for e in ALL_12_SCHEDULES[bs]],
        "locked_best_lookup_pair": [bf, bi],
        "locked_best_lookup_schedules": {
            "fwd": [EXP_NAMES[e] for e in ALL_12_SCHEDULES[bf]],
            "inv": [EXP_NAMES[e] for e in ALL_12_SCHEDULES[bi]],
        },
        "diagnostic_sym_grid_geom_sym_idx": sggs_idx,
        "id_dev_majority_baselines": maj_id_dev,
        "id_dev_learnability_check": {
            "min_required_gain_over_train_dir_qop_majority_pts": min_learn_over_maj_pts,
            "lookup_fwd_gain_pts": round(lkp_fwd_margin, 3),
            "lookup_inv_gain_pts": round(lkp_inv_margin, 3),
            "lookup_passes_both_dirs": lookup_learns_both,
            "single_fwd_gain_pts": round(sng_fwd_margin, 3),
            "single_inv_gain_pts": round(sng_inv_margin, 3),
            "single_passes_both_dirs": single_learns_both,
        },
        "ood_rotated_dev_lookup_minus_best_single": ood_dev_lkp_vs_single,
        "ood_rotated_dev_lookup_minus_diag_sym_grid_geom_sym": ood_dev_lkp_vs_diag_sggs,
        "ood_rotated_test_confirmation_lookup_minus_best_single": ood_test_lkp_vs_single,
        "id_dev_best_single": {k: v for k, v in id_dev_single.items() if k != "per_base_scene_acc_pct"},
        "id_dev_best_lookup_2sched": {k: v for k, v in id_dev_lookup.items() if k != "per_base_scene_acc_pct"},
        "ood_rotated_dev_best_single": ood_dev_single,
        "ood_rotated_dev_best_lookup_2sched": ood_dev_lookup,
        "ood_rotated_dev_diag_sym_grid_geom_sym": ood_dev_diag_sggs,
        "ood_rotated_test_best_single": ood_test_single,
        "ood_rotated_test_best_lookup_2sched": ood_test_lookup,
    }


@torch.no_grad()
def evaluate_all_12_schedules_on_dev(
    model: TriModalWorkspaceModel,
    dev_ds: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict:
    """Evaluate all 12 valid `{1 Geom, 1 Grid, 2 Sym}` schedules on dev to pick:
      1) Best single fixed schedule across both directions (`best_single_sched_idx`), AND
      2) Best 2-schedule question-type lookup table (`best_fwd_sched_idx`, `best_inv_sched_idx`)."""
    per_sched = []
    for s_idx, tup in enumerate(ALL_12_SCHEDULES):
        ev = evaluate_p5_model(model, dev_ds, device, forced_sched_int=s_idx)
        per_sched.append(
            {
                "sched_idx": s_idx,
                "schedule": [EXP_NAMES[e] for e in tup],
                "acc_bidir_pct": round(ev["acc_bidir_equal_mean_pct"], 3),
                "acc_fwd_pct": round(ev["acc_forward_pct"], 3),
                "acc_inv_pct": round(ev["acc_inverse_pct"], 3),
            }
        )
    best_single = max(per_sched, key=lambda x: x["acc_bidir_pct"])["sched_idx"]
    best_fwd = max(per_sched, key=lambda x: x["acc_fwd_pct"])["sched_idx"]
    best_inv = max(per_sched, key=lambda x: x["acc_inv_pct"])["sched_idx"]
    return {
        "best_single_sched_idx": best_single,
        "best_single_schedule": [EXP_NAMES[e] for e in ALL_12_SCHEDULES[best_single]],
        "best_lookup_fwd_idx": best_fwd,
        "best_lookup_inv_idx": best_inv,
        "all_12_dev_table": per_sched,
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
    """Analytical forward GFLOPs/sample (2 * MACs / 1e9). At d=192, ff=512, ef_ff=720:
    workspace arms = ~0.4665 GFLOP/sample; early_fusion = ~0.8640 GFLOP/sample (~1.85x workspace)."""
    hd = heads * head_dim
    if arm == "early_fusion":
        n_tok, n_lay = 96, 8
        mac_layer = n_tok * (3 * d * hd + hd * d + 3 * d * ef_ff) + 2 * heads * (n_tok * n_tok * head_dim)
        mac_head = 12 * 4 * d + 4 * 4 * d + 64 * 10 * d + (2 * d * d + d * p5w.N_ANS_CLASSES)
        return round(2.0 * (n_lay * mac_layer + mac_head) / 1e9, 4)

    nw = N_WS_SLOTS  # 16
    def mac_bus(nm: int) -> int:
        read_mac = nm * (d * hd + hd * d) + nw * (2 * d * hd) + 2 * heads * nm * nw * head_dim
        write_mac = nw * (d * hd + hd * d + 3 * d * (2 * d)) + nm * (2 * d * hd) + 2 * heads * nw * nm * head_dim
        return read_mac + write_mac

    # 1 Geom (20 nodes, 2 layers, 400 pairs) + 1 Grid (64 cells, 2 layers) + 2 Sym (16 tokens, 2x2 layers)
    mac_geom = mac_bus(20) + 2 * (400 * ((2 * d + 4) * d + d * d + d) + 20 * (3 * d * ff))
    mac_grid = mac_bus(64) + 2 * (64 * (9 * d + d * d + 3 * d * hd + hd * d + 3 * d * ff) + 2 * heads * 64 * 64 * head_dim)
    mac_sym1 = mac_bus(16) + 2 * (16 * (3 * d * hd + hd * d + 3 * d * ff) + 2 * heads * 16 * 16 * head_dim)
    mac_misc = 64 * 10 * d + 3 * d * d + nw * (2 * d * d) + (4 * d * d + d * N_SCHEDULES) + (2 * d * d + d * p5w.N_ANS_CLASSES)
    return round(2.0 * (mac_geom + mac_grid + 2 * mac_sym1 + mac_misc) / 1e9, 4)


def _check_arm_inconclusive(rep: Dict, label: str, min_id_test_bidir_pct: float) -> List[str]:
    reasons: List[str] = []
    id_bi = float(rep["id_test"]["acc_bidir_equal_mean_pct"])
    if id_bi < min_id_test_bidir_pct:
        reasons.append(f"{label}: id_test_bidir={id_bi:.2f}% < min_threshold={min_id_test_bidir_pct:.2f}%")
    steps = int(rep["train_hparams"]["steps"])
    best_step = int(rep["best_id_dev_step"])
    curve = rep.get("learning_curve", [])
    if best_step == steps and len(curve) >= 2:
        last_gain = float(curve[-1]["id_dev_bidir_pct"]) - float(curve[-2]["id_dev_bidir_pct"])
        if last_gain > 1.0:
            reasons.append(
                f"{label}: best_id_dev_step==steps ({steps}) and final id_dev gain +{last_gain:.2f} > 1.0 pt"
            )
    return reasons


def _score_pair_vs_dot(dot_ood: Dict, rival_ood: Dict, min_gain_pts: float) -> Dict:
    diff_bidir = float(dot_ood["acc_bidir_equal_mean_pct"] - rival_ood["acc_bidir_equal_mean_pct"])
    diff_fwd = float(dot_ood["acc_forward_pct"] - rival_ood["acc_forward_pct"])
    diff_inv = float(dot_ood["acc_inverse_pct"] - rival_ood["acc_inverse_pct"])
    _, ci, n_sc = paired_scene_bootstrap_ci(
        dot_ood["per_base_scene_acc_pct"], rival_ood["per_base_scene_acc_pct"]
    )
    return {
        "ood_bidir_diff_pts": round(diff_bidir, 3),
        "ood_fwd_diff_pts": round(diff_fwd, 3),
        "ood_inv_diff_pts": round(diff_inv, 3),
        "scene_ci95_pts": [round(ci[0], 3), round(ci[1], 3)],
        "n_base_scenes": n_sc,
        "neither_direction_decreased": bool(diff_fwd >= 0.0 and diff_inv >= 0.0),
        "passes_5pt_codex_gate": bool(
            diff_bidir >= min_gain_pts and diff_fwd >= 0.0 and diff_inv >= 0.0 and ci[0] > 0.0
        ),
    }


def compare_p5_runs(
    dot_rep: Dict,
    rival_reps: Sequence[Dict],
    rival_names: Optional[Sequence[str]] = None,
    uniform12_rep: Optional[Dict] = None,
    min_gain_pts: float = 5.0,
    min_id_test_bidir_pct: float = 20.0,
    require_uniform12_match: bool = True,
) -> Dict:
    """Evaluate Codex P5 gate (`+5.0` pts bidirectional equal mean, neither direction decreases, scene-cluster CI > 0),
    enforcing full rival set (`lookup_2sched`, `fixed_single`, `early_fusion`), self-modal lookup gating on `dot_router`,
    hyperparameter/dataset parity, `fixed_single == best_single_sched_idx`, and `INCONCLUSIVE` checks."""
    if dot_rep.get("arm") != "dot_router":
        raise ValueError(f"First argument to compare_p5_runs must have arm=='dot_router', got {dot_rep.get('arm')!r}")
    if "cfg" not in dot_rep or "train_hparams" not in dot_rep:
        raise ValueError("Missing 'cfg' or 'train_hparams' in dot_router report JSON!")
    if "dot_self_modal_lookup_ood_test" not in dot_rep:
        raise ValueError("Missing 'dot_self_modal_lookup_ood_test' in dot_router report JSON!")

    seed0 = dot_rep["seed"]
    lock0 = dot_rep["p5_lock_sha256"]
    tr_sha0 = dot_rep["cache_info"]["train_payload_sha256"]
    ev_sha0 = dot_rep["cache_info"]["eval_payload_sha256"]
    arch_keys = ("d", "heads", "head_dim", "ff")
    arch0 = {k: dot_rep["cfg"][k] for k in arch_keys}
    hp0 = dict(dot_rep["train_hparams"])

    # Separate optional `dot_uniform12` if included inside `rival_reps`
    filtered_rivals: List[Tuple[str, Dict]] = []
    for idx, r in enumerate(rival_reps):
        raw_name = (
            str(rival_names[idx])
            if (rival_names is not None and idx < len(rival_names))
            else str(r.get("_source_file", f"{r.get('arm', 'unknown')}_{idx}.json"))
        )
        if r.get("arm") == "dot_uniform12":
            if uniform12_rep is not None:
                raise ValueError("Multiple dot_uniform12 reports provided to compare_p5_runs!")
            uniform12_rep = r
            continue
        filtered_rivals.append((raw_name, r))

    seen_names = set()
    arms_present = set()
    lookup_entries: List[Tuple[str, Dict]] = []
    fixed_entries: List[Tuple[str, Dict]] = []

    def _assert_parity_with_dot(r: Dict, label: str) -> None:
        if r.get("seed") != seed0 or r.get("p5_lock_sha256") != lock0:
            raise ValueError(f"Mismatched seed or lock between dot_router and {label}!")
        if (
            r["cache_info"]["train_payload_sha256"] != tr_sha0
            or r["cache_info"]["eval_payload_sha256"] != ev_sha0
        ):
            raise ValueError(f"Mismatched dataset SHA-256 between dot_router and {label}!")
        if "cfg" not in r or "train_hparams" not in r:
            raise ValueError(f"Missing 'cfg' or 'train_hparams' in {label}!")
        r_arch = {k: r["cfg"][k] for k in arch_keys}
        if r_arch != arch0:
            raise ValueError(f"Architecture mismatch in {label}: expected {arch0}, got {r_arch}")
        if dict(r["train_hparams"]) != hp0:
            raise ValueError(f"Train hyperparameter mismatch in {label}: expected {hp0}, got {r['train_hparams']}")

    if uniform12_rep is not None:
        if uniform12_rep.get("arm") != "dot_uniform12":
            raise ValueError(f"uniform12_rep must have arm=='dot_uniform12', got {uniform12_rep.get('arm')!r}")
        _assert_parity_with_dot(uniform12_rep, "dot_uniform12")

    dot_ood = dot_rep["ood_rotated_test"]
    comparisons: Dict[str, Dict] = {}
    inconclusive_reasons: List[str] = _check_arm_inconclusive(dot_rep, "dot_router", min_id_test_bidir_pct)

    for key_name, r in filtered_rivals:
        if key_name in seen_names:
            raise ValueError(f"Duplicate rival file label {key_name!r} in compare_p5_runs!")
        seen_names.add(key_name)
        _assert_parity_with_dot(r, key_name)
        arm_r = str(r.get("arm"))
        arms_present.add(arm_r)
        if arm_r == "lookup_2sched":
            lookup_entries.append((key_name, r))
        elif arm_r == "fixed_single":
            fixed_entries.append((key_name, r))

        inconclusive_reasons.extend(_check_arm_inconclusive(r, key_name, min_id_test_bidir_pct))
        comparisons[key_name] = {
            "arm": arm_r,
            **_score_pair_vs_dot(dot_ood, r["ood_rotated_test"], min_gain_pts),
        }

    required_arms = {"lookup_2sched", "fixed_single", "early_fusion"}
    missing_arms = sorted(required_arms - arms_present)
    if missing_arms:
        raise ValueError(f"compare_p5_runs requires all 3 rivals {sorted(required_arms)}; missing: {missing_arms}")

    # Assert fixed_single used the exact best_single_sched_idx selected on ID-Dev from dot_uniform12!
    expected_best_single: Optional[int] = None
    if uniform12_rep is not None:
        expected_best_single = int(uniform12_rep["dev_all_12_schedules_sweep"]["best_single_sched_idx"])
    for f_name, f_rep in fixed_entries:
        ref_u12 = f_rep.get("uniform12_ref")
        exp_idx = expected_best_single if expected_best_single is not None else (
            int(ref_u12["best_single_sched_idx"]) if ref_u12 and "best_single_sched_idx" in ref_u12 else None
        )
        if require_uniform12_match and exp_idx is None:
            raise ValueError(
                f"Cannot verify {f_name} fixed_sched_idx against dot_uniform12 best_single_sched_idx: "
                "pass dot_uniform12 JSON via --uniform12-json (or include it in --compare)!"
            )
        if exp_idx is not None and int(f_rep["cfg"]["fixed_sched_idx"]) != exp_idx:
            raise ValueError(
                f"{f_name} used fixed_sched_idx={f_rep['cfg']['fixed_sched_idx']}, "
                f"but dot_uniform12 ID-Dev best_single_sched_idx={exp_idx}!"
            )

    # Self-modal lookup controls on dot_router (separates dynamic per-scene routing from mixed-schedule training!)
    self_modal_ood = dot_rep["dot_self_modal_lookup_ood_test"]
    comparisons["__dot_self_modal_lookup_ood__"] = {
        "arm": "dot_self_modal_lookup",
        "modal_pair": dot_rep.get("dot_modal_pair_ood_test"),
        **_score_pair_vs_dot(dot_ood, self_modal_ood, min_gain_pts),
    }
    self_modal_iddev = dot_rep.get("dot_self_modal_iddev_lookup_ood_test")
    if self_modal_iddev is not None:
        comparisons["__dot_self_modal_lookup_iddev__"] = {
            "arm": "dot_self_modal_iddev_lookup",
            "modal_pair": dot_rep.get("dot_modal_pair_id_dev"),
            **_score_pair_vs_dot(dot_ood, self_modal_iddev, min_gain_pts),
        }

    all_pass = all(v["passes_5pt_codex_gate"] for v in comparisons.values())
    # Primary external lookup_2sched is whichever passed lookup_2sched entry had highest ID-Dev bidirectional accuracy
    best_lookup_name, best_lookup_rep = max(
        lookup_entries, key=lambda kv: float(kv[1]["id_dev"]["acc_bidir_equal_mean_pct"])
    )
    best_fixed_name, best_fixed_rep = max(
        fixed_entries, key=lambda kv: float(kv[1]["id_dev"]["acc_bidir_equal_mean_pct"])
    )
    dot_passes_vs_external_lookup = all(
        comparisons[k]["passes_5pt_codex_gate"] for k, _ in lookup_entries
    )

    l_ood = best_lookup_rep["ood_rotated_test"]
    f_ood = best_fixed_rep["ood_rotated_test"]
    d_bi = float(l_ood["acc_bidir_equal_mean_pct"] - f_ood["acc_bidir_equal_mean_pct"])
    d_f = float(l_ood["acc_forward_pct"] - f_ood["acc_forward_pct"])
    d_i = float(l_ood["acc_inverse_pct"] - f_ood["acc_inverse_pct"])
    _, ci_lf, _ = paired_scene_bootstrap_ci(l_ood["per_base_scene_acc_pct"], f_ood["per_base_scene_acc_pct"])
    lookup_beats_fixed = bool(d_bi >= min_gain_pts and d_f >= 0.0 and d_i >= 0.0 and ci_lf[0] > 0.0)

    if inconclusive_reasons:
        verdict = "INCONCLUSIVE_UNDERCONVERGED_OR_NEAR_CHANCE"
    elif all_pass:
        verdict = "GO_LEARNED_DYNAMIC_ROUTER_BEATS_LOOKUP_AND_ALL_BASELINES"
    elif (not dot_passes_vs_external_lookup) and lookup_beats_fixed:
        verdict = "KEEP_TASK_DEPENDENT_SCHEDULE_CLAIM_CLOSE_LEARNED_ROUTER_CLAIM"
    else:
        verdict = "NO_GO_CLOSE_P5"

    return {
        "candidate": f"{dot_rep['arm']}_s{seed0}",
        "verdict": verdict,
        "inconclusive_reasons": inconclusive_reasons,
        "dot_ood_bidir_pct": round(dot_ood["acc_bidir_equal_mean_pct"], 3),
        "dot_ood_fwd_pct": round(dot_ood["acc_forward_pct"], 3),
        "dot_ood_inv_pct": round(dot_ood["acc_inverse_pct"], 3),
        "selected_lookup_rival": best_lookup_name,
        "selected_fixed_rival": best_fixed_name,
        "lookup_vs_fixed": {
            "ood_bidir_diff_pts": round(d_bi, 3),
            "ood_fwd_diff_pts": round(d_f, 3),
            "ood_inv_diff_pts": round(d_i, 3),
            "scene_ci95_pts": [round(ci_lf[0], 3), round(ci_lf[1], 3)],
            "passes_5pt_codex_gate": lookup_beats_fixed,
        },
        "comparisons": comparisons,
    }


# -----------------------------------------------------------------------------
# 4. Full Training Pipeline (`18,000` steps, `batch_size = 256`)
# -----------------------------------------------------------------------------

def train_and_eval_p5(
    arm: str,
    seed: int = 0,
    steps: int = 18000,
    batch_size: int = 256,
    n_train: int = 48000,
    n_id_dev: int = 512,
    n_ood_dev_base: int = 256,
    n_id_test: int = 512,
    n_ood_test_base: int = 512,
    lr: float = 1e-3,
    d: int = 192,
    heads: int = 6,
    head_dim: int = 32,
    ff: int = 512,
    fixed_sched_idx: int = SCHED_IDX_FWD_DEFAULT,
    lookup_fwd_idx: int = SCHED_IDX_FWD_DEFAULT,
    lookup_inv_idx: int = SCHED_IDX_INV_DEFAULT,
    uniform12_ref: Optional[Dict] = None,
    device_str: str = "cpu",
    cache_dir: str = DEFAULT_CACHE_DIR,
    workers: int = 16,
    ckpt_out: str = "",
) -> Dict:
    train_ds, eval_sets, cache_info = prepare_or_load_p5_caches(
        seed=seed,
        n_train=n_train,
        n_id_dev=n_id_dev,
        n_ood_dev_base=n_ood_dev_base,
        n_id_test=n_id_test,
        n_ood_test_base=n_ood_test_base,
        cache_dir=cache_dir,
        workers=workers,
    )

    device = torch.device(device_str)
    ref_cfg = P5NetConfig(arm="dot_router", d=d, heads=heads, head_dim=head_dim, ff=ff)
    target_ef = sum(p.numel() for p in TriModalWorkspaceModel(ref_cfg).parameters() if p.requires_grad)

    torch.manual_seed(30000 + seed)
    np.random.seed(30000 + seed)
    cfg = P5NetConfig(
        arm=arm,
        d=d,
        heads=heads,
        head_dim=head_dim,
        ff=ff,
        fixed_sched_idx=fixed_sched_idx,
        lookup_fwd_idx=lookup_fwd_idx,
        lookup_inv_idx=lookup_inv_idx,
    )
    model = TriModalWorkspaceModel(cfg, target_ef_params=target_ef).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = build_optimizer(model, lr=lr, weight_decay=0.05)

    pos_t = torch.as_tensor(train_ds["pos"], dtype=torch.float32, device=device)
    vel_t = torch.as_tensor(train_ds["vel"], dtype=torch.float32, device=device)
    chg_t = torch.as_tensor(train_ds["charge"], dtype=torch.long, device=device)
    grp_t = torch.as_tensor(train_ds["group"], dtype=torch.long, device=device)
    grd_t = torch.as_tensor(train_ds["grid"], dtype=torch.float32, device=device)
    sym_t = torch.as_tensor(train_ds["sym"], dtype=torch.long, device=device)
    anc_t = torch.as_tensor(train_ds["sensor_anchors"], dtype=torch.float32, device=device)
    ans_t = torch.as_tensor(train_ds["answer"], dtype=torch.long, device=device)

    warmup = max(1, steps // 20)
    eval_every = max(1, steps // 10)
    batch_rng = np.random.default_rng(60000 + seed)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    best_id_dev = -1.0
    best_step = 0
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    curve: List[Dict] = []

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

        b_idx = torch.as_tensor(batch_rng.integers(0, n_train, size=batch_size), dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)

        # Exact 1.00x training FLOP parity across ALL arms (1 single 4-expert rollout per sample per step!):
        # For `dot_router`: first 20% of steps explore uniform schedules (eps=1.0), then decay eps 0.30 -> 0.05
        # while training `router_mlp` via within-question-token group-mean advantage policy gradient from task NLL.
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if arm == "dot_router":
                u_steps = max(1, int(0.20 * steps))
                if step <= u_steps:
                    eps = 1.0
                else:
                    frac = (step - u_steps) / float(max(1, steps - u_steps))
                    eps = 0.30 * (1.0 - frac) + 0.05 * frac
                out = model(
                    pos_t[b_idx], vel_t[b_idx], chg_t[b_idx], grp_t[b_idx],
                    grd_t[b_idx], sym_t[b_idx], anc_t[b_idx], sample_router_eps=eps
                )
                ce_vec = F.cross_entropy(out["logits"], ans_t[b_idx], reduction="none")
                task_loss = ce_vec.mean()
                with torch.no_grad():
                    ce_det = ce_vec.detach().float()
                    is_inv_b = sym_t[b_idx, 0] == p5w.TOK_TASK_INV
                    adv = torch.zeros_like(ce_det)
                    for mask_g in (~is_inv_b, is_inv_b):
                        if int(mask_g.sum()) > 1:
                            gv = ce_det[mask_g]
                            adv[mask_g] = (gv.mean() - gv) / (gv.std(unbiased=False) + 1e-3)
                    adv = adv.clamp(-3.0, 3.0)
                log_p = F.log_softmax(out["router_logits"].float(), dim=-1)
                p_dist = log_p.exp()
                chosen_lp = log_p.gather(1, out["chosen_sched_idx"].unsqueeze(1)).squeeze(1)
                ent = -(p_dist * log_p).sum(dim=-1).mean()
                router_loss = -(adv * chosen_lp).mean() - 0.015 * ent
                loss = task_loss + 0.12 * router_loss
            else:
                out = model(
                    pos_t[b_idx], vel_t[b_idx], chg_t[b_idx], grp_t[b_idx],
                    grd_t[b_idx], sym_t[b_idx], anc_t[b_idx]
                )
                loss = F.cross_entropy(out["logits"], ans_t[b_idx])

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if t_win is not None and step == warmup + 200:
            if device.type == "cuda":
                torch.cuda.synchronize()
            timed_200_ms = 1000.0 * (time.time() - t_win) / 200.0

        if step % eval_every == 0 or step == steps:
            # For dot_uniform12 (R55): ALWAYS take the final step checkpoint (never select by untrained router_mlp!);
            # for all other arms, select checkpoint strictly by ID-Dev bidirectional accuracy (zero OOD leakage!).
            id_ev = evaluate_p5_model(model, eval_sets["id_dev"], device)
            ood_ev = evaluate_p5_model(model, eval_sets["ood_dev"], device)
            curve.append(
                {
                    "step": step,
                    "loss": round(float(loss.item()), 4),
                    "id_dev_bidir_pct": round(id_ev["acc_bidir_equal_mean_pct"], 2),
                    "ood_dev_bidir_pct": round(ood_ev["acc_bidir_equal_mean_pct"], 2),
                }
            )
            if arm == "dot_uniform12":
                if step == steps:
                    best_id_dev = id_ev["acc_bidir_equal_mean_pct"]
                    best_step = int(steps)
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            elif id_ev["acc_bidir_equal_mean_pct"] >= best_id_dev:
                best_id_dev = id_ev["acc_bidir_equal_mean_pct"]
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
    id_dev_final = evaluate_p5_model(model, eval_sets["id_dev"], device)
    ood_dev_final = evaluate_p5_model(model, eval_sets["ood_dev"], device)
    id_test_final = evaluate_p5_model(model, eval_sets["id_test"], device)
    ood_test_final = evaluate_p5_model(model, eval_sets["ood_test"], device)

    dev_12_sweep = None
    r55_step1_screening = None
    dot_modal_pair_ood: Optional[List[int]] = None
    dot_modal_pair_id_dev: Optional[List[int]] = None
    dot_self_modal_lookup_ood_test: Optional[Dict] = None
    dot_self_modal_iddev_lookup_ood_test: Optional[Dict] = None

    id_dev_majority_baselines = evaluate_train_majority_baselines(train_ds, eval_sets["id_dev"])

    if arm in ("dot_router", "dot_uniform12"):
        dev_12_sweep = evaluate_all_12_schedules_on_dev(model, eval_sets["id_dev"], device)
        if arm == "dot_uniform12":
            r55_step1_screening = evaluate_r55_step1_uniform12_screening(
                model=model,
                train_ds=train_ds,
                eval_sets=eval_sets,
                dev_12_sweep=dev_12_sweep,
                device=device,
            )
            bs = int(dev_12_sweep["best_single_sched_idx"])
            bf = int(dev_12_sweep["best_lookup_fwd_idx"])
            bi = int(dev_12_sweep["best_lookup_inv_idx"])
            dev_12_sweep["canonical_01_differs_from_best_lookup"] = bool((bf, bi) != (0, 1))
            dev_12_sweep["dev_selected_fixed_single_ood_dev"] = r55_step1_screening["ood_rotated_dev_best_single"]
            dev_12_sweep["dev_selected_lookup_2sched_ood_dev"] = r55_step1_screening["ood_rotated_dev_best_lookup_2sched"]
            dev_12_sweep["dev_selected_fixed_single_ood_test"] = r55_step1_screening["ood_rotated_test_best_single"]
            dev_12_sweep["dev_selected_lookup_2sched_ood_test"] = r55_step1_screening["ood_rotated_test_best_lookup_2sched"]
        elif arm == "dot_router":
            m_fwd_ood = int(np.argmax(ood_test_final["fwd_schedule_counts_12"]))
            m_inv_ood = int(np.argmax(ood_test_final["inv_schedule_counts_12"]))
            m_fwd_id = int(np.argmax(id_dev_final["fwd_schedule_counts_12"]))
            m_inv_id = int(np.argmax(id_dev_final["inv_schedule_counts_12"]))
            dot_modal_pair_ood = [m_fwd_ood, m_inv_ood]
            dot_modal_pair_id_dev = [m_fwd_id, m_inv_id]
            dot_self_modal_lookup_ood_test = evaluate_p5_model(
                model, eval_sets["ood_test"], device, forced_lookup_pair=(m_fwd_ood, m_inv_ood)
            )
            if (m_fwd_id, m_inv_id) != (m_fwd_ood, m_inv_ood):
                dot_self_modal_iddev_lookup_ood_test = evaluate_p5_model(
                    model, eval_sets["ood_test"], device, forced_lookup_pair=(m_fwd_id, m_inv_id)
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
        "n_id_dev": int(n_id_dev),
        "n_ood_dev_base": int(n_ood_dev_base),
        "n_id_test": int(n_id_test),
        "n_ood_test_base": int(n_ood_test_base),
    }
    schedule_spec: Dict = {"arm": arm}
    if arm == "fixed_single":
        schedule_spec["fixed_sched_idx"] = int(fixed_sched_idx)
        schedule_spec["fixed_schedule"] = [EXP_NAMES[e] for e in ALL_12_SCHEDULES[int(fixed_sched_idx)]]
    elif arm == "lookup_2sched":
        schedule_spec["lookup_fwd_idx"] = int(lookup_fwd_idx)
        schedule_spec["lookup_inv_idx"] = int(lookup_inv_idx)
        schedule_spec["lookup_fwd_schedule"] = [EXP_NAMES[e] for e in ALL_12_SCHEDULES[int(lookup_fwd_idx)]]
        schedule_spec["lookup_inv_schedule"] = [EXP_NAMES[e] for e in ALL_12_SCHEDULES[int(lookup_inv_idx)]]

    out_rep = {
        "arm": arm,
        "seed": seed,
        "n_params": n_params,
        "cfg": cfg_dict,
        "train_hparams": train_hparams,
        "schedule_spec": schedule_spec,
        "uniform12_ref": uniform12_ref,
        "best_id_dev_step": best_step,
        "checkpoint_selection_rule": "final_step_locked_r55" if arm == "dot_uniform12" else "max_id_dev_bidir",
        "saved_ckpt_path": ckpt_out,
        "p5_lock_sha256": cache_info["p5_lock_sha256"],
        "cache_info": cache_info,
        "timed_200_ms_per_step": timed_200_ms,
        "train_sec": round(train_sec, 3),
        "eval_sec": round(eval_sec, 3),
        "id_dev_majority_baselines": id_dev_majority_baselines,
        "id_dev": {k: v for k, v in id_dev_final.items() if k != "per_base_scene_acc_pct"},
        "ood_rotated_dev": {k: v for k, v in ood_dev_final.items() if k != "per_base_scene_acc_pct"},
        "id_test": id_test_final,
        "ood_rotated_test": ood_test_final,
        "dev_all_12_schedules_sweep": dev_12_sweep,
        "r55_step1_screening": r55_step1_screening,
        "learning_curve": curve,
    }
    if arm == "dot_router":
        out_rep["dot_modal_pair_ood_test"] = dot_modal_pair_ood
        out_rep["dot_modal_pair_id_dev"] = dot_modal_pair_id_dev
        out_rep["dot_self_modal_lookup_ood_test"] = dot_self_modal_lookup_ood_test
        if dot_self_modal_iddev_lookup_ood_test is not None:
            out_rep["dot_self_modal_iddev_lookup_ood_test"] = dot_self_modal_iddev_lookup_ood_test
    return out_rep


def print_param_table() -> Dict[str, int]:
    ref_p = sum(p.numel() for p in TriModalWorkspaceModel(P5NetConfig(arm="dot_router")).parameters() if p.requires_grad)
    out = {}
    for arm in ("dot_router", "lookup_2sched", "fixed_single", "dot_uniform12", "early_fusion"):
        m = TriModalWorkspaceModel(P5NetConfig(arm=arm), target_ef_params=ref_p)
        out[arm] = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return out


# -----------------------------------------------------------------------------
# 5. CPU Unit Tests
# -----------------------------------------------------------------------------

class P5WorkspaceNetCPUTests(unittest.TestCase):
    def test_12_schedules_all_use_exact_1geom_1grid_2sym_and_shared_init(self):
        self.assertEqual(len(ALL_12_SCHEDULES), 12)
        for s in ALL_12_SCHEDULES:
            self.assertEqual(s.count(EXP_GEOM), 1)
            self.assertEqual(s.count(EXP_GRID), 1)
            self.assertEqual(s.count(EXP_SYM), 2)

        # Verify shared experts & bus initialize bit-identically across dot_router, lookup_2sched, fixed_single
        torch.manual_seed(555)
        m_dot = TriModalWorkspaceModel(P5NetConfig(arm="dot_router", d=48, heads=4, head_dim=12, ff=96)).eval()
        torch.manual_seed(555)
        m_lkp = TriModalWorkspaceModel(P5NetConfig(arm="lookup_2sched", d=48, heads=4, head_dim=12, ff=96)).eval()
        torch.manual_seed(555)
        m_fix = TriModalWorkspaceModel(P5NetConfig(arm="fixed_single", d=48, heads=4, head_dim=12, ff=96)).eval()

        sd_dot = dict(m_dot.named_parameters())
        sd_lkp = dict(m_lkp.named_parameters())
        sd_fix = dict(m_fix.named_parameters())
        # Verify router_feat is detached: REINFORCE + entropy loss updates router_mlp ONLY, zero grad on shared encoders!
        ds = generate_p5_dataset(7700, n_base_scenes=4, expand_ood_rotations=False, workers=1)
        m_det = TriModalWorkspaceModel(P5NetConfig(arm="dot_router", d=48, heads=4, head_dim=12, ff=96)).train()
        m_det.zero_grad(set_to_none=True)
        out_det = m_det(
            torch.as_tensor(ds["pos"]),
            torch.as_tensor(ds["vel"]),
            torch.as_tensor(ds["charge"], dtype=torch.long),
            torch.as_tensor(ds["group"], dtype=torch.long),
            torch.as_tensor(ds["grid"]),
            torch.as_tensor(ds["sym"], dtype=torch.long),
            torch.as_tensor(ds["sensor_anchors"]),
            sample_router_eps=0.5,
        )
        lp = F.log_softmax(out_det["router_logits"].float(), dim=-1)
        r_only_loss = -lp.mean()
        r_only_loss.backward()
        self.assertGreater(float(m_det.router_mlp[0].weight.grad.abs().max()), 0.0)
        for enc in (m_det.part_charge_emb, m_det.part_group_emb, m_det.node_role_emb, m_det.grid_proj, m_det.sym_emb):
            for p in enc.parameters():
                self.assertTrue(p.grad is None or float(p.grad.abs().max()) == 0.0)

        # Also verify bit-identical shared init across dot_router, lookup_2sched, fixed_single
        for name in sd_lkp:
            self.assertEqual(float((sd_dot[name].detach() - sd_lkp[name].detach()).abs().max()), 0.0)
            self.assertEqual(float((sd_dot[name].detach() - sd_fix[name].detach()).abs().max()), 0.0)

    def test_egnn_se2_rotation_equivariance_and_batch_dispatch_parity(self):
        ds = generate_p5_dataset(7701, n_base_scenes=4, expand_ood_rotations=False, workers=1)
        pos = torch.as_tensor(ds["pos"], dtype=torch.float32)
        vel = torch.as_tensor(ds["vel"], dtype=torch.float32)
        chg = torch.as_tensor(ds["charge"], dtype=torch.long)
        grp = torch.as_tensor(ds["group"], dtype=torch.long)
        grd = torch.as_tensor(ds["grid"], dtype=torch.float32)
        sym = torch.as_tensor(ds["sym"], dtype=torch.long)
        anc = torch.as_tensor(ds["sensor_anchors"], dtype=torch.float32)

        torch.manual_seed(111)
        m = TriModalWorkspaceModel(P5NetConfig(arm="dot_router", d=48, heads=4, head_dim=12, ff=96)).eval()
        with torch.no_grad():
            # Batch vs singleton parity across mixed schedules
            forced = torch.tensor([0, 1, 5, 9], dtype=torch.long)
            out_b = m(pos, vel, chg, grp, grd, sym, anc, forced_sched_idx=forced)["logits"]
            out_s = torch.cat(
                [
                    m(
                        pos[i : i + 1], vel[i : i + 1], chg[i : i + 1], grp[i : i + 1],
                        grd[i : i + 1], sym[i : i + 1], anc[i : i + 1], forced_sched_idx=forced[i : i + 1]
                    )["logits"]
                    for i in range(4)
                ],
                dim=0,
            )
            self.assertLess(float((out_b - out_s).abs().max()), 1e-5)

            # Verify pure SE(2) equivariance of GeomExpertEGNN when rotating (x, v) by arbitrary angle theta!
            hg, xg, vg, pmask, _, _ = m._encode_modalities(pos[:2], vel[:2], chg[:2], grp[:2], grd[:2], sym[:2], anc[:2])
            u_ws = torch.randn(2, N_WS_SLOTS, 48)
            theta = 1.13  # arbitrary continuous angle in radians
            rot_mat = torch.tensor([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=torch.float32)
            xg_rot = xg @ rot_mat.T
            vg_rot = vg @ rot_mat.T
            hg1, x1, v1, dw1 = m.geom_expert(hg, xg, vg, pmask, u_ws)
            hg2, x2, v2, dw2 = m.geom_expert(hg, xg_rot, vg_rot, pmask, u_ws)
            self.assertLess(float((hg1 - hg2).abs().max()), 1e-5)
            self.assertLess(float((dw1 - dw2).abs().max()), 1e-5)
            self.assertLess(float(((x1 @ rot_mat.T) - x2).abs().max()), 1e-5)

    def test_parallel_workers_bit_exact_and_end_to_end_cpu_smoke_and_gate(self):
        p_table = print_param_table()
        rel_ef = abs(p_table["early_fusion"] - p_table["dot_router"]) / float(p_table["dot_router"])
        self.assertLess(rel_ef, 0.03, f"EarlyFusion param mismatch: {p_table}")

        ds1 = generate_p5_dataset(5501, n_base_scenes=12, expand_ood_rotations=True, workers=1)
        ds3 = generate_p5_dataset(5501, n_base_scenes=12, expand_ood_rotations=True, workers=3)
        self.assertEqual(compute_arrays_sha256(ds1), compute_arrays_sha256(ds3))

        reps = {}
        for arm in ("dot_uniform12", "dot_router", "early_fusion"):
            reps[arm] = train_and_eval_p5(
                arm=arm,
                seed=0,
                steps=4,
                batch_size=8,
                n_train=16,
                n_id_dev=8,
                n_ood_dev_base=4,
                n_id_test=8,
                n_ood_test_base=4,
                d=32,
                heads=4,
                head_dim=8,
                ff=64,
                device_str="cpu",
                cache_dir="",
                workers=1,
            )
        sw = reps["dot_uniform12"]["dev_all_12_schedules_sweep"]
        s1 = reps["dot_uniform12"]["r55_step1_screening"]
        self.assertEqual(reps["dot_uniform12"]["best_id_dev_step"], 4)
        self.assertEqual(reps["dot_uniform12"]["checkpoint_selection_rule"], "final_step_locked_r55")
        self.assertIsNotNone(s1)
        self.assertIn("per_base_scene_acc_pct", s1["ood_rotated_dev_best_single"])
        self.assertIn("per_base_scene_acc_pct", s1["ood_rotated_dev_best_lookup_2sched"])
        self.assertIn("per_base_scene_acc_pct", s1["ood_rotated_dev_diag_sym_grid_geom_sym"])
        self.assertIn("scene_ci95_pts", s1["ood_rotated_dev_lookup_minus_best_single"])
        self.assertIn("by_dir_and_qop_from_train", s1["id_dev_majority_baselines"])
        self.assertIn("per_base_scene_acc_pct", sw["dev_selected_fixed_single_ood_test"])
        self.assertIn("per_base_scene_acc_pct", sw["dev_selected_lookup_2sched_ood_test"])
        u12_ref = {
            "best_single_sched_idx": sw["best_single_sched_idx"],
            "best_lookup_fwd_idx": sw["best_lookup_fwd_idx"],
            "best_lookup_inv_idx": sw["best_lookup_inv_idx"],
        }
        reps["fixed_single"] = train_and_eval_p5(
            arm="fixed_single",
            seed=0,
            steps=4,
            batch_size=8,
            n_train=16,
            n_id_dev=8,
            n_ood_dev_base=4,
            n_id_test=8,
            n_ood_test_base=4,
            d=32,
            heads=4,
            head_dim=8,
            ff=64,
            fixed_sched_idx=int(sw["best_single_sched_idx"]),
            uniform12_ref=u12_ref,
            device_str="cpu",
            cache_dir="",
            workers=1,
        )
        reps["lookup_2sched"] = train_and_eval_p5(
            arm="lookup_2sched",
            seed=0,
            steps=4,
            batch_size=8,
            n_train=16,
            n_id_dev=8,
            n_ood_dev_base=4,
            n_id_test=8,
            n_ood_test_base=4,
            d=32,
            heads=4,
            head_dim=8,
            ff=64,
            lookup_fwd_idx=int(sw["best_lookup_fwd_idx"]),
            lookup_inv_idx=int(sw["best_lookup_inv_idx"]),
            uniform12_ref=u12_ref,
            device_str="cpu",
            cache_dir="",
            workers=1,
        )
        cmp_rep = compare_p5_runs(
            reps["dot_router"],
            [reps["lookup_2sched"], reps["fixed_single"], reps["early_fusion"]],
            rival_names=["lookup_2sched_s0.json", "fixed_single_s0.json", "early_fusion_s0.json"],
            uniform12_rep=reps["dot_uniform12"],
        )
        self.assertIn("verdict", cmp_rep)
        self.assertIn("__dot_self_modal_lookup_ood__", cmp_rep["comparisons"])
        self.assertIn("lookup_2sched_s0.json", cmp_rep["comparisons"])

        # Verify gate rejects missing required baseline AND prevents KEEP_TASK_DEPENDENT if dot passed vs lookup!
        with self.assertRaises(ValueError):
            compare_p5_runs(
                reps["dot_router"],
                [reps["lookup_2sched"], reps["fixed_single"]],
                rival_names=["lookup.json", "fixed.json"],
                uniform12_rep=reps["dot_uniform12"],
            )
        import copy as _copy
        d_hi = _copy.deepcopy(reps["dot_router"])
        l_mid = _copy.deepcopy(reps["lookup_2sched"])
        f_lo = _copy.deepcopy(reps["fixed_single"])
        e_top = _copy.deepcopy(reps["early_fusion"])
        for x in (d_hi, l_mid, f_lo, e_top):
            x["id_test"]["acc_bidir_equal_mean_pct"] = 60.0
            x["learning_curve"] = [{"step": 2, "id_dev_bidir_pct": 60.0}, {"step": 4, "id_dev_bidir_pct": 60.2}]
        # dot=80 beats lookup=70 (+10) and fixed=60 (+20), lookup beats fixed (+10), BUT dot loses to early_fusion=82 -> must be NO_GO, NOT KEEP_TASK_DEPENDENT!
        def _set_ood(rep_d, val):
            rep_d["ood_rotated_test"]["acc_bidir_equal_mean_pct"] = val
            rep_d["ood_rotated_test"]["acc_forward_pct"] = val
            rep_d["ood_rotated_test"]["acc_inverse_pct"] = val
            rep_d["ood_rotated_test"]["per_base_scene_acc_pct"] = [val] * 4
        _set_ood(d_hi, 80.0)
        d_hi["dot_self_modal_lookup_ood_test"] = dict(d_hi["ood_rotated_test"], acc_bidir_equal_mean_pct=70.0, acc_forward_pct=70.0, acc_inverse_pct=70.0, per_base_scene_acc_pct=[70.0] * 4)
        _set_ood(l_mid, 70.0)
        _set_ood(f_lo, 60.0)
        _set_ood(e_top, 82.0)
        res_nogo = compare_p5_runs(
            d_hi, [l_mid, f_lo, e_top], ["l.json", "f.json", "e.json"], uniform12_rep=reps["dot_uniform12"]
        )
        self.assertEqual(res_nogo["verdict"], "NO_GO_CLOSE_P5")

        # Whereas if dot=72 ties lookup=71 (+1 < 5) while lookup=71 beats fixed=60 (+11) -> KEEP_TASK_DEPENDENT!
        _set_ood(d_hi, 72.0)
        _set_ood(l_mid, 71.0)
        res_keep = compare_p5_runs(
            d_hi, [l_mid, f_lo, e_top], ["l.json", "f.json", "e.json"], uniform12_rep=reps["dot_uniform12"]
        )
        self.assertEqual(res_keep["verdict"], "KEEP_TASK_DEPENDENT_SCHEDULE_CLAIM_CLOSE_LEARNED_ROUTER_CLAIM")


def main() -> None:
    parser = argparse.ArgumentParser(description="P5 Tri-Modal Global Workspace Network & Baselines")
    parser.add_argument("--test", action="store_true", help="Run CPU unit tests")
    parser.add_argument("--params", action="store_true", help="Print d=192 parameter table")
    parser.add_argument("--prep-only", action="store_true", help="Pre-generate SHA-verified disk caches on CPU")
    parser.add_argument("--seeds", type=str, default="", help="Comma-separated seeds for --prep-only (e.g. '0,1')")
    parser.add_argument("--cache-dir", type=str, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--train", action="store_true", help="Run P5 training + ID/OOD-Rotated evaluation")
    parser.add_argument(
        "--arm",
        type=str,
        default="dot_router",
        choices=("dot_router", "lookup_2sched", "fixed_single", "dot_uniform12", "early_fusion"),
    )
    parser.add_argument("--fixed-sched-idx", type=int, default=-1, help="Schedule idx 0..11 for fixed_single (-1 = auto from --uniform12-json or 0)")
    parser.add_argument("--lookup-fwd-idx", type=int, default=-1, help="Fwd schedule idx 0..11 for lookup_2sched (-1 = auto from --uniform12-json or 0)")
    parser.add_argument("--lookup-inv-idx", type=int, default=-1, help="Inv schedule idx 0..11 for lookup_2sched (-1 = auto from --uniform12-json or 1)")
    parser.add_argument("--uniform12-json", type=str, default="", help="Path to dot_uniform12 JSON for ID-Dev schedule selection & verification")
    parser.add_argument("--use-canonical-01", action="store_true", help="For lookup_2sched with --uniform12-json: force canonical (0, 1) pair when running the 2nd candidate")
    parser.add_argument("--pick-best-id-dev", nargs=2, default=None, help="Pick whichever of 2 candidate JSONs (e.g. lookup dev-pair vs 0,1) has higher ID-Dev bidirectional accuracy and write to --out")
    parser.add_argument("--min-id-test-pct", type=float, default=20.0, help="Minimum ID-Test bidirectional accuracy (%) before flagging INCONCLUSIVE")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=18000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-train", type=int, default=48000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--ckpt-out", type=str, default="")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--compare", nargs="+", default=None, help="Compare dot_router JSON against rival JSONs")
    args = parser.parse_args()

    if args.pick_best_id_dev:
        p_a, p_b = args.pick_best_id_dev
        with open(p_a, "r", encoding="utf-8") as f:
            ra = json.load(f)
        with open(p_b, "r", encoding="utf-8") as f:
            rb = json.load(f)
        if ra.get("arm") != rb.get("arm") or ra.get("seed") != rb.get("seed") or ra.get("p5_lock_sha256") != rb.get("p5_lock_sha256"):
            raise ValueError("Mismatched arm/seed/lock in --pick-best-id-dev!")
        sa = float(ra["id_dev"]["acc_bidir_equal_mean_pct"])
        sb = float(rb["id_dev"]["acc_bidir_equal_mean_pct"])
        winner_p, winner_r = (p_a, ra) if sa >= sb else (p_b, rb)
        winner_r["selected_from_candidates_by_id_dev"] = {
            os.path.basename(p_a): sa,
            os.path.basename(p_b): sb,
            "winner": os.path.basename(winner_p),
        }
        txt = json.dumps(winner_r, indent=2)
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(txt + "\n")
        print(json.dumps(winner_r["selected_from_candidates_by_id_dev"], indent=2))
        return

    if args.compare:
        with open(args.compare[0], "r", encoding="utf-8") as f:
            dot_rep = json.load(f)
        rivals = []
        raw_paths = list(args.compare[1:])
        bnames = [os.path.basename(p) for p in raw_paths]
        use_rel = len(set(bnames)) < len(bnames)
        rival_names = [os.path.relpath(p) if use_rel else os.path.basename(p) for p in raw_paths]
        for p in raw_paths:
            with open(p, "r", encoding="utf-8") as f:
                rivals.append(json.load(f))
        u12_rep = None
        if args.uniform12_json:
            with open(args.uniform12_json, "r", encoding="utf-8") as f:
                u12_rep = json.load(f)
        print(
            json.dumps(
                compare_p5_runs(
                    dot_rep,
                    rivals,
                    rival_names=rival_names,
                    uniform12_rep=u12_rep,
                    min_id_test_bidir_pct=args.min_id_test_pct,
                ),
                indent=2,
            )
        )
        return

    if args.prep_only:
        s_list = [int(x.strip()) for x in args.seeds.split(",") if x.strip()] if args.seeds else [int(args.seed)]
        infos = []
        for s in s_list:
            _, _, inf = prepare_or_load_p5_caches(
                seed=s, n_train=args.n_train, cache_dir=args.cache_dir, workers=args.workers
            )
            infos.append({"seed": s, **inf})
        print(json.dumps({"prep_results": infos}, indent=2))
        return

    if args.train:
        u12_ref = None
        fx_idx = SCHED_IDX_FWD_DEFAULT if args.fixed_sched_idx < 0 else int(args.fixed_sched_idx)
        lf_idx = SCHED_IDX_FWD_DEFAULT if args.lookup_fwd_idx < 0 else int(args.lookup_fwd_idx)
        li_idx = SCHED_IDX_INV_DEFAULT if args.lookup_inv_idx < 0 else int(args.lookup_inv_idx)

        if args.uniform12_json:
            with open(args.uniform12_json, "r", encoding="utf-8") as f:
                u12 = json.load(f)
            if u12.get("arm") != "dot_uniform12" or int(u12.get("seed", -1)) != int(args.seed):
                raise ValueError(f"--uniform12-json must be a dot_uniform12 report with matching seed={args.seed}!")
            sw = u12["dev_all_12_schedules_sweep"]
            bs = int(sw["best_single_sched_idx"])
            bf = int(sw["best_lookup_fwd_idx"])
            bi = int(sw["best_lookup_inv_idx"])
            u12_ref = {
                "uniform12_json": args.uniform12_json,
                "best_single_sched_idx": bs,
                "best_lookup_fwd_idx": bf,
                "best_lookup_inv_idx": bi,
                "canonical_01_differs_from_best_lookup": bool((bf, bi) != (0, 1)),
            }
            if args.arm == "fixed_single":
                if args.fixed_sched_idx >= 0 and int(args.fixed_sched_idx) != bs:
                    raise ValueError(f"--fixed-sched-idx={args.fixed_sched_idx} conflicts with uniform12 best_single_sched_idx={bs}!")
                fx_idx = bs
            elif args.arm == "lookup_2sched":
                if args.use_canonical_01:
                    lf_idx, li_idx = SCHED_IDX_FWD_DEFAULT, SCHED_IDX_INV_DEFAULT
                else:
                    if args.lookup_fwd_idx < 0:
                        lf_idx = bf
                    if args.lookup_inv_idx < 0:
                        li_idx = bi

        ckpt_p = args.ckpt_out
        if not ckpt_p and args.out:
            stem = args.out[:-5] if args.out.endswith(".json") else args.out
            ckpt_p = stem + ".pt"
        rep = train_and_eval_p5(
            arm=args.arm,
            seed=args.seed,
            steps=args.steps,
            batch_size=args.batch_size,
            n_train=args.n_train,
            lr=args.lr,
            fixed_sched_idx=fx_idx,
            lookup_fwd_idx=lf_idx,
            lookup_inv_idx=li_idx,
            uniform12_ref=u12_ref,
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

    run_both = not (args.test or args.params)
    if args.params or run_both:
        print(json.dumps({"param_counts_d192": print_param_table()}, indent=2))
    if args.test or run_both:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(P5WorkspaceNetCPUTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        if not res.wasSuccessful():
            raise SystemExit(1)


if __name__ == "__main__":
    main()
