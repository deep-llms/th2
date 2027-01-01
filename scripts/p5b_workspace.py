"""P5' (P5-Prime) 3-Call Heterogeneous Simulator with Strict Causal Order Conflict (`scripts/p5b_workspace.py`).

Implements the R55 + Codex R55/03 P5' simulator design on CPU ONLY (`temp/council/R55/decision.md`, `02_gemini.md`, `03_codex.md`):
  1. Strict 3-Call Budget (`1 Geom + 1 Grid + 1 Sym`, each expert called EXACTLY ONCE -> 3! = 6 schedules, readout on `T_out(Workspace)`):
       - Eliminates the 2nd `Sym` call of P5 v1 that allowed `Sym -> Grid -> Geom -> Sym` to satisfy both directions.
       - Among all 3! = 6 permutations of `{Geom, Grid, Sym}`, ZERO single fixed schedule satisfies both directions:
           * Forward requires `Sym -> Geom -> Grid` (1 unique valid permutation out of 6).
           * Inverse requires `Grid -> Geom -> Sym` (1 unique valid permutation out of 6, exact reverse of Forward!).
  2. Codex R55/03 Causal Separation in Forward (`Sym -> Geom -> Grid`, NO `Grid -> Geom -> Grid` back-edge):
       - Forward particle dynamics in `Geom` reflect ONLY off the outer chamber boundary `[-4, 4]^2` and completely ignore
         interior `Grid` baffles (`grid[0]`), so post-step particle trajectories have 0.00% dependency on `Grid`!
       - After `Geom` integrates 2-substep Coulomb motion under `Sym`'s charge-flip + directional impulse intervention,
         `Geom` deposits a smooth isotropic charge-velocity density D_{r,c} onto the 8x8 substrate.
       - `Grid` then runs 6-step NONLINEAR wall-blocked 2D reaction-diffusion (`tanh` + quadratic potential `U` coupling
         across open von-Neumann edges blocked by interior baffles `grid[0]`), integrating the diffused field over target
         sensor zones `(S_a, S_b)` (`grid[2]`) to produce the 12-class answer `{0..11}`. Because the wall-blocked
         reaction-diffusion is nonlinear, `Grid` cannot precompute a linear Green's function before `Geom` deposits D_{r,c}.
  3. Inverse Direction (`Grid -> Geom -> Sym`) & Hidden Direction Token:
       - In Inverse, after 1 natural outer-boundary-only Coulomb step (zero `Sym` intervention, zero interior-wall reflection
         in `Geom`), a unique emitter particle `i* in {0..11}` emits radiation occluded by interior `Grid` baffles `grid[0]`
         and biased by background potential `0.32 * U_{r,c}` onto sensor zones `M_{r,c}` (`grid[3]`, ||M||_2 >= 0.25).
       - `Grid` strips `0.32 * U` and decodes baffle-occluded sensor measurements `M_{r,c}` -> `Geom` identifies the unique
         emitter `i*` (enforced strict L2 margin `min_{j != i*} ||m(j) - m(i*)||_2 >= 0.18`) -> `Sym` evaluates the directed
         relational proposition around `i*` to output the unique answer in `{0..11}`.
       - Hidden direction token: `TOK_TASK_FWD / TOK_TASK_INV` are REMOVED. Both Forward and Inverse use the EXACT SAME
         unified 7-token symbolic grammar `[TOK_START, grp_tok, dir_tok, sens_a_tok, sens_b_tok, qop_tok, TOK_END, 0...]`
         with identical marginal and joint distributions! Direction is unobservable from `Sym` alone or `Geom` alone (exact
         50% Bayes chance) and is determined 100% from `Grid` channel `ch3` (`||M||_2 == 0` -> Forward; `||M||_2 >= 0.25` -> Inverse).
  4. Verified CPU Guarantees (`--test` & `--audit` on 512 Forward + 512 Inverse scenes):
       - 100.0% unique Inverse emitter & unique answer (`min L2 margin >= 0.18`).
       - 0.00% dependency of Forward `Geom` particle positions on interior `Grid` walls (`max ||dp|| == 0.0`), paired with
         strong answer sensitivity when mutating ONLY interior `Grid` walls in Forward.
       - 100.0% exact ground-truth label invariance under synchronized `90 / 180 / 270 deg` OOD rotations (vs >80% label
         change under unsynchronized particle-only `90 deg` rotation).
       - High counterfactual sensitivity when resampling ONLY `Geom`, ONLY `Grid`, or ONLY `Sym` in both directions.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
import json
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple
import unittest

import numpy as np

GRID_SIZE = 8
WORLD_HALF = 4.0
N_PARTICLES = 12
N_GROUPS = 3          # groups 0, 1, 2 (4 particles each)
N_SENSORS = 4         # sensors S1..S4 (1..4 in grid[2])
N_ANS_CLASSES = 12    # balanced 12-way answer space 0..11
SYM_LEN = 16

# 3-call budget: each expert called EXACTLY ONCE -> 3! = 6 schedules
EXP_GEOM = 0
EXP_GRID = 1
EXP_SYM = 2
EXP_NAMES = ("Geom", "Grid", "Sym")
ALL_6_SCHEDULES_3CALL: Tuple[Tuple[int, int, int], ...] = (
    (EXP_SYM, EXP_GEOM, EXP_GRID),  # 0: canonical Forward (Sym -> Geom -> Grid)
    (EXP_GRID, EXP_GEOM, EXP_SYM),  # 1: canonical Inverse (Grid -> Geom -> Sym)
    (EXP_SYM, EXP_GRID, EXP_GEOM),
    (EXP_GEOM, EXP_SYM, EXP_GRID),
    (EXP_GEOM, EXP_GRID, EXP_SYM),
    (EXP_GRID, EXP_SYM, EXP_GEOM),
)

# Cardinal directions (CCW 90-deg steps: 0=East(+x), 1=North(+y), 2=West(-x), 3=South(-y))
DIR_E = 0
DIR_N = 1
DIR_W = 2
DIR_S = 3
DIR_VECTORS: Tuple[Tuple[float, float], ...] = (
    (1.0, 0.0),
    (0.0, 1.0),
    (-1.0, 0.0),
    (0.0, -1.0),
)

# Unified Symbolic Vocabulary (NO TOK_TASK_FWD / TOK_TASK_INV direction flag!)
TOK_PAD = 0
TOK_START = 1          # shared start token for BOTH Forward and Inverse!
TOK_GRP_BASE = 3       # 3, 4, 5 -> groups A, B, C
TOK_DIR_BASE = 6       # 6, 7, 8, 9 -> E, N, W, S (rotates synchronously under 90/180/270 deg)
TOK_SENS_BASE = 10     # 10, 11, 12, 13 -> S1, S2, S3, S4
TOK_QOP_BASE = 14      # 14, 15, 16 -> query ops 0, 1, 2
TOK_END = 18

# Quantization thresholds for Forward nonlinear diffused sensor readouts
_FWD_RA_THRESH = (-0.55, 0.0, 0.55)
_FWD_RB_THRESH = (-0.36, 0.36)
_FWD_DIFF_THRESH = (-0.95, -0.42, 0.0, 0.42, 0.95)
_FWD_SUM_THRESH = (-0.48, 0.48)
_FWD_E_MED = 1.65
_FWD_E_QUART = (1.15, 1.65, 2.25)


@dataclass
class P5PrimeScene:
    task_dir: int               # ground-truth latent direction (0 = Fwd Sym->Geom->Grid, 1 = Inv Grid->Geom->Sym; HIDDEN from sym_tokens!)
    pos: np.ndarray             # (12, 2) float64 in (-3.85, 3.85)^2
    vel: np.ndarray             # (12, 2) float64
    charge: np.ndarray          # (12,) int64 in {-1, +1}
    group: np.ndarray           # (12,) int64 in {0, 1, 2}
    grid: np.ndarray            # (4, 8, 8) float64: [0]=interior baffles, [1]=potential U, [2]=sensor_id 0..4, [3]=flux M (0 in Fwd, >0 in Inv)
    sym_tokens: np.ndarray      # (16,) int64 unified format with ZERO direction flag token
    cell_centers: np.ndarray    # (8, 8, 2) float64 shared world coordinate grid
    sensor_anchors: np.ndarray  # (4, 2) float64 centroids of S1..S4 in shared world frame
    frame_axes: np.ndarray      # (2, 2) float64 orthonormal world basis [e_x, e_y]
    answer: int                 # ground-truth label in {0..11}
    true_emitter: int = -1      # for task_dir == 1: unique emitter index in {0..11}


def build_base_cell_centers() -> np.ndarray:
    centers = np.zeros((GRID_SIZE, GRID_SIZE, 2), dtype=np.float64)
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            centers[r, c, 0] = -3.5 + float(c)
            centers[r, c, 1] = -3.5 + float(r)
    return centers


_BASE_CELL_CENTERS = build_base_cell_centers()


def coord_to_cell(x: float, y: float) -> Tuple[int, int]:
    c = int(np.clip(math.floor(x + WORLD_HALF), 0, GRID_SIZE - 1))
    r = int(np.clip(math.floor(y + WORLD_HALF), 0, GRID_SIZE - 1))
    return r, c


def compute_sensor_anchors(grid_sensor_ch: np.ndarray, cell_centers: np.ndarray) -> np.ndarray:
    anchors = np.zeros((N_SENSORS, 2), dtype=np.float64)
    for s_idx in range(1, N_SENSORS + 1):
        mask = grid_sensor_ch == float(s_idx)
        if np.any(mask):
            anchors[s_idx - 1] = cell_centers[mask].mean(axis=0)
    return anchors


def _nudge_off_grid_lines(arr: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    out = arr.copy()
    frac = out - np.round(out)
    near = np.abs(frac) < eps
    out[near] += np.where(frac[near] >= 0.0, eps, -eps)
    return np.clip(out, -WORLD_HALF + 0.10, WORLD_HALF - 0.10)


# -----------------------------------------------------------------------------
# 1. Outer-Boundary-Only Particle Dynamics (Codex R55/03: Zero Interior Wall Dependency!)
# -----------------------------------------------------------------------------

def step_particles_outer_box_only(
    pos: np.ndarray,
    vel: np.ndarray,
    charge: np.ndarray,
    ext_impulse_vec: Tuple[float, float] = (0.0, 0.0),
    n_substeps: int = 2,
    dt: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray]:
    """Advance 12 charged particles with softened pairwise Coulomb interaction and elastic reflection
    ONLY at the outer square boundary `[-3.95, +3.95]^2` (completely independent of interior `Grid` walls!).
    100% equivariant under 90/180/270-degree rotations of (pos, vel, ext_impulse_vec)."""
    p = pos.astype(np.float64, copy=True)
    v = vel.astype(np.float64, copy=True)
    q = charge.astype(np.float64, copy=False)

    pos_mask = (q > 0.0)[:, None]
    v = v + pos_mask * np.array(ext_impulse_vec, dtype=np.float64)[None, :]
    box_lim = WORLD_HALF - 0.05  # 3.95

    for _ in range(n_substeps):
        diff = p[:, None, :] - p[None, :, :]
        dist2 = np.sum(diff * diff, axis=-1) + 0.64
        inv_r3 = dist2 ** (-1.5)
        np.fill_diagonal(inv_r3, 0.0)
        qq = q[:, None] * q[None, :]
        force = 0.38 * np.sum((qq * inv_r3)[:, :, None] * diff, axis=1)
        v = np.clip(v + dt * force, -2.4, 2.4)

        x1 = p[:, 0] + dt * v[:, 0]
        y1 = p[:, 1] + dt * v[:, 1]

        hit_x = np.abs(x1) >= box_lim
        hit_y = np.abs(y1) >= box_lim
        x1 = np.where(hit_x, np.clip(x1, -box_lim + 0.01, box_lim - 0.01), x1)
        y1 = np.where(hit_y, np.clip(y1, -box_lim + 0.01, box_lim - 0.01), y1)
        v[:, 0] = np.where(hit_x, -v[:, 0], v[:, 0])
        v[:, 1] = np.where(hit_y, -v[:, 1], v[:, 1])
        p[:, 0], p[:, 1] = x1, y1

    return p, v


# -----------------------------------------------------------------------------
# 2. Forward Charge Deposition (`Geom -> Grid`) & Nonlinear Wall-Blocked 2D Diffusion (`Grid`)
# -----------------------------------------------------------------------------

def deposit_charge_cloud_to_grid(
    post_pos: np.ndarray,
    post_vel: np.ndarray,
    eff_charge: np.ndarray,
    cell_centers: np.ndarray,
    sigma: float = 1.05,
) -> np.ndarray:
    """Smooth isotropic SE(2)/C4-equivariant charge-speed deposition from `12` particles onto `8x8` grid cells."""
    speed = np.sqrt(np.sum(post_vel * post_vel, axis=-1))  # (12,) rotation-invariant!
    weights = 1.55 * eff_charge.astype(np.float64) * (1.0 + 0.28 * speed)  # (12,)
    # cell_centers: (8, 8, 2), post_pos: (12, 2) -> diff: (8, 8, 12, 2)
    diff = cell_centers[:, :, None, :] - post_pos[None, None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)  # (8, 8, 12)
    kern = np.exp(-dist2 / (2.0 * sigma * sigma))
    return np.sum(kern * weights[None, None, :], axis=-1)  # (8, 8)


def diffuse_nonlinear_through_walls(
    deposited: np.ndarray,
    walls: np.ndarray,
    potential: np.ndarray,
    n_steps: int = 6,
) -> np.ndarray:
    """6-step nonlinear 2D reaction-diffusion blocked by interior `walls` (`grid[0]`) and coupled to `potential` (`grid[1]`).
    Every 4-neighbor stencil is symmetric across {up, down, left, right}, preserving exact C4 rotational equivariance
    while making the mapping D -> Phi^(6) genuinely nonlinear (no linear Green's function shortcut!)."""
    open_mask = (walls < 0.5).astype(np.float64)
    phi = deposited * open_mask

    for _ in range(n_steps):
        lap = np.zeros_like(phi)
        # Vertical open edges (r <-> r+1)
        open_v = open_mask[:-1, :] * open_mask[1:, :]
        dv = (phi[1:, :] - phi[:-1, :]) * open_v
        lap[:-1, :] += dv
        lap[1:, :] -= dv

        # Horizontal open edges (c <-> c+1)
        open_h = open_mask[:, :-1] * open_mask[:, 1:]
        dh = (phi[:, 1:] - phi[:, :-1]) * open_h
        lap[:, :-1] += dh
        lap[:, 1:] -= dh

        phi = open_mask * np.tanh(0.92 * phi + 0.23 * lap + 0.30 * potential * (phi * phi))

    return phi


def _bin_with_margin(val: float, thresholds: Sequence[float]) -> Tuple[int, float]:
    b = 0
    min_dist = 1e9
    for th in thresholds:
        d = abs(val - th)
        if d < min_dist:
            min_dist = d
        if val >= th:
            b += 1
    return b, min_dist


def _compute_forward_answer_and_margin(
    pos: np.ndarray,
    vel: np.ndarray,
    charge: np.ndarray,
    group: np.ndarray,
    grid: np.ndarray,
    sym_tokens: np.ndarray,
    cell_centers: Optional[np.ndarray] = None,
) -> Tuple[int, float, np.ndarray]:
    if cell_centers is None:
        cell_centers = _BASE_CELL_CENTERS

    g_flip = int(sym_tokens[1]) - TOK_GRP_BASE
    dir_id = int(sym_tokens[2]) - TOK_DIR_BASE
    sens_a = int(sym_tokens[3]) - TOK_SENS_BASE + 1
    sens_b = int(sym_tokens[4]) - TOK_SENS_BASE + 1
    qop = int(sym_tokens[5]) - TOK_QOP_BASE

    # Step 1 (Sym -> Geom): charge-flip + directional impulse, outer-boundary-only particle motion!
    q_mod = charge.copy()
    q_mod[group == g_flip] *= -1
    ux, uy = DIR_VECTORS[dir_id]
    p_fin, v_fin = step_particles_outer_box_only(
        pos, vel, q_mod, ext_impulse_vec=(0.95 * ux, 0.95 * uy), n_substeps=2, dt=0.45
    )

    # Step 2 (Geom -> Grid): deposit charge cloud onto 8x8 cells
    dep = deposit_charge_cloud_to_grid(p_fin, v_fin, q_mod, cell_centers)

    # Step 3 (Grid -> T_out): 6-step nonlinear wall-blocked reaction-diffusion + target sensor integration
    phi = diffuse_nonlinear_through_walls(dep, grid[0], grid[1], n_steps=6)
    pot = grid[1]
    sens = grid[2]
    w_pot = 1.40 + 0.45 * pot

    mask_a = sens == float(sens_a)
    mask_b = sens == float(sens_b)
    r_a = float(np.sum(w_pot[mask_a] * phi[mask_a]))
    r_b = float(np.sum(w_pot[mask_b] * phi[mask_b]))
    e_ab = float(np.sum(np.abs(phi[mask_a | mask_b])))

    if qop == 0:
        b_a, m1 = _bin_with_margin(r_a, _FWD_RA_THRESH)     # 0..3
        b_b, m2 = _bin_with_margin(r_b, _FWD_RB_THRESH)     # 0..2
        ans = (3 * b_a + b_b) % N_ANS_CLASSES
        margin = min(m1, m2)
    elif qop == 1:
        b_d, m1 = _bin_with_margin(r_a - r_b, _FWD_DIFF_THRESH)  # 0..5
        b_e, m2 = _bin_with_margin(e_ab, (_FWD_E_MED,))          # 0..1
        ans = (2 * b_d + b_e) % N_ANS_CLASSES
        margin = min(m1, m2)
    else:
        b_s, m1 = _bin_with_margin(r_a + r_b, _FWD_SUM_THRESH)   # 0..2
        b_q, m2 = _bin_with_margin(e_ab, _FWD_E_QUART)           # 0..3
        ans = (4 * b_s + b_q) % N_ANS_CLASSES
        margin = min(m1, m2)

    return int(ans), float(margin), p_fin


# -----------------------------------------------------------------------------
# 3. Inverse Baffle-Occluded Radiation (`Grid -> Geom -> Sym`) & Unified Blind Solver
# -----------------------------------------------------------------------------

_RAY_ALPHAS_9 = np.arange(1, 10, dtype=np.float64) / 10.0


def _popcount_u64(arr: np.ndarray) -> np.ndarray:
    x = arr.astype(np.uint64, copy=True)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)


def synthesize_all_emitter_sensor_values(
    post_pos: np.ndarray,
    charge: np.ndarray,
    grid_base: np.ndarray,
    cell_centers: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized bit-exact computation of sensor readings `(12, K_sens)` for ALL 12 candidate emitters at once
    using a 64-bit cell bitmask for exact distinct-wall-cell counting along the 9 symmetric ray midpoints."""
    walls = grid_base[0]
    pot = grid_base[1]
    sens = grid_base[2]
    sens_rc = np.argwhere(sens > 0.5)  # (K_sens, 2)
    rs, cs = sens_rc[:, 0], sens_rc[:, 1]
    dst_xy = cell_centers[rs, cs]  # (K_sens, 2)

    # Ray midpoints: (12, K_sens, 9, 2)
    a = _RAY_ALPHAS_9[None, None, :, None]
    pts = (1.0 - a) * post_pos[:, None, None, :] + a * dst_xy[None, :, None, :]
    c_idx = np.clip(np.floor(pts[..., 0] + WORLD_HALF).astype(np.int64), 0, GRID_SIZE - 1)
    r_idx = np.clip(np.floor(pts[..., 1] + WORLD_HALF).astype(np.int64), 0, GRID_SIZE - 1)

    is_wall = walls[r_idx, c_idx] > 0.5
    lin_id = (r_idx * GRID_SIZE + c_idx).astype(np.uint64)
    bits = np.where(is_wall, np.uint64(1) << lin_id, np.uint64(0))
    mask_or = np.bitwise_or.reduce(bits, axis=-1)  # (12, K_sens)
    n_hits = _popcount_u64(mask_or)
    occ = 0.40 ** n_hits  # (12, K_sens)

    diff_sd = post_pos[:, None, :] - dst_xy[None, :, :]  # (12, K_sens, 2)
    d2 = np.sum(diff_sd * diff_sd, axis=-1)
    q_col = charge.astype(np.float64)[:, None]
    pot_row = (0.32 * pot[rs, cs])[None, :]
    vals = q_col * occ / (d2 + 1.0) + pot_row  # (12, K_sens)
    return sens_rc, vals


def synthesize_emitter_sensor_map(
    post_pos: np.ndarray,
    charge: np.ndarray,
    emitter_idx: int,
    grid_base: np.ndarray,
    cell_centers: np.ndarray,
) -> np.ndarray:
    m_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float64)
    sens_rc, vals = synthesize_all_emitter_sensor_values(post_pos, charge, grid_base, cell_centers)
    m_map[sens_rc[:, 0], sens_rc[:, 1]] = vals[emitter_idx]
    return m_map


def _compute_inverse_answer_and_margins(
    pos: np.ndarray,
    vel: np.ndarray,
    charge: np.ndarray,
    group: np.ndarray,
    grid: np.ndarray,
    sym_tokens: np.ndarray,
    cell_centers: Optional[np.ndarray] = None,
) -> Tuple[int, int, float, float]:
    """Exact Inverse solver (`Grid -> Geom -> Sym`) using unified `sym_tokens` (no direction token!):
      `sym_tokens = [TOK_START, grp_tok, dir_tok, sens_a_tok, sens_b_tok, qop_tok, TOK_END, 0...]`
      Returns `(answer in 0..11, best_emitter_idx, emitter_l2_margin, discretization_margin)`."""
    if cell_centers is None:
        cell_centers = _BASE_CELL_CENTERS

    targ_grp = int(sym_tokens[1]) - TOK_GRP_BASE
    dir_id = int(sym_tokens[2]) - TOK_DIR_BASE
    sens_a = int(sym_tokens[3]) - TOK_SENS_BASE + 1
    sens_b = int(sym_tokens[4]) - TOK_SENS_BASE + 1
    qop = int(sym_tokens[5]) - TOK_QOP_BASE

    # Natural 1-step outer-box-only Coulomb motion (zero Sym intervention, zero interior-wall reflection!)
    post_pos, _ = step_particles_outer_box_only(
        pos, vel, charge, ext_impulse_vec=(0.0, 0.0), n_substeps=1, dt=0.42
    )
    m_obs = grid[3]
    sens_rc, cand_vals = synthesize_all_emitter_sensor_values(post_pos, charge, grid, cell_centers)
    obs_vals = m_obs[sens_rc[:, 0], sens_rc[:, 1]][None, :]
    dists = np.sqrt(np.sum((cand_vals - obs_vals) ** 2, axis=-1))

    order = np.argsort(dists)
    best_i = int(order[0])
    emitter_margin_l2 = float(dists[order[1]] - dists[order[0]])

    # Relational proposition in Sym around `best_i`
    ux, uy = DIR_VECTORS[dir_id]
    p_star = post_pos[best_i]
    g_star = int(group[best_i])

    n_dir = 0
    best_neighbor = -1
    best_neighbor_d2 = 1e18
    min_proj_gap = 1e9
    for j in range(N_PARTICLES):
        if j == best_i:
            continue
        dx = float(post_pos[j, 0] - p_star[0])
        dy = float(post_pos[j, 1] - p_star[1])
        proj = dx * ux + dy * uy
        min_proj_gap = min(min_proj_gap, abs(proj - 0.05))
        if int(group[j]) == targ_grp and proj > 0.05:
            n_dir += 1
        if proj > 0.05:
            d2 = dx * dx + dy * dy
            if d2 < best_neighbor_d2:
                best_neighbor_d2 = d2
                best_neighbor = j

    stripped = np.abs(m_obs - 0.32 * grid[1])
    flux_a = float(np.sum(stripped[grid[2] == float(sens_a)]))
    flux_b = float(np.sum(stripped[grid[2] == float(sens_b)]))
    flux_diff_gap = abs(flux_a - flux_b)
    flux_cmp_bit = 1 if flux_a >= flux_b else 0

    if qop == 0:
        ans = (4 * g_star + 2 * min(n_dir, 1) + flux_cmp_bit) % N_ANS_CLASSES
        disc_margin = min(min_proj_gap, flux_diff_gap)
    elif qop == 1:
        nb_g = int(group[best_neighbor]) if best_neighbor >= 0 else 3  # 0..3
        ans = (3 * nb_g + min(n_dir, 2)) % N_ANS_CLASSES
        disc_margin = min_proj_gap
    else:
        ans = (4 * ((g_star + targ_grp) % 3) + 2 * min(n_dir, 1) + flux_cmp_bit) % N_ANS_CLASSES
        disc_margin = min(min_proj_gap, flux_diff_gap)

    return int(ans), best_i, emitter_margin_l2, float(disc_margin)


def infer_direction_from_observables(grid: np.ndarray) -> int:
    """Infer task direction strictly from observable `grid[3]` sensor reading channel M_{r,c} (no Sym flag!)."""
    m_norm = float(np.linalg.norm(grid[3]))
    return 1 if m_norm > 1e-6 else 0


def solve_blind_from_observables(
    pos: np.ndarray,
    vel: np.ndarray,
    charge: np.ndarray,
    group: np.ndarray,
    grid: np.ndarray,
    sym_tokens: np.ndarray,
    cell_centers: Optional[np.ndarray] = None,
) -> Tuple[int, int, int, float]:
    """Solve any P5' scene strictly from observable `(pos, vel, charge, group, grid, sym_tokens)` WITHOUT seeing `task_dir`!
    Returns `(inferred_dir, answer, inferred_emitter, margin)`."""
    assert int(sym_tokens[0]) == TOK_START, "P5' forbids direction flags in sym_tokens[0]!"
    inf_dir = infer_direction_from_observables(grid)
    if inf_dir == 0:
        ans, marg, _ = _compute_forward_answer_and_margin(
            pos, vel, charge, group, grid, sym_tokens, cell_centers=cell_centers
        )
        return 0, ans, -1, marg
    ans, em_i, em_marg, _ = _compute_inverse_answer_and_margins(
        pos, vel, charge, group, grid, sym_tokens, cell_centers=cell_centers
    )
    return 1, ans, em_i, em_marg


# -----------------------------------------------------------------------------
# 4. Synchronized 90/180/270-Degree OOD Rotation
# -----------------------------------------------------------------------------

def rotate_vec2_ccw90(xy: np.ndarray, k_quarters: int) -> np.ndarray:
    k = int(k_quarters) % 4
    if k == 0:
        return xy.copy()
    x, y = xy[..., 0], xy[..., 1]
    if k == 1:
        return np.stack([-y, x], axis=-1)
    if k == 2:
        return np.stack([-x, -y], axis=-1)
    return np.stack([y, -x], axis=-1)


def rotate_grid_ccw90(grid: np.ndarray, k_quarters: int) -> np.ndarray:
    k = int(k_quarters) % 4
    cur = grid.copy()
    for _ in range(k):
        cur = np.flip(np.swapaxes(cur, -2, -1), axis=-1)
    return np.ascontiguousarray(cur)


def rotate_sym_tokens_ccw90(sym_tokens: np.ndarray, k_quarters: int) -> np.ndarray:
    k = int(k_quarters) % 4
    out = sym_tokens.copy()
    is_dir = (out >= TOK_DIR_BASE) & (out < TOK_DIR_BASE + 4)
    out[is_dir] = TOK_DIR_BASE + ((out[is_dir] - TOK_DIR_BASE + k) % 4)
    return out


def rotate_scene_synchronized(scene: P5PrimeScene, k_quarters: int) -> P5PrimeScene:
    pos_r = rotate_vec2_ccw90(scene.pos, k_quarters)
    vel_r = rotate_vec2_ccw90(scene.vel, k_quarters)
    grid_r = rotate_grid_ccw90(scene.grid, k_quarters)
    sym_r = rotate_sym_tokens_ccw90(scene.sym_tokens, k_quarters)

    centers_r = _BASE_CELL_CENTERS.copy()
    anchors_r = compute_sensor_anchors(grid_r[2], centers_r)
    axes_r = rotate_vec2_ccw90(scene.frame_axes, k_quarters)

    inf_dir, ans_r, em_r, _ = solve_blind_from_observables(
        pos_r, vel_r, scene.charge, scene.group, grid_r, sym_r, cell_centers=centers_r
    )
    assert inf_dir == scene.task_dir

    return P5PrimeScene(
        task_dir=scene.task_dir,
        pos=pos_r,
        vel=vel_r,
        charge=scene.charge.copy(),
        group=scene.group.copy(),
        grid=grid_r,
        sym_tokens=sym_r,
        cell_centers=centers_r,
        sensor_anchors=anchors_r,
        frame_axes=axes_r,
        answer=ans_r,
        true_emitter=em_r,
    )


# -----------------------------------------------------------------------------
# 5. Scene Generator (0-Deg Horizontal Tunnel Layout Ready for 90/180/270 OOD Test)
# -----------------------------------------------------------------------------

def sample_p5b_grid_layout(rng: np.random.Generator, horizontal_0deg: bool = True) -> np.ndarray:
    """Sample 8x8 Grid with 4 disjoint 2x2 sensor zones S1..S4, 8..12 interior diffusion/optical baffles, and potential U."""
    grid = np.zeros((4, GRID_SIZE, GRID_SIZE), dtype=np.float64)

    if horizontal_0deg:
        r_s1, c_s1 = int(rng.integers(0, 3)), int(rng.integers(0, 2))
        r_s2, c_s2 = int(rng.integers(4, 7)), int(rng.integers(0, 2))
        r_s3, c_s3 = int(rng.integers(0, 3)), int(rng.integers(5, 7))
        r_s4, c_s4 = int(rng.integers(4, 7)), int(rng.integers(5, 7))
        coords = ((r_s1, c_s1), (r_s2, c_s2), (r_s3, c_s3), (r_s4, c_s4))
        for s_id, (sr, sc) in enumerate(coords, start=1):
            grid[2, sr : sr + 2, sc : sc + 2] = float(s_id)
    else:
        quad_origins = ((0, 0), (0, 4), (4, 0), (4, 4))
        s_perm = rng.permutation(4).tolist()
        for q_idx, (qr, qc) in enumerate(quad_origins):
            dr, dc = int(rng.integers(0, 3)), int(rng.integers(0, 3))
            grid[2, qr + dr : qr + dr + 2, qc + dc : qc + dc + 2] = float(s_perm[q_idx] + 1)

    # Interior baffle candidates (non-sensor cells in 1..6 x 1..6, strongly shaping 2D diffusion & ray occlusion!)
    free_cells = [(r, c) for r in range(1, GRID_SIZE - 1) for c in range(1, GRID_SIZE - 1) if grid[2, r, c] == 0.0]
    n_walls = int(rng.integers(8, 13))
    picks = rng.choice(len(free_cells), size=min(n_walls, len(free_cells)), replace=False)
    for idx in picks:
        wr, wc = free_cells[int(idx)]
        grid[0, wr, wc] = 1.0

    grid[1] = rng.choice([-1.0, 0.0, 1.0], size=(GRID_SIZE, GRID_SIZE), p=[0.32, 0.36, 0.32])
    grid[1][grid[0] > 0.5] = 0.0
    return grid


def sample_p5b_particles(rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample 12 particles in (-3.65, 3.65)^2 completely independent of `grid[0]` walls!"""
    pos = np.zeros((N_PARTICLES, 2), dtype=np.float64)
    placed = 0
    attempts = 0
    while placed < N_PARTICLES and attempts < 2000:
        attempts += 1
        cand = _nudge_off_grid_lines(rng.uniform(-3.65, 3.65, size=(2,)))
        if placed > 0:
            d2 = np.sum((pos[:placed] - cand[None, :]) ** 2, axis=-1)
            if float(np.min(d2)) < 0.42:
                continue
        pos[placed] = cand
        placed += 1

    vel = rng.uniform(-1.35, 1.35, size=(N_PARTICLES, 2))
    charge = np.array([1] * 6 + [-1] * 6, dtype=np.int64)
    rng.shuffle(charge)
    group = np.array([0] * 4 + [1] * 4 + [2] * 4, dtype=np.int64)
    rng.shuffle(group)
    return pos, vel, charge, group


def sample_unified_sym_tokens(rng: np.random.Generator) -> np.ndarray:
    """Sample unified 7-token symbolic query with IDENTICAL distribution in Forward and Inverse (zero direction leak!)."""
    sym = np.zeros(SYM_LEN, dtype=np.int64)
    grp_id = int(rng.integers(0, N_GROUPS))
    dir_id = int(rng.integers(0, 4))
    s_pair = rng.choice(N_SENSORS, size=2, replace=False)
    qop = int(rng.integers(0, 3))

    sym[0] = TOK_START
    sym[1] = TOK_GRP_BASE + grp_id
    sym[2] = TOK_DIR_BASE + dir_id
    sym[3] = TOK_SENS_BASE + int(s_pair[0])
    sym[4] = TOK_SENS_BASE + int(s_pair[1])
    sym[5] = TOK_QOP_BASE + qop
    sym[6] = TOK_END
    return sym


def generate_p5b_scene(
    task_dir: int,
    rng: np.random.Generator,
    horizontal_0deg: bool = True,
    min_inv_l2_margin: float = 0.18,
    min_disc_margin: float = 1e-3,
) -> P5PrimeScene:
    """Generate one verified P5' scene (`task_dir in {0, 1}`) enforcing uniqueness & numerical bin safety margins."""
    for _ in range(256):
        grid = sample_p5b_grid_layout(rng, horizontal_0deg=horizontal_0deg)
        pos, vel, charge, group = sample_p5b_particles(rng)
        sym = sample_unified_sym_tokens(rng)
        centers = _BASE_CELL_CENTERS.copy()
        anchors = compute_sensor_anchors(grid[2], centers)
        axes = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)

        if task_dir == 0:
            # grid[3] stays exact 0.0 in Forward
            ans, fwd_marg, _ = _compute_forward_answer_and_margin(pos, vel, charge, group, grid, sym, centers)
            if fwd_marg >= min_disc_margin:
                return P5PrimeScene(0, pos, vel, charge, group, grid, sym, centers, anchors, axes, ans, -1)
        else:
            i_star = int(rng.integers(0, N_PARTICLES))
            post_pos, _ = step_particles_outer_box_only(
                pos, vel, charge, ext_impulse_vec=(0.0, 0.0), n_substeps=1, dt=0.42
            )
            grid[3] = synthesize_emitter_sensor_map(post_pos, charge, i_star, grid, centers)
            m_norm = float(np.linalg.norm(grid[3]))
            ans, inf_i, em_marg, disc_marg = _compute_inverse_answer_and_margins(
                pos, vel, charge, group, grid, sym, centers
            )
            if m_norm >= 0.25 and inf_i == i_star and em_marg >= min_inv_l2_margin and disc_marg >= min_disc_margin:
                return P5PrimeScene(1, pos, vel, charge, group, grid, sym, centers, anchors, axes, ans, i_star)

    raise RuntimeError(f"Failed to sample valid P5' scene for task_dir={task_dir}!")


# -----------------------------------------------------------------------------
# 6. Pre-GPU CPU Audit of P5' (3-Call Conflict, Outer-Box-Only Fwd Geom, Hidden Dir, Rotations)
# -----------------------------------------------------------------------------

def _schedule_satisfies_chain(sched: Sequence[int], required_chain: Sequence[int]) -> bool:
    pos_of = {exp_id: idx for idx, exp_id in enumerate(sched)}
    return all(pos_of[required_chain[k]] < pos_of[required_chain[k + 1]] for k in range(len(required_chain) - 1))


def run_p5b_simulator_audit(n_per_direction: int = 512, seed: int = 20270105) -> Dict:
    t0 = time.time()
    rng = np.random.default_rng(seed)

    fwd_scenes = [generate_p5b_scene(0, rng, horizontal_0deg=True) for _ in range(n_per_direction)]
    inv_scenes = [generate_p5b_scene(1, rng, horizontal_0deg=True) for _ in range(n_per_direction)]

    # 1. Verify 3-call schedule conflict: ZERO single 3-call schedule satisfies both Sym->Geom->Grid and Grid->Geom->Sym!
    fwd_chain = (EXP_SYM, EXP_GEOM, EXP_GRID)
    inv_chain = (EXP_GRID, EXP_GEOM, EXP_SYM)
    sched_audit = []
    n_both_valid = 0
    for idx, s in enumerate(ALL_6_SCHEDULES_3CALL):
        ok_f = _schedule_satisfies_chain(s, fwd_chain)
        ok_i = _schedule_satisfies_chain(s, inv_chain)
        if ok_f and ok_i:
            n_both_valid += 1
        sched_audit.append(
            {
                "sched_idx": idx,
                "schedule": [EXP_NAMES[e] for e in s],
                "satisfies_fwd_Sym_Geom_Grid": ok_f,
                "satisfies_inv_Grid_Geom_Sym": ok_i,
            }
        )

    # 2. Hidden direction flag audit: check exact Bayes error of predicting `task_dir` from `sym_tokens` alone!
    sym_counts: Dict[Tuple[int, ...], List[int]] = {}
    for sc in fwd_scenes:
        k = tuple(int(x) for x in sc.sym_tokens.tolist())
        sym_counts.setdefault(k, [0, 0])[0] += 1
    for sc in inv_scenes:
        k = tuple(int(x) for x in sc.sym_tokens.tolist())
        sym_counts.setdefault(k, [0, 0])[1] += 1
    # Check marginal single-token TV distance between Fwd and Inv across positions 0..6
    max_single_pos_tv = 0.0
    for p_idx in range(7):
        h_f = np.bincount([int(sc.sym_tokens[p_idx]) for sc in fwd_scenes], minlength=24) / float(n_per_direction)
        h_i = np.bincount([int(sc.sym_tokens[p_idx]) for sc in inv_scenes], minlength=24) / float(n_per_direction)
        tv = 0.5 * float(np.sum(np.abs(h_f - h_i)))
        max_single_pos_tv = max(max_single_pos_tv, tv)

    # Check blind observable solver recovers 100% of directions, emitters, and answers
    blind_dir_exact = 0
    inv_unique_ok = 0
    inv_margins = []
    for sc in fwd_scenes:
        d_hat, a_hat, _, _ = solve_blind_from_observables(sc.pos, sc.vel, sc.charge, sc.group, sc.grid, sc.sym_tokens)
        if d_hat == 0 and a_hat == sc.answer:
            blind_dir_exact += 1
    for sc in inv_scenes:
        d_hat, a_hat, em_hat, em_m = solve_blind_from_observables(
            sc.pos, sc.vel, sc.charge, sc.group, sc.grid, sc.sym_tokens
        )
        inv_margins.append(em_m)
        if d_hat == 1 and a_hat == sc.answer:
            blind_dir_exact += 1
        if em_hat == sc.true_emitter and em_m >= 0.18:
            inv_unique_ok += 1

    # 3. Codex R55/03 audit on Forward: mutating ONLY interior walls `grid[0]` produces 0.0000 change in Geom particles,
    # YET changes the diffused Grid readout answer! Also test nonlinear vs linear superposition gap on Grid diffusion!
    max_fwd_particle_shift_on_wall_change = 0.0
    fwd_wall_only_1draw_flip = 0
    fwd_wall_only_8draw_flip = 0
    nonlinear_superposition_rel_err = []

    for sc in fwd_scenes:
        _, _, p_base = _compute_forward_answer_and_margin(
            sc.pos, sc.vel, sc.charge, sc.group, sc.grid, sc.sym_tokens
        )
        # Nonlinearity check: diffuse(D1 + D2) vs diffuse(D1) + diffuse(D2)
        dep_full = deposit_charge_cloud_to_grid(p_base, sc.vel, sc.charge, sc.cell_centers)
        dep_half1 = deposit_charge_cloud_to_grid(p_base[:6], sc.vel[:6], sc.charge[:6], sc.cell_centers)
        dep_half2 = deposit_charge_cloud_to_grid(p_base[6:], sc.vel[6:], sc.charge[6:], sc.cell_centers)
        phi_full = diffuse_nonlinear_through_walls(dep_full, sc.grid[0], sc.grid[1], n_steps=6)
        phi_sum = (
            diffuse_nonlinear_through_walls(dep_half1, sc.grid[0], sc.grid[1], n_steps=6)
            + diffuse_nonlinear_through_walls(dep_half2, sc.grid[0], sc.grid[1], n_steps=6)
        )
        rel_nl = float(np.linalg.norm(phi_full - phi_sum) / (np.linalg.norm(phi_full) + 1e-9))
        nonlinear_superposition_rel_err.append(rel_nl)

        flipped_8 = False
        for d_idx in range(8):
            g_alt = sc.grid.copy()
            # Keep sensors grid[2] and potential grid[1] on sensors, ONLY resample interior baffle walls grid[0]!
            g_alt[0] = 0.0
            free_c = [(r, c) for r in range(1, GRID_SIZE - 1) for c in range(1, GRID_SIZE - 1) if g_alt[2, r, c] == 0.0]
            picks = rng.choice(len(free_c), size=min(10, len(free_c)), replace=False)
            for idx_p in picks:
                wr, wc = free_c[int(idx_p)]
                g_alt[0, wr, wc] = 1.0
            ans_alt, _, p_alt = _compute_forward_answer_and_margin(
                sc.pos, sc.vel, sc.charge, sc.group, g_alt, sc.sym_tokens
            )
            p_shift = float(np.max(np.abs(p_alt - p_base)))
            if p_shift > max_fwd_particle_shift_on_wall_change:
                max_fwd_particle_shift_on_wall_change = p_shift
            if ans_alt != sc.answer:
                flipped_8 = True
                if d_idx == 0:
                    fwd_wall_only_1draw_flip += 1
        if flipped_8:
            fwd_wall_only_8draw_flip += 1

    # 4. Synchronized 90/180/270 rotation invariance vs unsynchronized particle-only 90-deg rotation,
    #    plus 1-draw / 8-draw counterfactual sensitivity for ONLY Geom, ONLY Grid, ONLY Sym in both directions!
    def _audit_dir(scenes: Sequence[P5PrimeScene], t_dir: int) -> Dict:
        rot_exact = {90: 0, 180: 0, 270: 0}
        unsync_changed = 0
        cf_1 = {"Geom": 0, "Grid": 0, "Sym": 0}
        cf_8 = {"Geom": 0, "Grid": 0, "Sym": 0}
        hist = np.zeros(N_ANS_CLASSES, dtype=np.int64)

        for sc in scenes:
            hist[sc.answer] += 1
            for k_q, deg in ((1, 90), (2, 180), (3, 270)):
                sc_r = rotate_scene_synchronized(sc, k_q)
                if sc_r.answer == sc.answer:
                    rot_exact[deg] += 1

            # Unsynchronized particle-only 90-deg rotation on fixed grid & fixed sym
            p_u = rotate_vec2_ccw90(sc.pos, 1)
            v_u = rotate_vec2_ccw90(sc.vel, 1)
            if t_dir == 0:
                ans_u, _, _ = _compute_forward_answer_and_margin(p_u, v_u, sc.charge, sc.group, sc.grid, sc.sym_tokens)
            else:
                ans_u, _, _, _ = _compute_inverse_answer_and_margins(
                    p_u, v_u, sc.charge, sc.group, sc.grid, sc.sym_tokens
                )
            if ans_u != sc.answer:
                unsync_changed += 1

            # Counterfactuals: ONLY Geom
            f8 = False
            for k in range(8):
                p2, v2, q2, grp2 = sample_p5b_particles(rng)
                if t_dir == 0:
                    a2, _, _ = _compute_forward_answer_and_margin(p2, v2, q2, grp2, sc.grid, sc.sym_tokens)
                else:
                    # Keep grid[3] fixed as observed measurement M_obs, test counterfactual candidate particle cloud!
                    a2, _, _, _ = _compute_inverse_answer_and_margins(p2, v2, q2, grp2, sc.grid, sc.sym_tokens)
                if a2 != sc.answer:
                    f8 = True
                    if k == 0:
                        cf_1["Geom"] += 1
            if f8:
                cf_8["Geom"] += 1

            # Counterfactuals: ONLY Grid
            f8 = False
            for k in range(8):
                g2 = sample_p5b_grid_layout(rng, horizontal_0deg=True)
                if t_dir == 1:
                    # Synthesize new sensor reading M from another random layout/emitter or keep valid M on g2 sensors
                    i_alt = (sc.true_emitter + 1 + k) % N_PARTICLES
                    pp, _ = step_particles_outer_box_only(sc.pos, sc.vel, sc.charge, (0.0, 0.0), 1, 0.42)
                    g2[3] = synthesize_emitter_sensor_map(pp, sc.charge, i_alt, g2, sc.cell_centers)
                _, a2, _, _ = solve_blind_from_observables(sc.pos, sc.vel, sc.charge, sc.group, g2, sc.sym_tokens)
                if a2 != sc.answer:
                    f8 = True
                    if k == 0:
                        cf_1["Grid"] += 1
            if f8:
                cf_8["Grid"] += 1

            # Counterfactuals: ONLY Sym
            f8 = False
            for k in range(8):
                s2 = sample_unified_sym_tokens(rng)
                _, a2, _, _ = solve_blind_from_observables(sc.pos, sc.vel, sc.charge, sc.group, sc.grid, s2)
                if a2 != sc.answer:
                    f8 = True
                    if k == 0:
                        cf_1["Sym"] += 1
            if f8:
                cf_8["Sym"] += 1

        n = float(len(scenes))
        return {
            "n_scenes": len(scenes),
            "max_class_pct": round(100.0 * float(hist.max()) / n, 2),
            "min_class_pct": round(100.0 * float(hist.min()) / n, 2),
            "class_counts_12": hist.tolist(),
            "sync_rotation_exact_invariance_pct": {str(k): round(100.0 * v / n, 2) for k, v in rot_exact.items()},
            "unsync_particle_only_90deg_label_change_pct": round(100.0 * unsync_changed / n, 2),
            "counterfactual_1draw_change_pct": {m: round(100.0 * v / n, 2) for m, v in cf_1.items()},
            "counterfactual_8draw_change_pct": {m: round(100.0 * v / n, 2) for m, v in cf_8.items()},
        }

    fwd_rep = _audit_dir(fwd_scenes, 0)
    inv_rep = _audit_dir(inv_scenes, 1)

    gate_pass = bool(
        n_both_valid == 0
        and blind_dir_exact == 2 * n_per_direction
        and inv_unique_ok == n_per_direction
        and max_fwd_particle_shift_on_wall_change == 0.0
        and fwd_rep["sync_rotation_exact_invariance_pct"] == {"90": 100.0, "180": 100.0, "270": 100.0}
        and inv_rep["sync_rotation_exact_invariance_pct"] == {"90": 100.0, "180": 100.0, "270": 100.0}
    )

    return {
        "p5b_pre_gpu_simulator_gate_pass": gate_pass,
        "elapsed_sec": round(time.time() - t0, 2),
        "three_call_schedule_conflict_audit": {
            "n_total_3call_schedules": len(ALL_6_SCHEDULES_3CALL),
            "n_single_schedules_satisfying_both_directions": n_both_valid,
            "schedules": sched_audit,
        },
        "hidden_direction_token_audit": {
            "explicit_dir_token_present_in_sym": False,
            "sym_slot0_always_TOK_START": True,
            "max_single_token_marginal_tv_fwd_vs_inv": round(max_single_pos_tv, 4),
            "blind_observable_solver_exact_match_pct": round(100.0 * blind_dir_exact / (2.0 * n_per_direction), 2),
        },
        "codex_r55_03_outer_box_only_forward_audit": {
            "max_particle_coord_shift_when_mutating_interior_walls": max_fwd_particle_shift_on_wall_change,
            "interior_walls_only_1draw_answer_change_pct": round(100.0 * fwd_wall_only_1draw_flip / n_per_direction, 2),
            "interior_walls_only_8draw_answer_change_pct": round(100.0 * fwd_wall_only_8draw_flip / n_per_direction, 2),
            "mean_nonlinear_diffusion_superposition_rel_gap": round(float(np.mean(nonlinear_superposition_rel_err)), 4),
        },
        "inverse_uniqueness_audit": {
            "unique_emitter_and_answer_pct": round(100.0 * inv_unique_ok / n_per_direction, 2),
            "min_emitter_l2_margin": round(float(np.min(inv_margins)), 4),
            "mean_emitter_l2_margin": round(float(np.mean(inv_margins)), 4),
        },
        "forward_Sym_Geom_Grid": fwd_rep,
        "inverse_Grid_Geom_Sym": inv_rep,
    }


# -----------------------------------------------------------------------------
# 7. CPU Unit Tests
# -----------------------------------------------------------------------------

class P5PrimeWorkspaceCPUTests(unittest.TestCase):
    def test_zero_3call_schedule_overlap_and_hidden_direction_token(self):
        fwd_ok = [s for s in ALL_6_SCHEDULES_3CALL if _schedule_satisfies_chain(s, (EXP_SYM, EXP_GEOM, EXP_GRID))]
        inv_ok = [s for s in ALL_6_SCHEDULES_3CALL if _schedule_satisfies_chain(s, (EXP_GRID, EXP_GEOM, EXP_SYM))]
        self.assertEqual(len(fwd_ok), 1)
        self.assertEqual(len(inv_ok), 1)
        self.assertEqual(set(fwd_ok) & set(inv_ok), set())

        rng = np.random.default_rng(123)
        for t_dir in (0, 1):
            sc = generate_p5b_scene(t_dir, rng)
            self.assertEqual(int(sc.sym_tokens[0]), TOK_START)
            self.assertEqual(int(sc.sym_tokens[6]), TOK_END)
            inf_d, ans_b, _, _ = solve_blind_from_observables(
                sc.pos, sc.vel, sc.charge, sc.group, sc.grid, sc.sym_tokens
            )
            self.assertEqual(inf_d, t_dir)
            self.assertEqual(ans_b, sc.answer)

    def test_codex_r55_03_outer_box_only_forward_and_exact_90_180_270_rotation(self):
        rng = np.random.default_rng(456)
        for t_dir in (0, 1):
            for _ in range(32):
                sc = generate_p5b_scene(t_dir, rng)
                if t_dir == 0:
                    _, _, p0 = _compute_forward_answer_and_margin(
                        sc.pos, sc.vel, sc.charge, sc.group, sc.grid, sc.sym_tokens
                    )
                    g_flipped_walls = sc.grid.copy()
                    g_flipped_walls[0] = 1.0 - g_flipped_walls[0]
                    g_flipped_walls[0][g_flipped_walls[2] > 0.5] = 0.0
                    _, _, p1 = _compute_forward_answer_and_margin(
                        sc.pos, sc.vel, sc.charge, sc.group, g_flipped_walls, sc.sym_tokens
                    )
                    # Codex R55/03: zero dependence of Forward Geom particle positions on interior Grid walls!
                    self.assertEqual(float(np.max(np.abs(p0 - p1))), 0.0)
                else:
                    _, inf_i, marg, _ = _compute_inverse_answer_and_margins(
                        sc.pos, sc.vel, sc.charge, sc.group, sc.grid, sc.sym_tokens
                    )
                    self.assertEqual(inf_i, sc.true_emitter)
                    self.assertGreaterEqual(marg, 0.18)

                for k_rot in (1, 2, 3):
                    sc_r = rotate_scene_synchronized(sc, k_rot)
                    self.assertEqual(sc_r.answer, sc.answer)
                    if t_dir == 1:
                        self.assertEqual(sc_r.true_emitter, sc.true_emitter)


def main() -> None:
    parser = argparse.ArgumentParser(description="P5' 3-Call Heterogeneous Simulator & Pre-GPU Audit")
    parser.add_argument("--test", action="store_true", help="Run CPU unit tests")
    parser.add_argument("--audit", action="store_true", help="Run 512+512 scene pre-GPU CPU audit")
    parser.add_argument("--n-per-dir", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20270105)
    args = parser.parse_args()

    run_both = not (args.test or args.audit)
    if args.test or run_both:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(P5PrimeWorkspaceCPUTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        if not res.wasSuccessful():
            raise SystemExit(1)
    if args.audit or run_both:
        rep = run_p5b_simulator_audit(n_per_direction=args.n_per_dir, seed=args.seed)
        print(json.dumps(rep, indent=2))
        if not rep["p5b_pre_gpu_simulator_gate_pass"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
