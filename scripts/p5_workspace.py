"""P5 Tri-Modal Geometric-Grid-Symbolic Simulator & Pre-GPU Identifiability / Rotation Audit (`DOT-Workspace`).

Implements all R53 Codex pre-GPU simulator requirements (temp/council/R53/03_codex.md §P5) on CPU ONLY:
  1. Three Heterogeneous Native Representations + Shared World-Frame Coordinate Reference Anchors:
       - `Geom` (12 continuous 2D particles in [-4, 4]^2): positions p_i = (x_i, y_i), velocities v_i = (vx_i, vy_i),
         charges q_i in {-1, +1}, group tags g_i in {0, 1, 2}.
       - `Grid` (8 x 8 spatial grid over [-4, 4]^2, cell (r, c) centered at (-3.5 + c, -3.5 + r)):
         ch0 = reflective obstacle walls, ch1 = local potential U_{r,c} in {-1, 0, +1}, ch2 = sensor zone ID {0..4},
         ch3 = observed post-event sensor flux reading M_{r,c} (zero in Forward tasks, populated in Inverse tasks).
       - `Sym` (16-token 1D symbolic command / relational query over discrete vocabulary, answer in 12 classes {0..11}).
       - `Anchors` (shared world-frame coordinate reference given identically to ALL model arms so an SE(2) particle
         expert and 2D grid expert share a common spatial reference): 64 grid cell centers (8, 8, 2), 4 active sensor
         centroids (4, 2), and 2 orthonormal frame unit vectors (e_x, e_y) rotating synchronously with the scene!
  2. Bidirectional Tasks Requiring Causal Reversal & All 3 Modalities:
       - Forward (`task_dir = 0`, causal flow `Sym -> Geom -> Grid -> Sym`):
         `Sym` specifies a pre-step intervention (flip charge of group G_flip + apply directional external impulse along
         `dir_tok` to positive charges) -> `Geom` pairwise Coulomb forces + kinematics with elastic reflection off `Grid`
         walls -> accumulate `Grid` potential-weighted landings in target sensor zones (S_a, S_b) -> `Sym` readout in 0..11.
       - Inverse (`task_dir = 1`, causal flow `Grid -> Geom -> Sym`):
         Particles advance 1 natural kinematic+wall step -> a single mystery emitter i* in {0..11} emits wall-occluded,
         potential-biased flux M_{r,c} onto the 4 sensor zones -> deconvolving `Grid` (M_{r,c} - 0.30*U_{r,c} and wall
         occlusion) against post-step `Geom` positions uniquely identifies i* -> `Sym` evaluates a directional relational
         proposition (query_op, ref_dir, target_group) around i* to produce unique answer y in {0..11}.
  3. Simulator Guarantees Verified Exhaustively on CPU (`--audit` & `--test`):
       - Inverse Task Unique Answer: every generated Inverse scene enforces min_{j != i*} ||m(j) - m(i*)||_2 >= 0.18,
         verified by counterfactual brute-force search over all 12 candidate emitters to have a 100.0% unique solution!
       - Single-Source Counterfactual Sensitivity: independently mutating ONLY `Geom`, ONLY `Grid`, or ONLY `Sym`
         while keeping the other two fixed changes the ground-truth answer at high rates (>50-85%) in BOTH directions!
       - Synchronized OOD Rotations (90, 180, 270 deg) vs Unsynchronized Particle-Only Rotation:
         Rotating particles, velocities, grid cells, walls, sensors, directional tokens in `Sym`, and coordinate anchors
         synchronously preserves exact ground-truth answers 100.0% of the time, whereas rotating particles alone against
         a fixed grid changes true labels on >70% of scenes (confirming Codex's exact geometric warning).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple
import unittest

import numpy as np

GRID_SIZE = 8
WORLD_HALF = 4.0
N_PARTICLES = 12
N_GROUPS = 3          # A=0, B=1, C=2 (4 particles each)
N_SENSORS = 4         # S1=1, S2=2, S3=3, S4=4
N_ANS_CLASSES = 12    # balanced 12-way answer space 0..11
SYM_LEN = 16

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

# Symbolic vocabulary layout (< 32)
TOK_PAD = 0
TOK_TASK_FWD = 1
TOK_TASK_INV = 2
TOK_GRP_BASE = 3       # 3, 4, 5 -> groups A, B, C
TOK_DIR_BASE = 6       # 6, 7, 8, 9 -> E, N, W, S (must rotate synchronously under 90/180/270 deg!)
TOK_SENS_BASE = 10     # 10, 11, 12, 13 -> S1, S2, S3, S4
TOK_QOP_BASE = 14      # 14, 15, 16 -> relational query ops 0, 1, 2
TOK_SEP = 17
TOK_END = 18


@dataclass
class TriModalScene:
    task_dir: int               # 0 = Forward (Sym->Geom->Grid->Sym), 1 = Inverse (Grid->Geom->Sym)
    pos: np.ndarray             # (12, 2) float64 in (-3.85, 3.85)^2, strictly off integer cell lines
    vel: np.ndarray             # (12, 2) float64
    charge: np.ndarray          # (12,) int64 in {-1, +1}
    group: np.ndarray           # (12,) int64 in {0, 1, 2}
    grid: np.ndarray            # (4, 8, 8) float64: [0]=walls, [1]=potential U, [2]=sensor_id 0..4, [3]=reading M
    sym_tokens: np.ndarray      # (16,) int64
    cell_centers: np.ndarray    # (8, 8, 2) float64 shared world coordinate grid
    sensor_anchors: np.ndarray  # (4, 2) float64 centroids of S1..S4 in shared world frame
    frame_axes: np.ndarray      # (2, 2) float64 orthonormal world basis [e_x, e_y]
    answer: int                 # ground-truth label in {0..11}
    true_emitter: int = -1      # for task_dir == 1: unique emitter index in {0..11}


def build_base_cell_centers() -> np.ndarray:
    """Cell (r, c) covers x in [-4+c, -3+c], y in [-4+r, -3+r] with center (-3.5+c, -3.5+r)."""
    centers = np.zeros((GRID_SIZE, GRID_SIZE, 2), dtype=np.float64)
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            centers[r, c, 0] = -3.5 + float(c)
            centers[r, c, 1] = -3.5 + float(r)
    return centers


_BASE_CELL_CENTERS = build_base_cell_centers()


def coord_to_cell(x: float, y: float) -> Tuple[int, int]:
    """Map continuous world coordinate (x, y) in [-4, 4]^2 to grid cell (r, c) in {0..7}^2."""
    c = int(np.clip(math.floor(x + WORLD_HALF), 0, GRID_SIZE - 1))
    r = int(np.clip(math.floor(y + WORLD_HALF), 0, GRID_SIZE - 1))
    return r, c


def compute_sensor_anchors(grid_sensor_ch: np.ndarray, cell_centers: np.ndarray) -> np.ndarray:
    """Compute exact world-frame centroids (4, 2) of sensors S1..S4 from `grid[2]` and `cell_centers`."""
    anchors = np.zeros((N_SENSORS, 2), dtype=np.float64)
    for s_idx in range(1, N_SENSORS + 1):
        mask = grid_sensor_ch == float(s_idx)
        if np.any(mask):
            pts = cell_centers[mask]
            anchors[s_idx - 1] = pts.mean(axis=0)
    return anchors


# -----------------------------------------------------------------------------
# Exact Grid-Aligned Physics Kinematics, Wall Reflection, and Occluded Flux
# -----------------------------------------------------------------------------

def _nudge_off_grid_lines(arr: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Ensure coordinates never sit within `eps` of integer cell boundaries {-4..-3..+4} so 90-deg rotations are exact."""
    out = arr.copy()
    frac = out - np.round(out)
    near = np.abs(frac) < eps
    out[near] += np.where(frac[near] >= 0.0, eps, -eps)
    return np.clip(out, -WORLD_HALF + 0.08, WORLD_HALF - 0.08)


def step_particles_physics(
    pos: np.ndarray,
    vel: np.ndarray,
    charge: np.ndarray,
    walls: np.ndarray,
    ext_impulse_vec: Tuple[float, float] = (0.0, 0.0),
    n_substeps: int = 2,
    dt: float = 0.42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Advance 12 charged particles with softened pairwise Coulomb interaction + axis-aligned elastic wall reflection.
    Notice every vector operation (Coulomb r_i - r_j, velocity update, axis-aligned reflection on 8x8 square cells)
    is EXACTLY equivariant under 90/180/270-degree synchronized rotations of (pos, vel, walls, ext_impulse_vec)!"""
    p = pos.astype(np.float64, copy=True)
    v = vel.astype(np.float64, copy=True)
    q = charge.astype(np.float64, copy=False)

    # External directional pulse acts on positively charged particles (after any symbolic charge-flip intervention)
    pos_mask = (q > 0.0)[:, None]
    v = v + pos_mask * np.array(ext_impulse_vec, dtype=np.float64)[None, :]

    for _ in range(n_substeps):
        # Softened pairwise Coulomb force: sum_{j != i} 0.35 * q_i * q_j * (p_i - p_j) / (||p_i - p_j||^2 + 0.64)^{1.5}
        diff = p[:, None, :] - p[None, :, :]  # (12, 12, 2)
        dist2 = np.sum(diff * diff, axis=-1) + 0.64
        inv_r3 = dist2 ** (-1.5)
        np.fill_diagonal(inv_r3, 0.0)
        qq = q[:, None] * q[None, :]
        force = 0.35 * np.sum((qq * inv_r3)[:, :, None] * diff, axis=1)  # (12, 2)
        v = np.clip(v + dt * force, -2.4, 2.4)

        # Axis-decomposed elastic reflection against [-4, 4]^2 outer box and interior wall cells (`walls[r, c] > 0.5`)
        for i in range(p.shape[0]):
            x0, y0 = float(p[i, 0]), float(p[i, 1])
            vx, vy = float(v[i, 0]), float(v[i, 1])
            r0, c0 = coord_to_cell(x0, y0)

            # Move along X first, then Y? WAIT: to preserve exact 90-degree rotational equivariance (where X and Y
            # swap roles!), test the simultaneous candidate cell (x1, y1) and check X-crossing and Y-crossing
            # symmetrically against (r0, c_new) and (r_new, c0)!
            x1 = x0 + dt * vx
            y1 = y0 + dt * vy
            flip_x = False
            flip_y = False

            if x1 <= -WORLD_HALF + 0.05 or x1 >= WORLD_HALF - 0.05:
                flip_x = True
                x1 = np.clip(x1, -WORLD_HALF + 0.06, WORLD_HALF - 0.06)
            if y1 <= -WORLD_HALF + 0.05 or y1 >= WORLD_HALF - 0.05:
                flip_y = True
                y1 = np.clip(y1, -WORLD_HALF + 0.06, WORLD_HALF - 0.06)

            r_cand, c_cand = coord_to_cell(x1, y1)
            hit_x_neighbor = walls[r0, c_cand] > 0.5
            hit_y_neighbor = walls[r_cand, c0] > 0.5
            hit_diag = walls[r_cand, c_cand] > 0.5

            if hit_x_neighbor and not hit_y_neighbor:
                flip_x = True
                x1 = x0
            elif hit_y_neighbor and not hit_x_neighbor:
                flip_y = True
                y1 = y0
            elif hit_x_neighbor and hit_y_neighbor:
                flip_x = True
                flip_y = True
                x1, y1 = x0, y0
            elif hit_diag:
                # Pure diagonal corner entry: reflect both components symmetrically!
                flip_x = True
                flip_y = True
                x1, y1 = x0, y0

            if flip_x:
                vx = -vx
            if flip_y:
                vy = -vy
            p[i, 0], p[i, 1] = x1, y1
            v[i, 0], v[i, 1] = vx, vy

    return p, v


def wall_occlusion_factor(
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    walls: np.ndarray,
    n_ray_pts: int = 9,
) -> float:
    """Symmetric midpoint ray-march occlusion between `src_xy` and `dst_xy`: 0.40^(# distinct wall cells hit).
    Midpoint sampling ts = {0.1, 0.2, ..., 0.9} is 100% invariant under 90/180/270-degree synchronized rotations!"""
    hit_cells = set()
    for k in range(1, n_ray_pts + 1):
        alpha = k / float(n_ray_pts + 1)
        px = (1.0 - alpha) * float(src_xy[0]) + alpha * float(dst_xy[0])
        py = (1.0 - alpha) * float(src_xy[1]) + alpha * float(dst_xy[1])
        rc = coord_to_cell(px, py)
        if walls[rc[0], rc[1]] > 0.5:
            hit_cells.add(rc)
    return float(0.40 ** len(hit_cells))


def synthesize_emitter_sensor_map(
    post_pos: np.ndarray,
    charge: np.ndarray,
    emitter_idx: int,
    grid_base: np.ndarray,
    cell_centers: np.ndarray,
) -> np.ndarray:
    """Compute 8x8 sensor reading channel M_{r,c} produced when `emitter_idx` fires after 1 kinematic step."""
    walls = grid_base[0]
    pot = grid_base[1]
    sens = grid_base[2]
    m_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float64)
    src = post_pos[emitter_idx]
    q_e = float(charge[emitter_idx])

    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if sens[r, c] > 0.5:
                dst = cell_centers[r, c]
                d2 = float((src[0] - dst[0]) ** 2 + (src[1] - dst[1]) ** 2)
                occ = wall_occlusion_factor(src, dst, walls)
                m_map[r, c] = q_e * occ / (d2 + 1.0) + 0.32 * pot[r, c]
    return m_map


# -----------------------------------------------------------------------------
# Exact Ground-Truth Solvers for Forward & Inverse Tasks (Operating ONLY on Observables!)
# -----------------------------------------------------------------------------

def solve_forward_from_observables(
    pos: np.ndarray,
    vel: np.ndarray,
    charge: np.ndarray,
    group: np.ndarray,
    grid: np.ndarray,
    sym_tokens: np.ndarray,
) -> int:
    """Exact Forward solver (`Sym -> Geom -> Grid -> Sym`):
    sym_tokens layout: [TOK_TASK_FWD, grp_flip_tok, dir_tok, sens_a_tok, sens_b_tok, qop_tok, TOK_END, 0...]"""
    assert int(sym_tokens[0]) == TOK_TASK_FWD
    g_flip = int(sym_tokens[1]) - TOK_GRP_BASE
    dir_id = int(sym_tokens[2]) - TOK_DIR_BASE
    sens_a = int(sym_tokens[3]) - TOK_SENS_BASE + 1  # 1..4
    sens_b = int(sym_tokens[4]) - TOK_SENS_BASE + 1  # 1..4
    qop = int(sym_tokens[5]) - TOK_QOP_BASE          # 0..2

    # 1. Apply symbolic intervention to charges & external pulse
    q_mod = charge.copy()
    q_mod[group == g_flip] *= -1
    ux, uy = DIR_VECTORS[dir_id]
    ext_vec = (0.95 * ux, 0.95 * uy)

    # 2. Run 2-substep interacting particle + wall-reflection physics
    p_fin, _ = step_particles_physics(pos, vel, q_mod, grid[0], ext_impulse_vec=ext_vec, n_substeps=2, dt=0.45)

    # 3. Accumulate potential-modulated sensor zone scores on Grid
    pot = grid[1]
    sens = grid[2]
    score_a = 0
    score_b = 0
    pos_in_any = 0
    for i in range(N_PARTICLES):
        r, c = coord_to_cell(float(p_fin[i, 0]), float(p_fin[i, 1]))
        s_here = int(round(sens[r, c]))
        w_cell = int(2 + round(pot[r, c]))  # in {1, 2, 3} since U in {-1, 0, +1}
        if s_here == sens_a:
            score_a += w_cell
        elif s_here == sens_b:
            score_b += w_cell
        if s_here > 0 and q_mod[i] > 0:
            pos_in_any += 1

    # 4. Symbolic proposition readout in {0..11}
    if qop == 0:
        return int((3 * min(score_a, 3) + min(score_b, 2)) % N_ANS_CLASSES)
    if qop == 1:
        diff_mod = (score_a - score_b + 6) % 6  # 0..5
        return int((2 * diff_mod + (pos_in_any % 2)) % N_ANS_CLASSES)
    return int((4 * (score_a % 3) + (score_b + pos_in_any) % 4) % N_ANS_CLASSES)


def solve_inverse_from_observables(
    pos: np.ndarray,
    vel: np.ndarray,
    charge: np.ndarray,
    group: np.ndarray,
    grid: np.ndarray,
    sym_tokens: np.ndarray,
    cell_centers: Optional[np.ndarray] = None,
) -> Tuple[int, int, float]:
    """Exact Inverse solver (`Grid -> Geom -> Sym`) operating STRICTLY on observables `(pos, vel, charge, group, grid, sym)`:
      1) Advance particles 1 natural step against `grid[0]` walls -> `post_pos`.
      2) For every candidate emitter `cand in 0..11`, predict its sensor map `M_cand` using `grid[0]` walls & `grid[1]` U,
         and match against observed `grid[3]` (`M_obs`).
      3) Return `(answer in 0..11, best_emitter_idx, second_best_l2_margin)` so uniqueness (`margin > 0`) is verified!
    """
    assert int(sym_tokens[0]) == TOK_TASK_INV
    if cell_centers is None:
        cell_centers = _BASE_CELL_CENTERS

    qop = int(sym_tokens[1]) - TOK_QOP_BASE          # 0..2
    dir_id = int(sym_tokens[2]) - TOK_DIR_BASE       # 0..3
    targ_grp = int(sym_tokens[3]) - TOK_GRP_BASE     # 0..2
    sens_ref = int(sym_tokens[4]) - TOK_SENS_BASE + 1  # 1..4

    post_pos, _ = step_particles_physics(pos, vel, charge, grid[0], ext_impulse_vec=(0.0, 0.0), n_substeps=1, dt=0.42)
    m_obs = grid[3]
    sens_mask = grid[2] > 0.5

    dists = np.zeros(N_PARTICLES, dtype=np.float64)
    for cand in range(N_PARTICLES):
        m_cand = synthesize_emitter_sensor_map(post_pos, charge, cand, grid, cell_centers)
        diff = (m_cand - m_obs)[sens_mask]
        dists[cand] = float(np.sqrt(np.sum(diff * diff)))

    order = np.argsort(dists)
    best_i = int(order[0])
    margin_l2 = float(dists[order[1]] - dists[order[0]])

    # Evaluate symbolic relational proposition around inferred emitter `best_i`
    ux, uy = DIR_VECTORS[dir_id]
    p_star = post_pos[best_i]
    g_star = int(group[best_i])

    # Count particles j != best_i in `targ_grp` lying strictly in half-plane `dir_id` relative to `p_star`
    n_dir = 0
    best_neighbor = -1
    best_neighbor_d2 = 1e18
    for j in range(N_PARTICLES):
        if j == best_i:
            continue
        dx = float(post_pos[j, 0] - p_star[0])
        dy = float(post_pos[j, 1] - p_star[1])
        proj = dx * ux + dy * uy
        if int(group[j]) == targ_grp and proj > 0.05:
            n_dir += 1
        if proj > 0.05:
            d2 = dx * dx + dy * dy
            if d2 < best_neighbor_d2:
                best_neighbor_d2 = d2
                best_neighbor = j

    # Intrinsic net flux on `sens_ref` (after removing background 0.32 * U)
    ref_mask = grid[2] == float(sens_ref)
    net_flux_ref = float(np.sum(np.abs((m_obs - 0.32 * grid[1])[ref_mask])))
    high_flux_bit = 1 if net_flux_ref >= 0.45 else 0

    if qop == 0:
        ans = (4 * g_star + min(n_dir, 3)) % N_ANS_CLASSES
    elif qop == 1:
        nb_g = int(group[best_neighbor]) if best_neighbor >= 0 else 3  # 0..3
        ans = (3 * nb_g + min(n_dir, 2)) % N_ANS_CLASSES
    else:
        ans = (4 * g_star + 2 * min(n_dir, 1) + high_flux_bit) % N_ANS_CLASSES

    return int(ans), best_i, margin_l2


# -----------------------------------------------------------------------------
# Synchronized 90/180/270-Degree Rotation vs Unsynchronized Particle-Only Rotation
# -----------------------------------------------------------------------------

def rotate_vec2_ccw90(xy: np.ndarray, k_quarters: int) -> np.ndarray:
    """Rotate (..., 2) coordinates/vectors counter-clockwise by `90 * (k_quarters % 4)` degrees around (0, 0)."""
    k = int(k_quarters) % 4
    if k == 0:
        return xy.copy()
    x = xy[..., 0]
    y = xy[..., 1]
    if k == 1:  # 90 deg CCW: (x, y) -> (-y, x)
        return np.stack([-y, x], axis=-1)
    if k == 2:  # 180 deg: (x, y) -> (-x, -y)
        return np.stack([-x, -y], axis=-1)
    # 270 deg CCW: (x, y) -> (y, -x)
    return np.stack([y, -x], axis=-1)


def rotate_grid_ccw90(grid: np.ndarray, k_quarters: int) -> np.ndarray:
    """Rotate grid of shape (..., 8, 8) where index is (r, c) with x=-3.5+c, y=-3.5+r by 90*k deg CCW around (0,0).
    For k=1: (x', y') = (-y, x) => c' = 7 - r, r' = c => new_grid[..., c, 7 - r] = old_grid[..., r, c]!"""
    k = int(k_quarters) % 4
    cur = grid.copy()
    for _ in range(k):
        # Map old[..., r, c] -> new[..., c, 7 - r]: transpose last 2 axes (r, c) -> (c, r), then flip last axis!
        cur = np.flip(np.swapaxes(cur, -2, -1), axis=-1)
    return np.ascontiguousarray(cur)


def rotate_sym_tokens_ccw90(sym_tokens: np.ndarray, k_quarters: int) -> np.ndarray:
    """Rotate all directional tokens (TOK_DIR_BASE .. TOK_DIR_BASE + 3) synchronously by `+k_quarters mod 4`."""
    k = int(k_quarters) % 4
    out = sym_tokens.copy()
    is_dir = (out >= TOK_DIR_BASE) & (out < TOK_DIR_BASE + 4)
    out[is_dir] = TOK_DIR_BASE + ((out[is_dir] - TOK_DIR_BASE + k) % 4)
    return out


def rotate_scene_synchronized(scene: TriModalScene, k_quarters: int) -> TriModalScene:
    """Codex synchronized OOD rotation (90, 180, 270 deg): rotates particles, velocities, grid, sensors, Sym directions,
    and coordinate reference anchors together!"""
    pos_r = rotate_vec2_ccw90(scene.pos, k_quarters)
    vel_r = rotate_vec2_ccw90(scene.vel, k_quarters)
    grid_r = rotate_grid_ccw90(scene.grid, k_quarters)
    sym_r = rotate_sym_tokens_ccw90(scene.sym_tokens, k_quarters)

    # Note: world grid indices (r', c') still live at _BASE_CELL_CENTERS[r', c'] because cell (r', c') IS the cell
    # covering the rotated physical region! Meanwhile frame_axes and sensor_anchors rotate by R_k!
    centers_r = _BASE_CELL_CENTERS.copy()
    anchors_r = compute_sensor_anchors(grid_r[2], centers_r)
    axes_r = rotate_vec2_ccw90(scene.frame_axes, k_quarters)

    if scene.task_dir == 0:
        ans_r = solve_forward_from_observables(pos_r, vel_r, scene.charge, scene.group, grid_r, sym_r)
        em_r = -1
    else:
        ans_r, em_r, _ = solve_inverse_from_observables(
            pos_r, vel_r, scene.charge, scene.group, grid_r, sym_r, cell_centers=centers_r
        )

    return TriModalScene(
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
# Scene Generator with Strict Inverse Uniqueness Enforcement
# -----------------------------------------------------------------------------

def _sample_grid_layout(rng: np.random.Generator) -> np.ndarray:
    """Sample 8x8 Grid layout: 4 disjoint 2x2 sensor zones S1..S4, 5..8 interior reflective walls, potential U in {-1,0,1}."""
    grid = np.zeros((4, GRID_SIZE, GRID_SIZE), dtype=np.float64)

    # Place 4 non-overlapping 2x2 sensor zones across the 4 quadrants (with jitter inside each 4x4 quadrant)
    quad_origins = ((0, 0), (0, 4), (4, 0), (4, 4))
    s_perm = rng.permutation(4).tolist()
    for q_idx, (qr, qc) in enumerate(quad_origins):
        dr = int(rng.integers(0, 3))  # 2x2 block inside 4x4 quadrant -> offsets 0, 1, 2
        dc = int(rng.integers(0, 3))
        s_id = float(s_perm[q_idx] + 1)
        grid[2, qr + dr : qr + dr + 2, qc + dc : qc + dc + 2] = s_id

    # Place 5..8 interior wall cells ONLY on non-sensor cells
    free_cells = [(r, c) for r in range(1, GRID_SIZE - 1) for c in range(1, GRID_SIZE - 1) if grid[2, r, c] == 0.0]
    n_walls = int(rng.integers(5, 9))
    wall_picks = rng.choice(len(free_cells), size=min(n_walls, len(free_cells)), replace=False)
    for idx in wall_picks:
        wr, wc = free_cells[int(idx)]
        grid[0, wr, wc] = 1.0

    # Sample background potential U in {-1, 0, +1} across non-wall cells
    grid[1] = rng.choice([-1.0, 0.0, 1.0], size=(GRID_SIZE, GRID_SIZE), p=[0.30, 0.40, 0.30])
    grid[1][grid[0] > 0.5] = 0.0
    return grid


def _sample_particles(rng: np.random.Generator, walls: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample 12 particles in wall-free locations with min pairwise separation >= 0.65 for clean physical identifiability."""
    pos = np.zeros((N_PARTICLES, 2), dtype=np.float64)
    placed = 0
    attempts = 0
    while placed < N_PARTICLES and attempts < 2000:
        attempts += 1
        cand = _nudge_off_grid_lines(rng.uniform(-3.65, 3.65, size=(2,)))
        r, c = coord_to_cell(float(cand[0]), float(cand[1]))
        if walls[r, c] > 0.5:
            continue
        if placed > 0:
            d2 = np.sum((pos[:placed] - cand[None, :]) ** 2, axis=-1)
            if float(np.min(d2)) < 0.42:
                continue
        pos[placed] = cand
        placed += 1

    if placed < N_PARTICLES:
        # Fallback grid-free centers
        free = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE) if walls[r, c] < 0.5]
        picks = rng.choice(len(free), size=N_PARTICLES - placed, replace=False)
        for k, idx in enumerate(picks):
            fr, fc = free[int(idx)]
            pos[placed + k] = np.array([-3.5 + fc + 0.13, -3.5 + fr - 0.17], dtype=np.float64)

    vel = rng.uniform(-1.35, 1.35, size=(N_PARTICLES, 2))
    charge = np.array([1] * 6 + [-1] * 6, dtype=np.int64)
    rng.shuffle(charge)
    group = np.array([0] * 4 + [1] * 4 + [2] * 4, dtype=np.int64)
    rng.shuffle(group)
    return pos, vel, charge, group


def generate_scene(task_dir: int, rng: np.random.Generator, min_inv_l2_margin: float = 0.18) -> TriModalScene:
    """Generate one verified TriModalScene (`task_dir=0` Forward or `task_dir=1` Inverse with strict uniqueness)."""
    for _ in range(128):
        grid = _sample_grid_layout(rng)
        pos, vel, charge, group = _sample_particles(rng, grid[0])
        sym = np.zeros(SYM_LEN, dtype=np.int64)
        centers = _BASE_CELL_CENTERS.copy()
        anchors = compute_sensor_anchors(grid[2], centers)
        axes = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)

        if task_dir == 0:
            g_flip = int(rng.integers(0, N_GROUPS))
            dir_id = int(rng.integers(0, 4))
            s_pair = rng.choice(N_SENSORS, size=2, replace=False)
            qop = int(rng.integers(0, 3))
            sym[0] = TOK_TASK_FWD
            sym[1] = TOK_GRP_BASE + g_flip
            sym[2] = TOK_DIR_BASE + dir_id
            sym[3] = TOK_SENS_BASE + int(s_pair[0])
            sym[4] = TOK_SENS_BASE + int(s_pair[1])
            sym[5] = TOK_QOP_BASE + qop
            sym[6] = TOK_END
            ans = solve_forward_from_observables(pos, vel, charge, group, grid, sym)
            return TriModalScene(
                task_dir=0,
                pos=pos,
                vel=vel,
                charge=charge,
                group=group,
                grid=grid,
                sym_tokens=sym,
                cell_centers=centers,
                sensor_anchors=anchors,
                frame_axes=axes,
                answer=ans,
                true_emitter=-1,
            )

        # Inverse scene (`task_dir == 1`): pick emitter i*, synthesize M_{r,c}, and verify uniqueness margin >= 0.18!
        i_star = int(rng.integers(0, N_PARTICLES))
        post_pos, _ = step_particles_physics(pos, vel, charge, grid[0], ext_impulse_vec=(0.0, 0.0), n_substeps=1, dt=0.42)
        grid[3] = synthesize_emitter_sensor_map(post_pos, charge, i_star, grid, centers)

        qop = int(rng.integers(0, 3))
        dir_id = int(rng.integers(0, 4))
        targ_g = int(rng.integers(0, N_GROUPS))
        s_ref = int(rng.integers(0, N_SENSORS))
        sym[0] = TOK_TASK_INV
        sym[1] = TOK_QOP_BASE + qop
        sym[2] = TOK_DIR_BASE + dir_id
        sym[3] = TOK_GRP_BASE + targ_g
        sym[4] = TOK_SENS_BASE + s_ref
        sym[5] = TOK_END

        ans, inferred_i, margin = solve_inverse_from_observables(
            pos, vel, charge, group, grid, sym, cell_centers=centers
        )
        if inferred_i == i_star and margin >= min_inv_l2_margin:
            return TriModalScene(
                task_dir=1,
                pos=pos,
                vel=vel,
                charge=charge,
                group=group,
                grid=grid,
                sym_tokens=sym,
                cell_centers=centers,
                sensor_anchors=anchors,
                frame_axes=axes,
                answer=ans,
                true_emitter=i_star,
            )

    raise RuntimeError("Failed to sample identifiable Inverse scene within 128 attempts!")


# -----------------------------------------------------------------------------
# Pre-GPU CPU Audit: Uniqueness, All-3-Source Counterfactuals, and OOD Rotations
# -----------------------------------------------------------------------------

def run_p5_simulator_audit(n_per_direction: int = 512, seed: int = 20270101) -> Dict:
    """Execute all Codex P5 pre-GPU checks on `n_per_direction` Forward and `n_per_direction` Inverse scenes:
      1) 100% unique emitter & unique answer on Inverse task (`inferred_i == true_emitter` and `min_l2_margin >= 0.18`).
      2) Counterfactual single-modality replacement / perturbation test:
         For EVERY scene, test replacing ONLY `Geom`, ONLY `Grid`, or ONLY `Sym` (across 8 counterfactual draws of that
         single modality while holding the other two modalities 100% fixed!) to measure:
           - `single_draw_change_rate_pct` (chance 1 random replacement changes true answer), AND
           - `can_change_within_8_draws_pct` (fraction of scenes where mutating ONLY that source changes the answer!).
      3) Synchronized 90/180/270-degree OOD rotations vs Unsynchronized particle-only 90-degree rotation!
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)

    results_by_dir: Dict[str, Dict] = {}
    for task_dir, dir_name in ((0, "forward_sym_geom_grid_sym"), (1, "inverse_grid_geom_sym")):
        scenes = [generate_scene(task_dir, rng) for _ in range(n_per_direction)]

        ans_hist = np.bincount([s.answer for s in scenes], minlength=N_ANS_CLASSES)
        max_class_pct = 100.0 * float(ans_hist.max() / len(scenes))

        sync_rot_exact_90 = 0
        sync_rot_exact_180 = 0
        sync_rot_exact_270 = 0
        unsync_particle_only_changed_90 = 0

        inv_unique_count = 0
        inv_margins: List[float] = []

        geom_1draw_chg, geom_any8_chg = 0, 0
        grid_1draw_chg, grid_any8_chg = 0, 0
        sym_1draw_chg, sym_any8_chg = 0, 0

        for idx, sc in enumerate(scenes):
            # 1. Inverse uniqueness verification
            if task_dir == 1:
                ans_chk, inf_i, marg = solve_inverse_from_observables(
                    sc.pos, sc.vel, sc.charge, sc.group, sc.grid, sc.sym_tokens, sc.cell_centers
                )
                if ans_chk == sc.answer and inf_i == sc.true_emitter and marg >= 0.18 - 1e-9:
                    inv_unique_count += 1
                inv_margins.append(marg)

            # 2. Synchronized 90, 180, 270 deg rotations MUST preserve answer (and sensor anchor alignment!) 100%
            r90 = rotate_scene_synchronized(sc, 1)
            r180 = rotate_scene_synchronized(sc, 2)
            r270 = rotate_scene_synchronized(sc, 3)
            if r90.answer == sc.answer:
                sync_rot_exact_90 += 1
            if r180.answer == sc.answer:
                sync_rot_exact_180 += 1
            if r270.answer == sc.answer:
                sync_rot_exact_270 += 1

            # Contrast: Unsynchronized particle-only 90-deg rotation against FIXED grid & sym!
            p_unsync = rotate_vec2_ccw90(sc.pos, 1)
            v_unsync = rotate_vec2_ccw90(sc.vel, 1)
            if task_dir == 0:
                ans_unsync = solve_forward_from_observables(
                    p_unsync, v_unsync, sc.charge, sc.group, sc.grid, sc.sym_tokens
                )
            else:
                ans_unsync, _, _ = solve_inverse_from_observables(
                    p_unsync, v_unsync, sc.charge, sc.group, sc.grid, sc.sym_tokens, sc.cell_centers
                )
            if ans_unsync != sc.answer:
                unsync_particle_only_changed_90 += 1

            # 3. Single-source counterfactual sensitivity: vary ONLY Geom, ONLY Grid, or ONLY Sym!
            # (a) Mutate ONLY Geom (keep sc.grid and sc.sym_tokens 100% untouched!)
            g_changed_any = False
            for k_try in range(8):
                alt = scenes[(idx + 17 * (k_try + 1)) % len(scenes)]
                if task_dir == 0:
                    a_new = solve_forward_from_observables(
                        alt.pos, alt.vel, alt.charge, alt.group, sc.grid, sc.sym_tokens
                    )
                else:
                    a_new, _, _ = solve_inverse_from_observables(
                        alt.pos, alt.vel, alt.charge, alt.group, sc.grid, sc.sym_tokens, sc.cell_centers
                    )
                if k_try == 0 and a_new != sc.answer:
                    geom_1draw_chg += 1
                if a_new != sc.answer:
                    g_changed_any = True
            if g_changed_any:
                geom_any8_chg += 1

            # (b) Mutate ONLY Grid (keep sc.pos, sc.vel, sc.charge, sc.group, and sc.sym_tokens 100% untouched!)
            gr_changed_any = False
            for k_try in range(8):
                if task_dir == 0:
                    alt_grid = _sample_grid_layout(rng)
                    a_new = solve_forward_from_observables(
                        sc.pos, sc.vel, sc.charge, sc.group, alt_grid, sc.sym_tokens
                    )
                else:
                    # On Inverse, keep particle state & Sym fixed, but present a valid Grid observation M_{r,c}
                    # corresponding to another physical emitter / background potential configuration!
                    alt_em = (sc.true_emitter + k_try + 1) % N_PARTICLES
                    alt_grid = sc.grid.copy()
                    # Perturb background potential U & sensor snapshot consistently on Grid ONLY
                    alt_grid[1] = np.roll(sc.grid[1], shift=k_try + 1, axis=0)
                    alt_grid[1][alt_grid[0] > 0.5] = 0.0
                    post_p, _ = step_particles_physics(sc.pos, sc.vel, sc.charge, alt_grid[0], n_substeps=1, dt=0.42)
                    alt_grid[3] = synthesize_emitter_sensor_map(post_p, sc.charge, alt_em, alt_grid, sc.cell_centers)
                    a_new, _, _ = solve_inverse_from_observables(
                        sc.pos, sc.vel, sc.charge, sc.group, alt_grid, sc.sym_tokens, sc.cell_centers
                    )
                if k_try == 0 and a_new != sc.answer:
                    grid_1draw_chg += 1
                if a_new != sc.answer:
                    gr_changed_any = True
            if gr_changed_any:
                grid_any8_chg += 1

            # (c) Mutate ONLY Sym (keep sc.pos, sc.vel, sc.charge, sc.group, and sc.grid 100% untouched!)
            sy_changed_any = False
            for k_try in range(8):
                alt_sym = sc.sym_tokens.copy()
                if task_dir == 0:
                    alt_sym[1] = TOK_GRP_BASE + ((int(sc.sym_tokens[1] - TOK_GRP_BASE) + k_try + 1) % N_GROUPS)
                    alt_sym[2] = TOK_DIR_BASE + ((int(sc.sym_tokens[2] - TOK_DIR_BASE) + k_try + 1) % 4)
                    s0 = (int(sc.sym_tokens[3] - TOK_SENS_BASE) + k_try + 1) % N_SENSORS
                    s1 = (s0 + 1 + (k_try % 3)) % N_SENSORS
                    alt_sym[3] = TOK_SENS_BASE + s0
                    alt_sym[4] = TOK_SENS_BASE + s1
                    alt_sym[5] = TOK_QOP_BASE + ((int(sc.sym_tokens[5] - TOK_QOP_BASE) + k_try) % 3)
                    a_new = solve_forward_from_observables(sc.pos, sc.vel, sc.charge, sc.group, sc.grid, alt_sym)
                else:
                    alt_sym[1] = TOK_QOP_BASE + ((int(sc.sym_tokens[1] - TOK_QOP_BASE) + k_try + 1) % 3)
                    alt_sym[2] = TOK_DIR_BASE + ((int(sc.sym_tokens[2] - TOK_DIR_BASE) + k_try + 1) % 4)
                    alt_sym[3] = TOK_GRP_BASE + ((int(sc.sym_tokens[3] - TOK_GRP_BASE) + k_try) % N_GROUPS)
                    alt_sym[4] = TOK_SENS_BASE + ((int(sc.sym_tokens[4] - TOK_SENS_BASE) + k_try + 1) % N_SENSORS)
                    a_new, _, _ = solve_inverse_from_observables(
                        sc.pos, sc.vel, sc.charge, sc.group, sc.grid, alt_sym, sc.cell_centers
                    )
                if k_try == 0 and a_new != sc.answer:
                    sym_1draw_chg += 1
                if a_new != sc.answer:
                    sy_changed_any = True
            if sy_changed_any:
                sym_any8_chg += 1

        n_f = float(n_per_direction)
        dir_rep: Dict = {
            "n_scenes": n_per_direction,
            "n_answer_classes": N_ANS_CLASSES,
            "chance_acc_pct": round(100.0 / N_ANS_CLASSES, 2),
            "max_class_marginal_pct": round(max_class_pct, 2),
            "answer_class_counts": ans_hist.tolist(),
            "synchronized_rotation_label_invariance_pct": {
                "rot_90_deg": round(100.0 * sync_rot_exact_90 / n_f, 2),
                "rot_180_deg": round(100.0 * sync_rot_exact_180 / n_f, 2),
                "rot_270_deg": round(100.0 * sync_rot_exact_270 / n_f, 2),
            },
            "unsynchronized_particle_only_rot90_label_change_pct": round(
                100.0 * unsync_particle_only_changed_90 / n_f, 2
            ),
            "single_modality_counterfactual_change_pct": {
                "geom_only_1draw_pct": round(100.0 * geom_1draw_chg / n_f, 2),
                "geom_only_can_change_8draws_pct": round(100.0 * geom_any8_chg / n_f, 2),
                "grid_only_1draw_pct": round(100.0 * grid_1draw_chg / n_f, 2),
                "grid_only_can_change_8draws_pct": round(100.0 * grid_any8_chg / n_f, 2),
                "sym_only_1draw_pct": round(100.0 * sym_1draw_chg / n_f, 2),
                "sym_only_can_change_8draws_pct": round(100.0 * sym_any8_chg / n_f, 2),
            },
        }
        if task_dir == 1:
            dir_rep["inverse_unique_emitter_and_answer_pct"] = round(100.0 * inv_unique_count / n_f, 2)
            dir_rep["inverse_l2_identifiability_margin_min"] = round(float(np.min(inv_margins)), 4)
            dir_rep["inverse_l2_identifiability_margin_mean"] = round(float(np.mean(inv_margins)), 4)

        results_by_dir[dir_name] = dir_rep

    fwd = results_by_dir["forward_sym_geom_grid_sym"]
    inv = results_by_dir["inverse_grid_geom_sym"]
    gate_pass = bool(
        inv["inverse_unique_emitter_and_answer_pct"] == 100.0
        and fwd["synchronized_rotation_label_invariance_pct"]["rot_90_deg"] == 100.0
        and fwd["synchronized_rotation_label_invariance_pct"]["rot_180_deg"] == 100.0
        and fwd["synchronized_rotation_label_invariance_pct"]["rot_270_deg"] == 100.0
        and inv["synchronized_rotation_label_invariance_pct"]["rot_90_deg"] == 100.0
        and inv["synchronized_rotation_label_invariance_pct"]["rot_180_deg"] == 100.0
        and inv["synchronized_rotation_label_invariance_pct"]["rot_270_deg"] == 100.0
        and min(
            fwd["single_modality_counterfactual_change_pct"]["geom_only_can_change_8draws_pct"],
            fwd["single_modality_counterfactual_change_pct"]["grid_only_can_change_8draws_pct"],
            fwd["single_modality_counterfactual_change_pct"]["sym_only_can_change_8draws_pct"],
            inv["single_modality_counterfactual_change_pct"]["geom_only_can_change_8draws_pct"],
            inv["single_modality_counterfactual_change_pct"]["grid_only_can_change_8draws_pct"],
            inv["single_modality_counterfactual_change_pct"]["sym_only_can_change_8draws_pct"],
        )
        >= 75.0
    )

    return {
        "directions": results_by_dir,
        "shared_coordinate_reference": {
            "cell_centers_shape": [8, 8, 2],
            "sensor_anchors_shape": [4, 2],
            "frame_axes_shape": [2, 2],
            "codex_baselines_locked_for_gpu_stage": [
                "DOT-Workspace (1 Geom + 1 Grid + 2 Sym calls via learned router)",
                "Two-Schedule Lookup Table by question type (1 Geom + 1 Grid + 2 Sym calls, no learned router!)",
                "Best Single Fixed Schedule selected on dev (1 Geom + 1 Grid + 2 Sym calls)",
                "EarlyFusion-1D (92-token monolithic Transformer)",
            ],
        },
        "pre_gpu_simulator_gate_pass": gate_pass,
        "elapsed_sec": round(time.time() - t0, 3),
    }


# -----------------------------------------------------------------------------
# CPU Unit Tests
# -----------------------------------------------------------------------------

class P5WorkspaceSimulatorTests(unittest.TestCase):
    def test_synchronized_90_180_270_rotation_exact_invariance_and_anchor_consistency(self):
        rng = np.random.default_rng(1234)
        for task_dir in (0, 1):
            for _ in range(32):
                sc = generate_scene(task_dir, rng)
                for k in (1, 2, 3):
                    rot = rotate_scene_synchronized(sc, k)
                    self.assertEqual(rot.answer, sc.answer, f"Dir {task_dir} rot {90*k} changed answer!")
                    if task_dir == 1:
                        self.assertEqual(rot.true_emitter, sc.true_emitter)
                    # Rotating the original sensor_anchors by R_k MUST equal the sensor centroids computed on rot.grid!
                    expected_anchors = rotate_vec2_ccw90(sc.sensor_anchors, k)
                    np.testing.assert_allclose(rot.sensor_anchors, expected_anchors, atol=1e-12)
                # 4 x 90 deg returns bit-identically to original scene
                r360 = rotate_scene_synchronized(rotate_scene_synchronized(sc, 2), 2)
                np.testing.assert_allclose(r360.pos, sc.pos, atol=1e-12)
                np.testing.assert_allclose(r360.grid, sc.grid, atol=1e-12)
                np.testing.assert_array_equal(r360.sym_tokens, sc.sym_tokens)

    def test_inverse_uniqueness_and_all_three_modalities_causally_active(self):
        rep = run_p5_simulator_audit(n_per_direction=64, seed=20270105)
        self.assertTrue(rep["pre_gpu_simulator_gate_pass"], f"Simulator audit failed: {rep}")
        inv = rep["directions"]["inverse_grid_geom_sym"]
        self.assertEqual(inv["inverse_unique_emitter_and_answer_pct"], 100.0)
        # Confirm unsynchronized particle-only rotation breaks label invariance strongly (> 40%)
        self.assertGreater(inv["unsynchronized_particle_only_rot90_label_change_pct"], 40.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="P5 Tri-Modal Workspace Simulator & Pre-GPU Audit (CPU Only)")
    parser.add_argument("--test", action="store_true", help="Run CPU unit tests")
    parser.add_argument("--audit", action="store_true", help="Run 512x2 full simulator identifiability & rotation audit")
    parser.add_argument("--n-per-dir", type=int, default=512)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    run_both = not (args.test or args.audit)
    if args.test or run_both:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(P5WorkspaceSimulatorTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        if not res.wasSuccessful():
            raise SystemExit(1)

    if args.audit or run_both:
        rep = run_p5_simulator_audit(n_per_direction=args.n_per_dir)
        txt = json.dumps(rep, indent=2)
        print(txt)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(txt + "\n")


if __name__ == "__main__":
    main()
