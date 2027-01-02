"""R57/65 & R57/70 — P1'' (`scripts/p1c_phase16.py`): 16 Coupled Continuous Phase-Momentum Oscillators with Lossy Readout.

Implements the continuous-state / lossy-readout successor to `P1'` (`temp/council/R57/57_gemini_p1b_ctrl.md` §3),
updated per `temp/council/R57/67_brief_regrade.md`, `68_codex.md` §4, and independent code review `69_review_p1c.md`:

  1. Continuous Volume-Preserving, Exactly Invertible Oscillator Physics (`p1c_v1_phase16_butterflyA_kuramotoB`):
       - True latent state of each register `i in 0..15` at step `t` is a 2-DoF pair on the 2-torus:
           `(theta_i^(t), omega_i^(t)) in [0, 2*pi) x [-pi, pi)`.
       - Discrete 32-token input (`SEQ_LEN = 32`, `VOCAB_SIZE = 96`, ZERO intermediate/final answers in input):
           * `0..2`  : Stage-A tape slots in `{NOP, OP_A}^3`
           * `3..5`  : Stage-B tape slots in `{NOP, OP_B}^3`
           * `6`     : `TOK_SEP`
           * `7..10` : `Rule_A` 4-tuple `(q_0..q_3) in {1..7}^4` (`2,401` rules, SHA-256 split-isolated as in `P1'`)
           * `11..14`: `Rule_B` 4-tuple `(k_0..k_3) in {1..7}^4` (`2,401` rules, SHA-256 split-isolated as in `P1'`)
           * `15`    : `TOK_SEP`
           * `16..31`: Initial oscillator state tokens `TOK_STATE0 + s_i`, `s_i in {0..63}` (`16` fine phases
                       `theta_i^(0) = 2*pi*((s_i % 16) + 0.5)/16` x `4` initial momenta `omega_i^(0) in {-0.30,-0.10,+0.10,+0.30}`).
       - Lossy Quantized Readout (`MOD_P = 8`):
           * `Coda o Head` ONLY observes/predicts the 8 coarse phase octants:
               `y_i^(t) = Q_8(theta_i^(t)) = floor(8 * (theta_i^(t) mod 2*pi) / (2*pi)) in {0..7}`.
           * Momentum `omega_i^(t)` and sub-45-degree fine phase are erased by `Q_8`, AND Specialist B's 64-token input
             vocabulary cannot represent post-3A continuous `(theta^(3A), omega^(3A))`, blocking both hard-argmax and
             soft-logit `Decode -> Re-encode` at the `3A -> 3B` seam (`Oracle <= 1% EM << 15-25%`).
           * Primary `cal` / `test` filter final targets within `2.5 deg` of an octant boundary; unfiltered (`margin=0`)
             `composed test` Paired EM is also recorded as a secondary diagnostic (`69_review_p1c.md` M4).
       - Two exact volume-preserving, closed-form invertible diffeomorphisms (`det J = 1`, 100% non-commuting, M1):
           * `step_A` (Volume-Preserving Butterfly `XOR-8` Pair Coupling + 4-bit Shuffle-Exchange Routing):
               `dw_i = 0.22 * (sin(theta_{i+8} - alpha_h) - sin(theta_i + alpha_h))`, `h = i // 2`,
               `omega'_i = wrap(omega_i + dw_i)`, `omega'_{i+8} = wrap(omega_{i+8} - dw_i)`,
               `theta'_k = (theta_k + omega'_k) mod 2*pi`, followed by Shuffle-Exchange `d <- ((d >> 1) | ((d & 1) << 3))`.
           * `step_B` (Volume-Preserving 4-Quadrant Kuramoto-Chirikov Ring Coupling + Cyclic `+1` Shift):
               `dw_{2j} = 0.26 * sin(theta_{(2j-1) mod 16} - beta_h) + 0.20 * cos(theta_{2j} - beta_h)`, `h = j // 2`,
               `omega'_{2j} = wrap(omega_{2j} + dw_{2j})`, `omega'_{2j+1} = omega_{2j+1}`,
               `theta'_k = (theta_k + omega'_k + 0.18) mod 2*pi`, followed by cyclic `+1` shift on `(theta', omega')`.

  2. Arms, Single-Run `cal+test` Healing, Hard + Soft `Decode -> Re-encode`, Per-Seed & Multi-Seed `--aggregate`:
       - Supports `dot_elastic`, `dot_tin_only`, `dot_tout_only`, `chen_scalar`, `dense_inject`, `dense_norm`,
         `dense_jitter`, `dense_fixed`, `looped_1core`, `joint_oracle_d6` (`12k + 2x5k` streaming protocol).
       - Built-in `--heal-fixed` (scores `1,024` `cal` pairs + `1,024` `test` pairs + `1,024` unfiltered `margin=0`
         `test` pairs in ONE run, M4/M5), `--decode-reencode` (sweeps 4-LR grid selected on `cal` for `SoftLogitMLPBridge`
         with `log_softmax` input + direct `logits_A -> (cos theta, sin theta, omega) -> exact 3B simulator` probe,
         S5/M2/M10), `--compare-heal` (`SEED_CI_GT_0 / SEED_CI_LT_0 / SEED_CI_CONTAINS_0`, S1/S2/S3/M3/M6), and
         `--aggregate` across seeds (S2/M7).
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import glob
import hashlib
import itertools
import json
import math
import os
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import p1b_reg16 as _P1B  # Reuse untouched building blocks without modifying p1b_reg16.py

torch.set_num_threads(min(6, max(1, os.cpu_count() or 1)))

MOD_P = 8
N_REG = 16
TAPE_LEN = 6
SEQ_LEN = 32
RULE_A_START = 7
RULE_B_START = 11
REG_START = 16

N_PHASE_BINS = 16
N_OMEGA_BINS = 4
N_INIT_STATES = N_PHASE_BINS * N_OMEGA_BINS  # 64 initial states
VOCAB_SIZE = 96

TOK_PAD = 0
TOK_SEP = 1
TOK_OP_NOP = 2
TOK_OP_A = 3
TOK_OP_B = 4
TOK_KEY0 = 8        # rule keys 1..7 -> tokens 9..15
TOK_STATE0 = 24     # 64 initial (phase_16, omega_4) oscillator states -> tokens 24..87

TWO_PI = 2.0 * math.pi
INIT_OMEGA_LEVELS = np.array([-0.30, -0.10, 0.10, 0.30], dtype=np.float64)
K_A_COUPLE = 0.22
K_B_SIN = 0.26
K_B_COS = 0.20
DRIFT_B = 0.18
EVAL_BOUNDARY_MARGIN_DEG = 2.5

SUBMODE_NAMES = _P1B.SUBMODE_NAMES
VALID_LOCAL_PERMS_4 = _P1B.VALID_LOCAL_PERMS_4
LOCKED_8_PATHS_D6 = _P1B.LOCKED_8_PATHS_D6
WM_COEF_GRID_8 = _P1B.WM_COEF_GRID_8
TA_COEF_GRID_8 = _P1B.TA_COEF_GRID_8
ALL_ARMS = _P1B.ALL_ARMS

RMSNorm = _P1B.RMSNorm
BidirectionalSelfAttention = _P1B.BidirectionalSelfAttention
SwiGLU = _P1B.SwiGLU
RegisterTransformerLayer = _P1B.RegisterTransformerLayer
MacroBlock = _P1B.MacroBlock
IdentityInitSeamLinear = _P1B.IdentityInitSeamLinear

sample_elastic_path = _P1B.sample_elastic_path
build_locked_64_ab_candidates = _P1B.build_locked_64_ab_candidates
build_locked_64_single_model_candidates = _P1B.build_locked_64_single_model_candidates
build_optimizer = _P1B.build_optimizer
compute_dense_and_intermediate_loss = _P1B.compute_dense_and_intermediate_loss
summarize_metrics = _P1B.summarize_metrics

_SHUFFLE_SRC_FOR_DEST = np.array([((d >> 1) | ((d & 1) << 3)) for d in range(16)], dtype=np.int64)
_INV_SHUFFLE = np.argsort(_SHUFFLE_SRC_FOR_DEST)


# -----------------------------------------------------------------------------
# 1. Exact Volume-Preserving, Invertible Continuous Phase-Momentum Dynamics
# -----------------------------------------------------------------------------

def wrap_pi(w: np.ndarray) -> np.ndarray:
    """Wrap angular momentum into `[-pi, pi)` on the `2*pi`-periodic torus."""
    return np.mod(w + math.pi, TWO_PI) - math.pi


def quantize_octant(theta: np.ndarray) -> np.ndarray:
    """Lossy readout `Q_8(theta) in {0..7}` erasing conjugate momentum `omega` and sub-45-degree fine phase."""
    return (np.floor(8.0 * np.mod(theta, TWO_PI) / TWO_PI).astype(np.int64)) % MOD_P


def min_octant_boundary_dist_deg(theta: np.ndarray) -> np.ndarray:
    """Minimum angular distance (in degrees, across all 16 oscillators) to the nearest 45-degree octant boundary."""
    deg_in_oct = (np.mod(theta, TWO_PI) * (180.0 / math.pi)) % 45.0
    dist = np.minimum(deg_in_oct, 45.0 - deg_in_oct)
    return dist.min(axis=-1)


def decode_state_tokens_to_phase_omega(s_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Decode `s_idx in {0..63}` -> `(theta_0 in [0, 2*pi), omega_0 in {-0.30, -0.10, +0.10, +0.30})`."""
    phase_bin = s_idx % N_PHASE_BINS
    omega_bin = (s_idx // N_PHASE_BINS) % N_OMEGA_BINS
    theta = TWO_PI * (phase_bin.astype(np.float64) + 0.5) / float(N_PHASE_BINS)
    omega = INIT_OMEGA_LEVELS[omega_bin]
    return theta, omega


def encode_phase_omega_to_nearest_state_token(theta: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Map continuous `(theta, omega)` to the nearest valid discrete input token index `s_idx in {0..63}`."""
    th_centers = TWO_PI * (np.arange(N_PHASE_BINS, dtype=np.float64) + 0.5) / float(N_PHASE_BINS)  # (16,)
    # Circular distance on S^1
    diff_th = np.abs(wrap_pi(theta[..., None] - th_centers))  # (..., 16)
    best_p = np.argmin(diff_th, axis=-1)
    diff_om = np.abs(omega[..., None] - INIT_OMEGA_LEVELS)     # (..., 4)
    best_w = np.argmin(diff_om, axis=-1)
    return (best_w * N_PHASE_BINS + best_p).astype(np.int64)


def apply_step_a_batch(theta: np.ndarray, omega: np.ndarray, rule_a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Volume-preserving, exactly invertible Butterfly `XOR-8` Pair Coupling + 4-bit Shuffle-Exchange (`det J = 1`)."""
    alpha = np.repeat(TWO_PI * rule_a.astype(np.float64) / 7.0, 2, axis=1)  # (N, 8)
    dw = K_A_COUPLE * (np.sin(theta[:, 8:16] - alpha) - np.sin(theta[:, 0:8] + alpha))
    om_u = np.empty_like(omega)
    om_u[:, 0:8] = wrap_pi(omega[:, 0:8] + dw)
    om_u[:, 8:16] = wrap_pi(omega[:, 8:16] - dw)
    th_u = np.mod(theta + om_u, TWO_PI)
    return th_u[:, _SHUFFLE_SRC_FOR_DEST], om_u[:, _SHUFFLE_SRC_FOR_DEST]


def invert_step_a_batch(theta_next: np.ndarray, omega_next: np.ndarray, rule_a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact closed-form inverse of `apply_step_a_batch` (`< 1e-12` reconstruction error)."""
    th_u = theta_next[:, _INV_SHUFFLE]
    om_u = omega_next[:, _INV_SHUFFLE]
    theta_prev = np.mod(th_u - om_u, TWO_PI)
    alpha = np.repeat(TWO_PI * rule_a.astype(np.float64) / 7.0, 2, axis=1)
    dw = K_A_COUPLE * (np.sin(theta_prev[:, 8:16] - alpha) - np.sin(theta_prev[:, 0:8] + alpha))
    omega_prev = np.empty_like(om_u)
    omega_prev[:, 0:8] = wrap_pi(om_u[:, 0:8] - dw)
    omega_prev[:, 8:16] = wrap_pi(om_u[:, 8:16] + dw)
    return theta_prev, omega_prev


def apply_step_b_batch(theta: np.ndarray, omega: np.ndarray, rule_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Volume-preserving, exactly invertible 4-Quadrant Kuramoto-Chirikov Ring Coupling + Cyclic `+1` Shift (`det J = 1`)."""
    beta = np.repeat(TWO_PI * rule_b.astype(np.float64) / 7.0, 2, axis=1)  # (N, 8)
    odd_left = np.roll(theta[:, 1::2], 1, axis=1)
    even_cur = theta[:, 0::2]
    dw_b = K_B_SIN * np.sin(odd_left - beta) + K_B_COS * np.cos(even_cur - beta)
    om_u = omega.copy()
    om_u[:, 0::2] = wrap_pi(om_u[:, 0::2] + dw_b)
    th_u = np.mod(theta + om_u + DRIFT_B, TWO_PI)
    return np.roll(th_u, 1, axis=1), np.roll(om_u, 1, axis=1)


def invert_step_b_batch(theta_next: np.ndarray, omega_next: np.ndarray, rule_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact closed-form inverse of `apply_step_b_batch` (`< 1e-12` reconstruction error)."""
    th_u = np.roll(theta_next, -1, axis=1)
    om_u = np.roll(omega_next, -1, axis=1)
    theta_prev = np.mod(th_u - om_u - DRIFT_B, TWO_PI)
    beta = np.repeat(TWO_PI * rule_b.astype(np.float64) / 7.0, 2, axis=1)
    odd_left = np.roll(theta_prev[:, 1::2], 1, axis=1)
    even_cur = theta_prev[:, 0::2]
    dw_b = K_B_SIN * np.sin(odd_left - beta) + K_B_COS * np.cos(even_cur - beta)
    omega_prev = om_u.copy()
    omega_prev[:, 0::2] = wrap_pi(om_u[:, 0::2] - dw_b)
    return theta_prev, omega_prev


def execute_tape_phase16(
    s0: np.ndarray,
    tape_ops: Sequence[int],
    rule_a: Sequence[int],
    rule_b: Sequence[int],
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray, np.ndarray]:
    th, om = decode_state_tokens_to_phase_omega(s0[None, :])
    ra = np.asarray(rule_a, dtype=np.int64)[None, :]
    rb = np.asarray(rule_b, dtype=np.int64)[None, :]
    traj: List[np.ndarray] = []
    for op in tape_ops:
        if op == TOK_OP_A:
            th, om = apply_step_a_batch(th, om, ra)
            traj.append(quantize_octant(th)[0].copy())
        elif op == TOK_OP_B:
            th, om = apply_step_b_batch(th, om, rb)
            traj.append(quantize_octant(th)[0].copy())
        elif op == TOK_OP_NOP:
            continue
        else:
            raise ValueError(f"Unknown tape op: {op}")
    if not traj:
        traj.append(quantize_octant(th)[0].copy())
    return quantize_octant(th)[0], traj, th[0], om[0]


# -----------------------------------------------------------------------------
# 2. Split-Isolated Rule Tables, Vectorized Streaming & Simulator Oracle Checks
# -----------------------------------------------------------------------------

_RULE_A_TABLES: Dict[str, np.ndarray] = _P1B._build_disjoint_rule_tables("p1b_v2_rule_a")
_RULE_B_TABLES: Dict[str, np.ndarray] = _P1B._build_disjoint_rule_tables("p1b_v2_rule_b")


def _vectorized_pack_phase16(
    ops_mat: np.ndarray,
    ra_mat: np.ndarray,
    rb_mat: np.ndarray,
    s0_mat: np.ndarray,
    submodes: np.ndarray,
    record_after_3a: bool = False,
) -> Dict[str, np.ndarray]:
    n = ops_mat.shape[0]
    tokens = np.zeros((n, SEQ_LEN), dtype=np.int64)
    tokens[:, 0:6] = ops_mat
    tokens[:, 6] = TOK_SEP
    tokens[:, RULE_A_START : RULE_A_START + 4] = TOK_KEY0 + ra_mat
    tokens[:, RULE_B_START : RULE_B_START + 4] = TOK_KEY0 + rb_mat
    tokens[:, 15] = TOK_SEP
    tokens[:, REG_START : REG_START + N_REG] = TOK_STATE0 + (s0_mat % N_INIT_STATES)

    th, om = decode_state_tokens_to_phase_omega(s0_mat)
    q0 = quantize_octant(th)
    step_targets = np.repeat(q0[:, None, :], 6, axis=1)
    active_cnt = np.zeros(n, dtype=np.int64)
    th_after_a = None
    om_after_a = None

    for col in range(6):
        op_col = ops_mat[:, col]
        m_a = op_col == TOK_OP_A
        m_b = op_col == TOK_OP_B
        if np.any(m_a):
            th[m_a], om[m_a] = apply_step_a_batch(th[m_a], om[m_a], ra_mat[m_a])
        if np.any(m_b):
            th[m_b], om[m_b] = apply_step_b_batch(th[m_b], om[m_b], rb_mat[m_b])
        m_act = m_a | m_b
        if np.any(m_act):
            act_rows = np.flatnonzero(m_act)
            slots = active_cnt[act_rows]
            q_act = quantize_octant(th[act_rows])
            for r_i, sl, qr in zip(act_rows, slots, q_act):
                step_targets[r_i, sl:, :] = qr
            active_cnt[act_rows] += 1
        if record_after_3a and col == 2:
            th_after_a = th.copy()
            om_after_a = om.copy()

    out = {
        "tokens": tokens,
        "target_final": quantize_octant(th),
        "step_targets": step_targets,
        "n_active_steps": active_cnt,
        "submode": submodes.astype(np.int64),
        "theta_final": th,
        "omega_final": om,
    }
    if record_after_3a and th_after_a is not None and om_after_a is not None:
        out["theta_after_3a"] = th_after_a
        out["omega_after_3a"] = om_after_a
    return out


def _draw_raw_ops_and_submodes(
    mode: str,
    n_items: int,
    rng: np.random.Generator,
    pure_3step_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    ops = np.full((n_items, 6), TOK_OP_NOP, dtype=np.int64)
    submodes = np.zeros(n_items, dtype=np.int64)
    if mode == "pretrain":
        u = rng.random(n_items)
        for i in range(n_items):
            if u[i] < 0.20:
                submodes[i] = 0
            elif u[i] < 0.45:
                ops[i, int(rng.integers(0, 3))] = TOK_OP_A
                submodes[i] = 1
            elif u[i] < 0.70:
                ops[i, 3 + int(rng.integers(0, 3))] = TOK_OP_B
                submodes[i] = 2
            else:
                ops[i, int(rng.integers(0, 3))] = TOK_OP_A
                ops[i, 3 + int(rng.integers(0, 3))] = TOK_OP_B
                submodes[i] = 3
    elif mode == "skill_a":
        u = rng.random(n_items)
        for i in range(n_items):
            if pure_3step_only or u[i] < 0.85:
                ops[i, 0:3] = TOK_OP_A
                submodes[i] = 5
            elif u[i] < 0.93:
                c = rng.choice(3, size=2, replace=False)
                ops[i, c] = TOK_OP_A
                submodes[i] = 4
            else:
                ops[i, int(rng.integers(0, 3))] = TOK_OP_A
                submodes[i] = 1
    elif mode == "skill_b":
        u = rng.random(n_items)
        for i in range(n_items):
            if pure_3step_only or u[i] < 0.85:
                ops[i, 3:6] = TOK_OP_B
                submodes[i] = 7
            elif u[i] < 0.93:
                c = 3 + rng.choice(3, size=2, replace=False)
                ops[i, c] = TOK_OP_B
                submodes[i] = 6
            else:
                ops[i, 3 + int(rng.integers(0, 3))] = TOK_OP_B
                submodes[i] = 2
    elif mode == "composed":
        ops[:, 0:3] = TOK_OP_A
        ops[:, 3:6] = TOK_OP_B
        submodes[:] = 8
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return ops, submodes


def sample_p1c_batch(
    mode: str,
    split: str,
    n_items: int,
    rng: np.random.Generator,
    paired_perturbation: bool = False,
    pure_3step_only: bool = False,
    boundary_margin_deg: Optional[float] = None,
    record_after_3a: bool = False,
) -> Dict[str, np.ndarray]:
    """Fast vectorized sampler for online fresh training batches (`boundary_margin_deg = 0.0` on train)
    and boundary-clean deterministic evaluation pairs (`boundary_margin_deg = 2.5` on `cal / test`)."""
    ra_pool = _RULE_A_TABLES[split]
    rb_pool = _RULE_B_TABLES[split]
    marg = (0.0 if split == "train" else EVAL_BOUNDARY_MARGIN_DEG) if boundary_margin_deg is None else float(boundary_margin_deg)

    if not paired_perturbation and marg <= 0.0:
        ra = ra_pool[rng.integers(0, len(ra_pool), size=n_items)]
        rb = rb_pool[rng.integers(0, len(rb_pool), size=n_items)]
        s0 = rng.integers(0, N_INIT_STATES, size=(n_items, N_REG), dtype=np.int64)
        ops, submodes = _draw_raw_ops_and_submodes(mode, n_items, rng, pure_3step_only=pure_3step_only)
        packed = _vectorized_pack_phase16(ops, ra, rb, s0, submodes, record_after_3a=record_after_3a)
        if not record_after_3a:
            packed.pop("theta_final", None)
            packed.pop("omega_final", None)
        return packed

    # Vectorized rejection sampling for evaluation sets (or filtered single samples)
    acc_chunks: Dict[str, List[np.ndarray]] = {}
    collected_items = 0
    chunk_sz = max(512, min(4096, n_items * (16 if paired_perturbation else 8)))

    while collected_items < n_items:
        ra = ra_pool[rng.integers(0, len(ra_pool), size=chunk_sz)]
        rb = rb_pool[rng.integers(0, len(rb_pool), size=chunk_sz)]
        s0 = rng.integers(0, N_INIT_STATES, size=(chunk_sz, N_REG), dtype=np.int64)
        ops, submodes = _draw_raw_ops_and_submodes(mode, chunk_sz, rng, pure_3step_only=pure_3step_only)

        if not paired_perturbation:
            pk = _vectorized_pack_phase16(ops, ra, rb, s0, submodes, record_after_3a=record_after_3a)
            ok = min_octant_boundary_dist_deg(pk["theta_final"]) >= marg if marg > 0.0 else np.ones(chunk_sz, dtype=bool)
            idx = np.flatnonzero(ok)
            if len(idx) == 0:
                continue
            take = idx[: (n_items - collected_items)]
            for k, v in pk.items():
                if not record_after_3a and k in ("theta_final", "omega_final"):
                    continue
                acc_chunks.setdefault(k, []).append(v[take])
            collected_items += len(take)
        else:
            # Perturb 1 random oscillator's initial phase by +pi (+8 mod 16 fine bins) + flip momentum sign
            s_pert = s0.copy()
            j_pos = rng.integers(0, N_REG, size=chunk_sz)
            rows_i = np.arange(chunk_sz)
            p_bin = (s_pert[rows_i, j_pos] % N_PHASE_BINS + 8) % N_PHASE_BINS
            w_bin = (N_OMEGA_BINS - 1) - (s_pert[rows_i, j_pos] // N_PHASE_BINS)
            s_pert[rows_i, j_pos] = w_bin * N_PHASE_BINS + p_bin

            pk_b = _vectorized_pack_phase16(ops, ra, rb, s0, submodes, record_after_3a=record_after_3a)
            pk_p = _vectorized_pack_phase16(ops, ra, rb, s_pert, submodes, record_after_3a=record_after_3a)
            diff_ans = np.any(pk_b["target_final"] != pk_p["target_final"], axis=1)
            if marg > 0.0:
                ok_m = (min_octant_boundary_dist_deg(pk_b["theta_final"]) >= marg) & (
                    min_octant_boundary_dist_deg(pk_p["theta_final"]) >= marg
                )
            else:
                ok_m = np.ones(chunk_sz, dtype=bool)
            idx = np.flatnonzero(diff_ans & ok_m)
            if len(idx) == 0:
                continue
            take = idx[: (n_items - collected_items)]
            m_take = len(take)
            for k in pk_b:
                if not record_after_3a and k in ("theta_final", "omega_final"):
                    continue
                vb, vp = pk_b[k][take], pk_p[k][take]
                inter = np.empty((2 * m_take, *vb.shape[1:]), dtype=vb.dtype)
                inter[0::2] = vb
                inter[1::2] = vp
                acc_chunks.setdefault(k, []).append(inter)
            collected_items += m_take

    return {k: np.concatenate(vs, axis=0) for k, vs in acc_chunks.items()}


def generate_p1c_dataset(
    mode: str,
    split: str,
    n_items: int,
    seed: int,
    paired_perturbation: bool = False,
    pure_3step_only: bool = False,
    record_after_3a: bool = False,
    boundary_margin_deg: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    return sample_p1c_batch(
        mode=mode,
        split=split,
        n_items=n_items,
        rng=np.random.default_rng(seed),
        paired_perturbation=paired_perturbation,
        pure_3step_only=pure_3step_only,
        boundary_margin_deg=boundary_margin_deg,
        record_after_3a=record_after_3a,
    )


# Drop-in aliases so `scripts/p1b_heal_fixed.py`-style callers work seamlessly
sample_p1b_batch = sample_p1c_batch
generate_p1b_dataset = generate_p1c_dataset


def fit_empirical_bayes_boundary_posterior(seed: int = 20270501, n_fit: int = 16000) -> Dict[str, np.ndarray]:
    """Fit empirical Bayes posterior `E[(theta^(3A), omega^(3A)) | Q_8(theta^(3A)) = q, slot = i]` AND fine
    64-bin `E[omega^(3A) | Q_64(theta^(3A)) = b, slot = i]` on `train` split for hard & soft `Decode -> Re-encode`."""
    rng = np.random.default_rng(seed)
    ds = sample_p1c_batch(
        "composed", "train", n_fit, rng, paired_perturbation=False, boundary_margin_deg=0.0, record_after_3a=True
    )
    th_3a = ds["theta_after_3a"]  # (N, 16)
    om_3a = ds["omega_after_3a"]  # (N, 16)
    q8_3a = quantize_octant(th_3a)

    post_th_q8 = np.zeros((N_REG, MOD_P), dtype=np.float64)
    post_om_q8 = np.zeros((N_REG, MOD_P), dtype=np.float64)
    for i in range(N_REG):
        for q in range(MOD_P):
            m = q8_3a[:, i] == q
            if np.any(m):
                post_th_q8[i, q] = math.atan2(float(np.sin(th_3a[m, i]).mean()), float(np.cos(th_3a[m, i]).mean())) % TWO_PI
                post_om_q8[i, q] = float(om_3a[m, i].mean())
            else:
                post_th_q8[i, q] = TWO_PI * (q + 0.5) / float(MOD_P)
                post_om_q8[i, q] = 0.0

    q64_3a = (np.floor(64.0 * np.mod(th_3a, TWO_PI) / TWO_PI).astype(np.int64)) % 64
    post_om_q64 = np.zeros((N_REG, 64), dtype=np.float64)
    for i in range(N_REG):
        for b in range(64):
            m = q64_3a[:, i] == b
            post_om_q64[i, b] = float(om_3a[m, i].mean()) if np.any(m) else 0.0

    return {
        "post_theta_given_q8": post_th_q8,
        "post_omega_given_q8": post_om_q8,
        "post_omega_given_q64": post_om_q64,
    }


def evaluate_simulator_decode_reencode_ceilings(
    n_test_pairs: int = 1024,
    data_seed: int = 20270101,
) -> Dict:
    """CPU Simulator Check (Requirement 1 + `69_review_p1c.md` M1/M2):
    Verify determinism, closed-form volume-preserving invertibility, split disjointness, 100% non-commutativity, and
    measure 7 Oracle `Decode -> Re-encode` ceilings at the `3A -> 3B` boundary (isolating omega erasure, sub-octant
    phase erasure, AND Specialist B's 64-token input vocabulary bottleneck)."""
    t0 = time.time()
    post = fit_empirical_bayes_boundary_posterior(seed=data_seed + 77, n_fit=16000)
    ds_test = generate_p1c_dataset(
        "composed", "test", n_test_pairs, seed=data_seed + 8, paired_perturbation=True, record_after_3a=True
    )
    toks = ds_test["tokens"]
    rb = toks[:, RULE_B_START : RULE_B_START + 4] - TOK_KEY0
    y_true = ds_test["target_final"]          # (2*M, 16)
    th_3a = ds_test["theta_after_3a"]         # (2*M, 16)
    om_3a = ds_test["omega_after_3a"]         # (2*M, 16)
    q8_3a = quantize_octant(th_3a)

    def _score_sim_3b(th_init: np.ndarray, om_init: np.ndarray) -> Dict[str, float]:
        th_c, om_c = th_init.copy(), om_init.copy()
        for _ in range(3):
            th_c, om_c = apply_step_b_batch(th_c, om_c, rb)
        y_pred = quantize_octant(th_c)
        reg_ok = y_pred == y_true
        board_ok = np.all(reg_ok, axis=1)
        pair_ok = board_ok[0::2] & board_ok[1::2]
        return {
            "per_reg_acc_pct": round(100.0 * float(reg_ok.mean()), 2),
            "single_em": round(100.0 * float(board_ok.mean()), 2),
            "paired_em": round(100.0 * float(pair_ok.mean()), 2),
        }

    # Sanity check: exact (th_3a, om_3a) reproduces y_true to 100.00%!
    exact_full = _score_sim_3b(th_3a, om_3a)
    assert exact_full["single_em"] == 100.0, f"Exact continuous state check failed: {exact_full}"

    # 1) Oracle Q8(theta^(3A)) + octant center + omega = 0
    th_w0 = TWO_PI * (q8_3a.astype(np.float64) + 0.5) / float(MOD_P)
    om_w0 = np.zeros_like(th_w0)
    res_q8_w0 = _score_sim_3b(th_w0, om_w0)

    # 2) Oracle Q8(theta^(3A)) + empirical Bayes posterior E[(theta, omega) | Q8, slot]
    th_post = np.take_along_axis(post["post_theta_given_q8"].T, q8_3a, axis=0)
    om_post = np.take_along_axis(post["post_omega_given_q8"].T, q8_3a, axis=0)
    res_q8_post = _score_sim_3b(th_post, om_post)

    # 3) Oracle Q8(theta^(3A)) -> posterior -> nearest valid discrete 64-state input token s_hat in {0..63}
    s_hat64 = encode_phase_omega_to_nearest_state_token(th_post, om_post)
    th_tok64, om_tok64 = decode_state_tokens_to_phase_omega(s_hat64)
    res_q8_tok64 = _score_sim_3b(th_tok64, om_tok64)

    # 4) Infinite-precision soft-logit phase ceiling: exact continuous theta^(3A) + omega = 0
    res_exact_th_w0 = _score_sim_3b(th_3a, np.zeros_like(om_3a))

    # 5) Infinite-precision soft-logit phase ceiling: exact continuous theta^(3A) + 64-bin Bayes E[omega | Q_64(theta)]
    q64_3a = (np.floor(64.0 * np.mod(th_3a, TWO_PI) / TWO_PI).astype(np.int64)) % 64
    om_post64 = np.take_along_axis(post["post_omega_given_q64"].T, q64_3a, axis=0)
    res_exact_th_post64 = _score_sim_3b(th_3a, om_post64)

    # 6) M2 row A: Exact continuous (theta^(3A), omega^(3A)) -> nearest of B's 64 input tokens -> exact 3B simulator
    s_exact_tok64 = encode_phase_omega_to_nearest_state_token(th_3a, om_3a)
    th_ex64, om_ex64 = decode_state_tokens_to_phase_omega(s_exact_tok64)
    res_exact_state_tok64 = _score_sim_3b(th_ex64, om_ex64)

    # 7) M2 row B: Q8(theta^(3A)) octant center + EXACT continuous omega^(3A) -> exact 3B simulator
    res_q8_center_exact_om = _score_sim_3b(th_w0, om_3a)

    # Check volume-preserving closed-form invertibility & non-commutativity
    rng = np.random.default_rng(42)
    ra_s = _RULE_A_TABLES["test"][rng.integers(0, len(_RULE_A_TABLES["test"]), size=256)]
    rb_s = _RULE_B_TABLES["test"][rng.integers(0, len(_RULE_B_TABLES["test"]), size=256)]
    s0_s = rng.integers(0, N_INIT_STATES, size=(256, N_REG))
    th0_s, om0_s = decode_state_tokens_to_phase_omega(s0_s)
    tha1, oma1 = apply_step_a_batch(th0_s, om0_s, ra_s)
    tha0_rec, oma0_rec = invert_step_a_batch(tha1, oma1, ra_s)
    err_inv_a = float(max(np.abs(wrap_pi(tha0_rec - th0_s)).max(), np.abs(wrap_pi(oma0_rec - om0_s)).max()))

    thb1, omb1 = apply_step_b_batch(th0_s, om0_s, rb_s)
    thb0_rec, omb0_rec = invert_step_b_batch(thb1, omb1, rb_s)
    err_inv_b = float(max(np.abs(wrap_pi(thb0_rec - th0_s)).max(), np.abs(wrap_pi(omb0_rec - om0_s)).max()))

    # 3A->3B vs 3B->3A non-commutativity
    th_ab, om_ab = th0_s.copy(), om0_s.copy()
    for _ in range(3):
        th_ab, om_ab = apply_step_a_batch(th_ab, om_ab, ra_s)
    for _ in range(3):
        th_ab, om_ab = apply_step_b_batch(th_ab, om_ab, rb_s)
    th_ba, om_ba = th0_s.copy(), om0_s.copy()
    for _ in range(3):
        th_ba, om_ba = apply_step_b_batch(th_ba, om_ba, rb_s)
    for _ in range(3):
        th_ba, om_ba = apply_step_a_batch(th_ba, om_ba, ra_s)
    non_comm_pct = round(100.0 * float(np.any(quantize_octant(th_ab) != quantize_octant(th_ba), axis=1).mean()), 2)

    all_oracle_ems = [
        res_q8_w0["single_em"],
        res_q8_post["single_em"],
        res_q8_tok64["single_em"],
        res_exact_th_w0["single_em"],
        res_exact_th_post64["single_em"],
        res_exact_state_tok64["single_em"],
        res_q8_center_exact_om["single_em"],
    ]
    return {
        "task_version": "p1c_v1_phase16_butterflyA_kuramotoB",
        "elapsed_sec": round(time.time() - t0, 2),
        "n_test_pairs": int(n_test_pairs),
        "eval_boundary_margin_deg": EVAL_BOUNDARY_MARGIN_DEG,
        "rule_split_counts": {
            "rule_a": {k: int(len(v)) for k, v in _RULE_A_TABLES.items()},
            "rule_b": {k: int(len(v)) for k, v in _RULE_B_TABLES.items()},
        },
        "volume_preserving_inverse_max_err_rad": {"step_A": err_inv_a, "step_B": err_inv_b},
        "non_commutativity_3A3B_vs_3B3A_pct": non_comm_pct,
        "exact_continuous_latent_3A_to_3B_sanity": exact_full,
        "oracle_decode_reencode_ceilings": {
            "oracle_q8_omega0": res_q8_w0,
            "oracle_q8_posterior_mean": res_q8_post,
            "oracle_q8_posterior_reencode_token64": res_q8_tok64,
            "oracle_exact_continuous_theta_omega0": res_exact_th_w0,
            "oracle_exact_continuous_theta_posterior64_omega": res_exact_th_post64,
            "oracle_exact_theta_omega_reencode_token64": res_exact_state_tok64,
            "oracle_q8_center_exact_omega": res_q8_center_exact_om,
        },
        "max_oracle_decode_reencode_single_em": max(all_oracle_ems),
        "passes_oracle_decode_reencode_le_15pct_gate": bool(max(all_oracle_ems) <= 15.0),
    }


def evaluate_trivial_heuristics_on_dataset(ds: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    toks = ds["tokens"]
    targ = ds["target_final"]
    s0 = toks[:, REG_START : REG_START + N_REG] - TOK_STATE0
    th0, om0 = decode_state_tokens_to_phase_omega(s0)
    q0 = quantize_octant(th0)

    c_copy = q0 == targ
    c_shuf = q0[:, _SHUFFLE_SRC_FOR_DEST] == targ
    c_shift = np.roll(q0, 1, axis=1) == targ

    # Uncoupled drift + wire permutation without nonlinear key kicks
    ops = toks[:, 0:6]
    th_u, om_u = th0.copy(), om0.copy()
    for col in range(6):
        ma = ops[:, col] == TOK_OP_A
        mb = ops[:, col] == TOK_OP_B
        if np.any(ma):
            th_u[ma] = np.mod(th_u[ma] + om_u[ma], TWO_PI)[:, _SHUFFLE_SRC_FOR_DEST]
            om_u[ma] = om_u[ma][:, _SHUFFLE_SRC_FOR_DEST]
        if np.any(mb):
            th_u[mb] = np.roll(np.mod(th_u[mb] + om_u[mb] + DRIFT_B, TWO_PI), 1, axis=1)
            om_u[mb] = np.roll(om_u[mb], 1, axis=1)
    c_uncoupled = quantize_octant(th_u) == targ

    out = {}
    for name, mat in (
        ("copy_q0", c_copy),
        ("shuffle_q0_1step", c_shuf),
        ("shift_q0_1step", c_shift),
        ("tape_aware_uncoupled_free_drift", c_uncoupled),
    ):
        out[name] = {
            "per_reg_acc_pct": round(100.0 * float(mat.mean()), 2),
            "single_em": round(100.0 * float(np.all(mat, axis=1).mean()), 2),
        }
    return out


# -----------------------------------------------------------------------------
# 3. Geometric-Coordinate Token Embedding & Matched Elastic Backbones
# -----------------------------------------------------------------------------

@dataclass
class Reg16Config:
    arm: str = "dot_elastic"
    d: int = 256
    heads: int = 8
    head_dim: int = 32
    ff: int = 768
    n_macro: int = 4
    layers_per_macro: int = 2
    vocab: int = VOCAB_SIZE
    seq_len: int = SEQ_LEN


def build_state_geom_features_from_phase_omega(theta: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """Map continuous `(theta, omega)` tensors of shape `(..., 16)` to the 8D physical state feature vector."""
    om_scaled = omega / 0.30
    return torch.stack(
        [
            torch.cos(theta),
            torch.sin(theta),
            torch.cos(2.0 * theta),
            torch.sin(2.0 * theta),
            torch.cos(omega),
            torch.sin(omega),
            om_scaled,
            om_scaled * om_scaled,
        ],
        dim=-1,
    )


class GeomTokenEmbedding(nn.Module):
    """Shared frozen shell embedding combining discrete token table + deterministic physical `(cos, sin, omega)`
    basis projection so continuous circular topology is represented cleanly across all arms AND soft-logit
    `Decode -> Re-encode` can inject continuous `8D` state features directly into Specialist B without quantization."""

    def __init__(self, vocab: int, d: int):
        super().__init__()
        self.vocab = vocab
        self.d = d
        self.disc = nn.Embedding(vocab, d)
        self.proj = nn.Linear(12, d, bias=False)

        feats = torch.zeros(vocab, 12, dtype=torch.float32)
        for k in range(1, 8):
            a = TWO_PI * float(k) / 7.0
            feats[TOK_KEY0 + k, 0:4] = torch.tensor(
                [math.cos(a), math.sin(a), math.cos(2.0 * a), math.sin(2.0 * a)], dtype=torch.float32
            )
        for s in range(N_INIT_STATES):
            th_s = TWO_PI * ((s % N_PHASE_BINS) + 0.5) / float(N_PHASE_BINS)
            om_s = float(INIT_OMEGA_LEVELS[s // N_PHASE_BINS])
            om_sc = om_s / 0.30
            feats[TOK_STATE0 + s, 4:12] = torch.tensor(
                [
                    math.cos(th_s),
                    math.sin(th_s),
                    math.cos(2.0 * th_s),
                    math.sin(2.0 * th_s),
                    math.cos(om_s),
                    math.sin(om_s),
                    om_sc,
                    om_sc * om_sc,
                ],
                dtype=torch.float32,
            )
        self.register_buffer("feats", feats)

    def init_weights(self) -> None:
        nn.init.normal_(self.disc.weight, std=0.35 / math.sqrt(self.d))
        nn.init.normal_(self.proj.weight, std=0.35 / math.sqrt(self.d))

    def forward(
        self,
        tokens: torch.Tensor,
        cont_reg_geom8: Optional[torch.Tensor] = None,
        direct_reg_embed_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base = self.disc(tokens) + F.linear(F.embedding(tokens, self.feats), self.proj.weight)
        if cont_reg_geom8 is not None:
            # Continuous soft-decode injection on register slots 16..31: combine average state disc baseline + continuous proj
            mean_state_disc = self.disc.weight[TOK_STATE0 : TOK_STATE0 + N_INIT_STATES].mean(dim=0).view(1, 1, self.d)
            pad4 = torch.zeros((*cont_reg_geom8.shape[:-1], 4), dtype=cont_reg_geom8.dtype, device=cont_reg_geom8.device)
            full12 = torch.cat([pad4, cont_reg_geom8], dim=-1)
            reg_vec = mean_state_disc.to(base.dtype) + F.linear(full12.to(self.proj.weight.dtype), self.proj.weight).to(base.dtype)
            base = torch.cat([base[:, :REG_START, :], reg_vec], dim=1)
        if direct_reg_embed_override is not None:
            base = torch.cat([base[:, :REG_START, :], direct_reg_embed_override.to(base.dtype)], dim=1)
        return base


class Reg16ElasticBackbone(nn.Module):
    """Matched backbone across `dot_elastic`, `dot_tin_only`, `dot_tout_only`, `chen_scalar`, `dense_inject`,
    `dense_norm`, `dense_jitter`, `dense_fixed`, `looped_1core`, and `joint_oracle_d6` for `P1''`."""

    def __init__(self, cfg: Reg16Config):
        super().__init__()
        if cfg.arm not in ALL_ARMS:
            raise ValueError(f"Unknown arm: {cfg.arm}")
        self.cfg = cfg
        self.has_t_in = cfg.arm in ("dot_elastic", "dot_tin_only", "looped_1core")
        self.has_t_out = cfg.arm in ("dot_elastic", "dot_tout_only", "looped_1core")
        self.has_translators = self.has_t_in or self.has_t_out
        self.is_chen_scalar = cfg.arm == "chen_scalar"
        if cfg.arm == "looped_1core":
            n_stored = 1
        elif cfg.arm == "joint_oracle_d6":
            n_stored = 6
        else:
            n_stored = cfg.n_macro

        self.embed = GeomTokenEmbedding(cfg.vocab, cfg.d)
        self.pos_emb = nn.Parameter(torch.zeros(1, cfg.seq_len, cfg.d))
        self.prelude = RegisterTransformerLayer(cfg)
        self.macros = nn.ModuleList([MacroBlock(cfg) for _ in range(n_stored)])
        self.coda = RegisterTransformerLayer(cfg)
        self.final_norm = RMSNorm(cfg.d)
        self.head = nn.Linear(cfg.d, MOD_P, bias=False)

        rng_after_shared_build = torch.get_rng_state()
        if self.has_t_in:
            self.norm_e_in = RMSNorm(cfg.d)
            self.w_in_prog = nn.Linear(cfg.d, cfg.d, bias=False)
            self.reg_slot_anchor = nn.Parameter(torch.zeros(1, N_REG, cfg.d))
            self.norm_t_in = RMSNorm(cfg.d)
        elif self.is_chen_scalar:
            self.norm_e_in = RMSNorm(cfg.d)
            self.chen_alpha = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
            self.norm_t_in = RMSNorm(cfg.d)
        if self.has_t_out:
            self.norm_e_out = RMSNorm(cfg.d)
            self.w_out_prog = nn.Linear(cfg.d, cfg.d, bias=False)
            self.reg_slot_out_anchor = nn.Parameter(torch.zeros(1, N_REG, cfg.d))
            self.norm_t_out = RMSNorm(cfg.d)
        torch.set_rng_state(rng_after_shared_build)

        self._init_weights()
        self.tag_no_weight_decay()

    def tag_no_weight_decay(self) -> None:
        self.pos_emb._no_weight_decay = True
        if self.has_t_in:
            self.reg_slot_anchor._no_weight_decay = True
        if self.is_chen_scalar:
            self.chen_alpha._no_weight_decay = True
        if self.has_t_out:
            self.reg_slot_out_anchor._no_weight_decay = True

    def _init_weights(self) -> None:
        self.embed.init_weights()
        for root in (self.prelude, self.macros, self.coda, self.head):
            for m in root.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=1.0 / math.sqrt(m.in_features))
        nn.init.normal_(self.pos_emb, std=0.70)
        n_tot_layers = 2 + len(self.macros) * self.cfg.layers_per_macro
        res_scale = 1.0 / math.sqrt(2.0 * n_tot_layers)
        for blk in [self.prelude, self.coda] + [l for mb in self.macros for l in mb.layers]:
            blk.attn.o_proj.weight.data.mul_(res_scale)
            blk.mlp.down_proj.weight.data.mul_(res_scale)

        rng_snap = torch.get_rng_state()
        if self.has_t_in:
            nn.init.zeros_(self.w_in_prog.weight)
            nn.init.zeros_(self.reg_slot_anchor)
        if self.is_chen_scalar:
            nn.init.constant_(self.chen_alpha, 0.25)
        if self.has_t_out:
            nn.init.zeros_(self.w_out_prog.weight)
            nn.init.zeros_(self.reg_slot_out_anchor)
        torch.set_rng_state(rng_snap)

    @staticmethod
    def _unit_rms(x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        return (x.float() * rms).to(x.dtype)

    def freeze_outer_shell_for_finetune(self) -> None:
        self.tag_no_weight_decay()
        for p in self.parameters():
            p.requires_grad_(False)
        for p in self.macros.parameters():
            p.requires_grad_(True)

    def _readout_registers(self, q_full: torch.Tensor) -> torch.Tensor:
        out = self.final_norm(self.coda(q_full))
        return self.head(out[:, REG_START:, :])

    def forward_blocks(
        self,
        tokens: torch.Tensor,
        block_sequence: Sequence[MacroBlock],
        return_intermediate_logits: bool = False,
        seam_proj: Optional[nn.Module] = None,
        seam_after_idx: int = 2,
        cont_reg_geom8: Optional[torch.Tensor] = None,
        direct_reg_embed_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        b = tokens.shape[0]
        emb = self.embed(
            tokens,
            cont_reg_geom8=cont_reg_geom8,
            direct_reg_embed_override=direct_reg_embed_override,
        )
        x = emb * math.sqrt(self.cfg.d) + self.pos_emb.to(torch.float32)
        e = self.prelude(x)

        inter_logits: List[torch.Tensor] = []
        if self.has_translators:
            e_prog = e[:, :REG_START, :]
            a_in = (
                torch.cat(
                    [
                        self.w_in_prog(self.norm_e_in(e_prog)),
                        self.reg_slot_anchor.expand(b, -1, -1).to(e.dtype),
                    ],
                    dim=1,
                )
                if self.has_t_in
                else None
            )
            a_out = (
                torch.cat(
                    [
                        self.w_out_prog(self.norm_e_out(e_prog)),
                        self.reg_slot_out_anchor.expand(b, -1, -1).to(e.dtype),
                    ],
                    dim=1,
                )
                if self.has_t_out
                else None
            )
            h = e
            for blk_idx, blk in enumerate(block_sequence):
                u = self.norm_t_in(h + a_in) if (self.has_t_in and a_in is not None) else self._unit_rms(h)
                h = blk(u)
                if return_intermediate_logits:
                    q_step = self.norm_t_out(h + a_out) if (self.has_t_out and a_out is not None) else self._unit_rms(h)
                    inter_logits.append(self._readout_registers(q_step))
                if seam_proj is not None and blk_idx == seam_after_idx:
                    h = seam_proj(h)
            q = self.norm_t_out(h + a_out) if (self.has_t_out and a_out is not None) else self._unit_rms(h)
        elif self.is_chen_scalar:
            e_prog_n = self.norm_e_in(e[:, :REG_START, :])
            a_chen = torch.cat(
                [
                    self.chen_alpha.to(e.dtype) * e_prog_n,
                    torch.zeros((b, N_REG, self.cfg.d), dtype=e.dtype, device=e.device),
                ],
                dim=1,
            )
            h = e
            for blk_idx, blk in enumerate(block_sequence):
                h = blk(self.norm_t_in(h + a_chen))
                if return_intermediate_logits:
                    inter_logits.append(self._readout_registers(self._unit_rms(h)))
                if seam_proj is not None and blk_idx == seam_after_idx:
                    h = seam_proj(h)
            q = self._unit_rms(h)
        elif self.cfg.arm == "dense_inject":
            e_prog = self._unit_rms(e[:, :REG_START, :])
            a_raw = torch.cat(
                [0.25 * e_prog, torch.zeros((b, N_REG, self.cfg.d), dtype=e.dtype, device=e.device)],
                dim=1,
            )
            h = e
            for blk_idx, blk in enumerate(block_sequence):
                h = blk(self._unit_rms(h + a_raw))
                if return_intermediate_logits:
                    inter_logits.append(self._readout_registers(self._unit_rms(h)))
                if seam_proj is not None and blk_idx == seam_after_idx:
                    h = seam_proj(h)
            q = self._unit_rms(h)
        elif self.cfg.arm == "dense_norm":
            h = e
            for blk_idx, blk in enumerate(block_sequence):
                h = blk(self._unit_rms(h))
                if return_intermediate_logits:
                    inter_logits.append(self._readout_registers(self._unit_rms(h)))
                if seam_proj is not None and blk_idx == seam_after_idx:
                    h = seam_proj(h)
            q = self._unit_rms(h)
        else:
            h = e
            for blk_idx, blk in enumerate(block_sequence):
                h = blk(h)
                if return_intermediate_logits:
                    inter_logits.append(self._readout_registers(h))
                if seam_proj is not None and blk_idx == seam_after_idx:
                    h = seam_proj(h)
            q = h

        final_logits = inter_logits[-1] if (return_intermediate_logits and inter_logits) else self._readout_registers(q)
        return final_logits, inter_logits

    def forward(
        self,
        tokens: torch.Tensor,
        path: Optional[Sequence[int]] = None,
        return_intermediate_logits: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if self.cfg.arm == "looped_1core":
            depth = 4 if path is None else len(path)
            seq = [self.macros[0] for _ in range(depth)]
        elif self.cfg.arm == "joint_oracle_d6":
            seq = list(self.macros)
        else:
            if path is None:
                path = tuple(range(len(self.macros)))
            seq = [self.macros[i] for i in path]
        return self.forward_blocks(tokens, seq, return_intermediate_logits=return_intermediate_logits)


evaluate_block_sequence = _P1B.evaluate_block_sequence
build_weight_merged_model = _P1B.build_weight_merged_model
select_best_candidate_on_cal = _P1B.select_best_candidate_on_cal
select_best_merge_for_depth = _P1B.select_best_merge_for_depth


# -----------------------------------------------------------------------------
# 4. Healing Curve, Trapezoidal AUC(0..500), and Hard + Soft `Decode -> Re-encode`
# -----------------------------------------------------------------------------

def _compact_eval_dict(ev: Dict, keep_pair_vectors: bool) -> Dict:
    if not keep_pair_vectors:
        return summarize_metrics(ev)
    out = dict(ev)
    if "per_pair_both_correct" in out:
        out["per_pair_both_correct"] = [int(bool(x)) for x in out["per_pair_both_correct"]]
    return out


def run_healing_curve(
    shell_model: Reg16ElasticBackbone,
    chosen_blocks: Sequence[MacroBlock],
    composed_test: Optional[Dict[str, np.ndarray]] = None,
    device: torch.device = torch.device("cpu"),
    checkpoints: Tuple[int, ...] = (100, 200, 300, 400, 500),
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 0,
    data_seed: int = 20270101,
    seam_only: bool = False,
    seam_after_idx: int = 2,
    keep_pair_vectors: bool = False,
    final_loss_only: bool = False,
    eval_datasets: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> Tuple[Dict[str, Dict[str, Dict]], float]:
    """Run one deterministic healing trajectory and evaluate all requested splits (`cal`, `test`, `test_unfiltered_m0`)
    at every checkpoint inside the SAME single run (`69_review_p1c.md` M5 + M4)."""
    if eval_datasets is None:
        if composed_test is None:
            raise ValueError("Provide either composed_test or eval_datasets")
        eval_datasets = {"primary": composed_test}

    shell_copy = copy.deepcopy(shell_model)
    for p in shell_copy.parameters():
        p.requires_grad_(False)
    healed_blocks = nn.ModuleList([copy.deepcopy(b) for b in chosen_blocks]).to(device)

    seam_proj: Optional[IdentityInitSeamLinear] = None
    if seam_only:
        for p in healed_blocks.parameters():
            p.requires_grad_(False)
        seam_proj = IdentityInitSeamLinear(shell_copy.cfg.d).to(device)
        trainable_params = list(seam_proj.parameters())
    else:
        for p in healed_blocks.parameters():
            p.requires_grad_(True)
        trainable_params = list(healed_blocks.parameters())

    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    stream_rng = np.random.default_rng(data_seed + 9000 + seed)
    max_step = max(checkpoints)
    results_by_split: Dict[str, Dict[str, Dict]] = {sp: {} for sp in eval_datasets}
    train_only_sec = 0.0

    for step in range(1, max_step + 1):
        t_step0 = time.time()
        if seam_proj is not None:
            healed_blocks.eval()
            seam_proj.train()
        else:
            healed_blocks.train()
        batch_np = sample_p1c_batch("composed", "train", batch_size, stream_rng, paired_perturbation=False)
        tok = torch.as_tensor(batch_np["tokens"], dtype=torch.long, device=device)
        fin = torch.as_tensor(batch_np["target_final"], dtype=torch.long, device=device)
        stp = torch.as_tensor(batch_np["step_targets"], dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        fl, il = shell_copy.forward_blocks(
            tok,
            list(healed_blocks),
            return_intermediate_logits=True,
            seam_proj=seam_proj,
            seam_after_idx=seam_after_idx,
        )
        if final_loss_only:
            loss = F.cross_entropy(fl.reshape(-1, MOD_P), fin.reshape(-1))
        else:
            loss = compute_dense_and_intermediate_loss(fl, il, fin, stp)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_only_sec += time.time() - t_step0

        if step in checkpoints:
            for sp_name, ds_sp in eval_datasets.items():
                ev = evaluate_block_sequence(
                    shell_copy,
                    list(healed_blocks),
                    ds_sp,
                    device,
                    batch_size=batch_size,
                    seam_proj=seam_proj,
                    seam_after_idx=seam_after_idx,
                )
                results_by_split[sp_name][f"heal_{step}"] = _compact_eval_dict(ev, keep_pair_vectors)

    heal_train_ms_per_step = round(1000.0 * train_only_sec / float(max(1, max_step)), 3)
    return results_by_split, heal_train_ms_per_step


def compute_curve_auc_and_pair_scores(curve: Dict[str, Dict], horizon: int = 500) -> Tuple[float, Optional[np.ndarray], List[int]]:
    """Compute normalized trapezoidal `AUC_paired_em(0..H) / H` (`H = min(horizon, max_step <= horizon)`) and exact
    per-pair trapezoidal scores `a_p in [0, 100]` (`mean(a_p) == AUC`) for paired bootstrap CIs (`68_codex.md` §4)."""
    pts = sorted(
        [(int(k.split("_")[1]), v) for k, v in curve.items() if k.startswith("heal_") and int(k.split("_")[1]) <= horizon],
        key=lambda x: x[0],
    )
    if len(pts) < 2 or pts[0][0] != 0:
        raise ValueError(f"Curve must include heal_0 and at least one positive step <= {horizon}; got {[p[0] for p in pts]}")
    h_eff = float(pts[-1][0])
    steps_used = [p[0] for p in pts]
    auc_scalar = 0.0
    have_pairs = all("per_pair_both_correct" in v for _, v in pts)
    n_pairs = len(pts[0][1]["per_pair_both_correct"]) if have_pairs else 0
    pair_auc = np.zeros(n_pairs, dtype=np.float64) if have_pairs else None

    for (t0, v0), (t1, v1) in zip(pts[:-1], pts[1:]):
        w = float(t1 - t0) / (2.0 * h_eff)
        auc_scalar += w * (float(v0["paired_em"]) + float(v1["paired_em"]))
        if pair_auc is not None:
            p0 = np.asarray(v0["per_pair_both_correct"], dtype=np.float64) * 100.0
            p1 = np.asarray(v1["per_pair_both_correct"], dtype=np.float64) * 100.0
            pair_auc += w * (p0 + p1)

    return round(float(auc_scalar), 4), pair_auc, steps_used


def _extract_rich_logit_features(logits_a: torch.Tensor, slot_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build loss-free boundary logit features (`69_review_p1c.md` M10):
    preserves raw logit confidence scale (`0.2 * logits_a`), unsaturated off-peak log-probabilities
    (`0.2 * log_softmax(logits_a)`), `softmax(logits_a)`, per-register standardized logits, and slot identity."""
    b = logits_a.shape[0]
    lg = logits_a.float()
    probs_a = torch.softmax(lg, dim=-1)
    log_probs_a = F.log_softmax(lg, dim=-1)
    norm_lg = (lg - lg.mean(dim=-1, keepdim=True)) / (lg.std(dim=-1, keepdim=True) + 1e-5)
    sl = slot_emb.expand(b, -1, -1)
    local_feat = torch.cat([0.2 * lg, 0.2 * log_probs_a, probs_a, norm_lg, sl], dim=-1)  # (B, 16, 48)
    cross_feat = torch.cat([probs_a, 0.2 * log_probs_a], dim=-1).reshape(b, N_REG * 16)  # (B, 256)
    return local_feat, cross_feat


class SoftLogitMLPBridge(nn.Module):
    """Learned soft-logit bridge (`68_codex.md` §4 + `69_review_p1c.md` S5/M10): maps Specialist A's raw 8-class
    boundary logits (`logits`, `log_softmax`, `softmax`, standardized logits, slot embedding) to Specialist B's
    `(B, 16, d)` input embeddings, swept across the 4-LR grid with dense+intermediate targets and selected on `cal`."""

    def __init__(self, d: int, hidden: int = 128):
        super().__init__()
        self.slot_emb = nn.Parameter(torch.randn(1, N_REG, 16) * 0.1)
        self.local_mlp = nn.Sequential(
            nn.Linear(8 + 8 + 8 + 8 + 16, hidden),
            nn.SiLU(),
            nn.Linear(hidden, d),
        )
        self.cross_mlp = nn.Sequential(
            nn.Linear(N_REG * 16, hidden),
            nn.SiLU(),
            nn.Linear(hidden, N_REG * d),
        )

    def forward(self, logits_a: torch.Tensor) -> torch.Tensor:
        b = logits_a.shape[0]
        local_feat, cross_feat = _extract_rich_logit_features(logits_a, self.slot_emb)
        loc = self.local_mlp(local_feat)
        crs = self.cross_mlp(cross_feat).view(b, N_REG, -1)
        return (loc + 0.25 * crs) / math.sqrt(float(loc.shape[-1]))


class LogitToLatentStateProbe(nn.Module):
    """Empirical information-bound probe (`69_review_p1c.md` M2): maps Specialist A's raw `16x8` boundary logits
    directly to continuous `(cos(theta), sin(theta), omega)` per oscillator, bypassing Specialist B's 64-token input
    embedding altogether and feeding the predicted state into the EXACT 3-step `step_B` simulator!"""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.slot_emb = nn.Parameter(torch.randn(1, N_REG, 16) * 0.1)
        self.local_mlp = nn.Sequential(
            nn.Linear(8 + 8 + 8 + 8 + 16, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),
        )
        self.cross_mlp = nn.Sequential(
            nn.Linear(N_REG * 16, hidden),
            nn.SiLU(),
            nn.Linear(hidden, N_REG * 3),
        )

    def forward(self, logits_a: torch.Tensor) -> torch.Tensor:
        b = logits_a.shape[0]
        local_feat, cross_feat = _extract_rich_logit_features(logits_a, self.slot_emb)
        loc = self.local_mlp(local_feat)
        crs = self.cross_mlp(cross_feat).view(b, N_REG, 3)
        return loc + 0.25 * crs


def _parse_lr_grid(lrs_str: str) -> Tuple[float, ...]:
    vals = tuple(sorted(set(float(x) for x in lrs_str.split(",") if x.strip())))
    if not vals:
        raise ValueError(f"Empty --lrs grid: {lrs_str!r}")
    return vals


def _check_lr_grid_edge(lr_star: float, lr_grid: Sequence[float], label: str) -> Tuple[bool, Optional[str]]:
    g = sorted(set(float(x) for x in lr_grid))
    if len(g) < 2:
        return True, None
    if lr_star <= g[0] + 1e-12:
        msg = f"{label}: cal-selected LR*={lr_star:g} is at LOWER edge of grid {[round(x, 8) for x in g]}"
        return False, msg
    if lr_star >= g[-1] - 1e-12:
        msg = f"{label}: cal-selected LR*={lr_star:g} is at UPPER edge of grid {[round(x, 8) for x in g]}"
        return False, msg
    return True, None


def evaluate_neural_decode_reencode(
    ckpt_path: str,
    eval_split: str = "test",
    bridge_steps: int = 500,
    batch_size: int = 256,
    lrs: Sequence[float] = (1e-3, 2e-3, 4e-3, 8e-3),
    n_eval_pairs: int = 1024,
    device_str: str = "cpu",
) -> Dict:
    """Empirical Hard + Soft `Decode -> Re-encode` & Exact-Simulator Information Probe at `3A -> 3B`
    (`68_codex.md` §4 + `69_review_p1c.md` S5, M2, M4, M6, M10):
      1. `hard_argmax_omega0_token64`: argmax octant -> octant center, omega=0 -> nearest 64-state token -> B.
      2. `soft_prob_posterior_token64`: softmax circular phase mean + posterior omega -> nearest 64-state token -> B.
      3. `soft_prob_continuous_geom_embed`: softmax circular phase mean + posterior omega -> continuous 8D geom embed -> B.
      4. `learned_soft_logit_mlp_bridge`: 500-step learned MLP (`logits + log_softmax + softmax`) -> B input slots,
         swept over the 4-LR grid `{1e-3, 2e-3, 4e-3, 8e-3}` with dense+intermediate targets, `LR*` picked on `cal` (`1,024` pairs).
      5. `probe_logits_a_to_state_exact_sim3b`: 500-step learned MLP (`logits_A -> (cos theta, sin theta, omega)`),
         swept over the same 4-LR grid, `LR*` picked on `cal`, and scored via the EXACT 3-step `step_B` simulator."""
    dev = torch.device(device_str)
    bundle = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg = Reg16Config(**bundle["cfg"])
    seed = int(bundle["seed"])
    data_seed = int(bundle["data_seed"])
    lr_grid = tuple(sorted(set(float(x) for x in lrs)))

    pre = Reg16ElasticBackbone(cfg).to(dev)
    pre.load_state_dict(bundle["pre_state_dict"])
    pre.eval()
    ma = copy.deepcopy(pre)
    ma.macros.load_state_dict(bundle["a_macros_state_dict"])
    ma.eval()
    mb = copy.deepcopy(pre)
    mb.macros.load_state_dict(bundle["b_macros_state_dict"])
    mb.eval()
    for p in list(pre.parameters()) + list(ma.parameters()) + list(mb.parameters()):
        p.requires_grad_(False)

    post = fit_empirical_bayes_boundary_posterior(seed=data_seed + 77, n_fit=16000)
    oct_angles = torch.tensor([TWO_PI * (q + 0.5) / float(MOD_P) for q in range(MOD_P)], dtype=torch.float32, device=dev)
    oct_cos = torch.cos(oct_angles).view(1, 1, MOD_P)
    oct_sin = torch.sin(oct_angles).view(1, 1, MOD_P)
    post_om_t = torch.tensor(post["post_omega_given_q8"], dtype=torch.float32, device=dev).unsqueeze(0)  # (1, 16, 8)

    cal_ds = generate_p1c_dataset("composed", "cal", n_eval_pairs, seed=data_seed + 7, paired_perturbation=True, record_after_3a=True)
    test_ds = generate_p1c_dataset("composed", "test", n_eval_pairs, seed=data_seed + 8, paired_perturbation=True, record_after_3a=True)
    test_m0_ds = generate_p1c_dataset(
        "composed", "test", n_eval_pairs, seed=data_seed + 80, paired_perturbation=True, record_after_3a=True, boundary_margin_deg=0.0
    )

    def _make_stage_a_and_b_tapes(tok_batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        tok_a = tok_batch.clone()
        tok_a[:, 0:3] = TOK_OP_A
        tok_a[:, 3:6] = TOK_OP_NOP
        tok_b = tok_batch.clone()
        tok_b[:, 0:3] = TOK_OP_NOP
        tok_b[:, 3:6] = TOK_OP_B
        return tok_a, tok_b

    hidden_sz = min(192, max(64, cfg.d))
    bridges: Dict[float, SoftLogitMLPBridge] = {}
    probes: Dict[float, LogitToLatentStateProbe] = {}
    opt_bridges: Dict[float, torch.optim.Optimizer] = {}
    opt_probes: Dict[float, torch.optim.Optimizer] = {}
    for lr_v in lr_grid:
        torch.manual_seed(40000 + seed)
        br_m = SoftLogitMLPBridge(d=cfg.d, hidden=hidden_sz).to(dev)
        bridges[lr_v] = br_m
        opt_bridges[lr_v] = torch.optim.AdamW(br_m.parameters(), lr=lr_v, weight_decay=0.01)

        torch.manual_seed(45000 + seed)
        pr_m = LogitToLatentStateProbe(hidden=hidden_sz).to(dev)
        probes[lr_v] = pr_m
        opt_probes[lr_v] = torch.optim.AdamW(pr_m.parameters(), lr=lr_v, weight_decay=0.01)

    if bridge_steps > 0:
        br_rng = np.random.default_rng(data_seed + 9000 + seed)
        for _ in range(bridge_steps):
            b_np = sample_p1c_batch(
                "composed", "train", batch_size, br_rng, paired_perturbation=False, record_after_3a=True
            )
            b_tok = torch.as_tensor(b_np["tokens"], dtype=torch.long, device=dev)
            b_fin = torch.as_tensor(b_np["target_final"], dtype=torch.long, device=dev)
            b_stp_b = torch.as_tensor(b_np["step_targets"][:, 3:6, :], dtype=torch.long, device=dev)
            th_3a_t = torch.as_tensor(b_np["theta_after_3a"], dtype=torch.float32, device=dev)
            om_3a_t = torch.as_tensor(b_np["omega_after_3a"], dtype=torch.float32, device=dev)
            state_targ = torch.stack([torch.cos(th_3a_t), torch.sin(th_3a_t), om_3a_t], dim=-1)

            tok_a, tok_b = _make_stage_a_and_b_tapes(b_tok)
            with torch.no_grad():
                lg_a, _ = ma.forward_blocks(tok_a, list(ma.macros), return_intermediate_logits=False)
            lg_a_det = lg_a.detach()

            for lr_v in lr_grid:
                br_m = bridges[lr_v]
                br_m.train()
                reg_emb = br_m(lg_a_det)
                lg_b, il_b = mb.forward_blocks(
                    tok_b, list(mb.macros), return_intermediate_logits=True, direct_reg_embed_override=reg_emb
                )
                loss_br = compute_dense_and_intermediate_loss(lg_b, il_b, b_fin, b_stp_b)
                opt_bridges[lr_v].zero_grad(set_to_none=True)
                loss_br.backward()
                torch.nn.utils.clip_grad_norm_(br_m.parameters(), 1.0)
                opt_bridges[lr_v].step()

                pr_m = probes[lr_v]
                pr_m.train()
                pred_st = pr_m(lg_a_det)
                loss_pr = F.mse_loss(pred_st, state_targ)
                opt_probes[lr_v].zero_grad(set_to_none=True)
                loss_pr.backward()
                torch.nn.utils.clip_grad_norm_(pr_m.parameters(), 1.0)
                opt_probes[lr_v].step()

    for lr_v in lr_grid:
        bridges[lr_v].eval()
        probes[lr_v].eval()

    @torch.no_grad()
    def _eval_bridge_and_probe_on_ds(
        ds_eval: Dict[str, np.ndarray],
        br_mod: SoftLogitMLPBridge,
        pr_mod: LogitToLatentStateProbe,
        include_analytic: bool,
    ) -> Tuple[Dict[str, Dict], Dict[str, float]]:
        tok_all = ds_eval["tokens"]
        targ_all = ds_eval["target_final"]
        rb_all = tok_all[:, RULE_B_START : RULE_B_START + 4] - TOK_KEY0
        th_true_all = ds_eval["theta_after_3a"]
        om_true_all = ds_eval["omega_after_3a"]
        n_tot = tok_all.shape[0]
        kinds = (
            (
                "hard_argmax_omega0_token64",
                "soft_prob_posterior_token64",
                "soft_prob_continuous_geom_embed",
                "learned_soft_logit_mlp_bridge",
                "probe_logits_a_to_state_exact_sim3b",
            )
            if include_analytic
            else ("learned_soft_logit_mlp_bridge", "probe_logits_a_to_state_exact_sim3b")
        )
        corr_acc: Dict[str, List[np.ndarray]] = {k: [] for k in kinds}
        ph_errs: List[np.ndarray] = []
        om_errs: List[np.ndarray] = []

        for st in range(0, n_tot, batch_size):
            ed = min(n_tot, st + batch_size)
            bt = torch.as_tensor(tok_all[st:ed], dtype=torch.long, device=dev)
            by = targ_all[st:ed]
            rb_sub = rb_all[st:ed]
            tok_a, tok_b = _make_stage_a_and_b_tapes(bt)
            lg_a, _ = ma.forward_blocks(tok_a, list(ma.macros), return_intermediate_logits=False)

            if include_analytic:
                # 1) Hard argmax + omega=0 -> nearest 64-state token
                q_hard = lg_a.argmax(dim=-1).cpu().numpy()
                th_h = TWO_PI * (q_hard.astype(np.float64) + 0.5) / float(MOD_P)
                s_hard = encode_phase_omega_to_nearest_state_token(th_h, np.zeros_like(th_h))
                tb_hard = tok_b.clone()
                tb_hard[:, REG_START : REG_START + N_REG] = torch.as_tensor(TOK_STATE0 + s_hard, dtype=torch.long, device=dev)
                lg_b1, _ = mb.forward_blocks(tb_hard, list(mb.macros), return_intermediate_logits=False)
                corr_acc["hard_argmax_omega0_token64"].append((lg_b1.argmax(dim=-1).cpu().numpy() == by))

                # Softmax circular phase expectation + posterior omega
                probs = torch.softmax(lg_a.float(), dim=-1)
                c_exp = (probs * oct_cos).sum(dim=-1)
                s_exp = (probs * oct_sin).sum(dim=-1)
                th_soft = torch.remainder(torch.atan2(s_exp, c_exp), TWO_PI)
                om_soft = (probs * post_om_t).sum(dim=-1)

                # 2) Soft expectation -> nearest 64-state token
                s_soft64 = encode_phase_omega_to_nearest_state_token(th_soft.cpu().numpy(), om_soft.cpu().numpy())
                tb_s64 = tok_b.clone()
                tb_s64[:, REG_START : REG_START + N_REG] = torch.as_tensor(TOK_STATE0 + s_soft64, dtype=torch.long, device=dev)
                lg_b2, _ = mb.forward_blocks(tb_s64, list(mb.macros), return_intermediate_logits=False)
                corr_acc["soft_prob_posterior_token64"].append((lg_b2.argmax(dim=-1).cpu().numpy() == by))

                # 3) Soft expectation -> direct continuous 8D geometric embedding (zero 64-token rounding!)
                geom8 = build_state_geom_features_from_phase_omega(th_soft, om_soft)
                lg_b3, _ = mb.forward_blocks(
                    tok_b, list(mb.macros), return_intermediate_logits=False, cont_reg_geom8=geom8
                )
                corr_acc["soft_prob_continuous_geom_embed"].append((lg_b3.argmax(dim=-1).cpu().numpy() == by))

            # 4) Learned SoftLogitMLPBridge -> frozen Specialist B
            reg_ov = br_mod(lg_a)
            lg_b4, _ = mb.forward_blocks(
                tok_b, list(mb.macros), return_intermediate_logits=False, direct_reg_embed_override=reg_ov
            )
            corr_acc["learned_soft_logit_mlp_bridge"].append((lg_b4.argmax(dim=-1).cpu().numpy() == by))

            # 5) M2 Information-bound probe: logits_A -> (cos theta, sin theta, omega) -> EXACT 3B simulator
            st_hat = pr_mod(lg_a).cpu().numpy().astype(np.float64)
            th_hat = np.mod(np.arctan2(st_hat[:, :, 1], st_hat[:, :, 0]), TWO_PI)
            om_hat = wrap_pi(st_hat[:, :, 2])
            ph_errs.append(np.abs(wrap_pi(th_hat - th_true_all[st:ed])) * (180.0 / math.pi))
            om_errs.append(np.abs(wrap_pi(om_hat - om_true_all[st:ed])))
            th_sim, om_sim = th_hat.copy(), om_hat.copy()
            for _ in range(3):
                th_sim, om_sim = apply_step_b_batch(th_sim, om_sim, rb_sub)
            y_sim = quantize_octant(th_sim)
            corr_acc["probe_logits_a_to_state_exact_sim3b"].append((y_sim == by))

        m_out: Dict[str, Dict] = {}
        for k in kinds:
            rc = np.concatenate(corr_acc[k], axis=0)
            bc = np.all(rc, axis=1)
            pc = bc[0::2] & bc[1::2]
            m_out[k] = {
                "per_reg_acc_pct": round(100.0 * float(rc.mean()), 2),
                "single_em": round(100.0 * float(bc.mean()), 2),
                "paired_em": round(100.0 * float(pc.mean()), 2),
            }
        probe_mae = {
            "phase_mae_deg": round(float(np.concatenate(ph_errs, axis=0).mean()), 3),
            "omega_mae_rad": round(float(np.concatenate(om_errs, axis=0).mean()), 4),
        }
        return m_out, probe_mae

    # Select LR* strictly on `cal` (`n_eval_pairs`, default 1024) for both Bridge and Probe (`69_review_p1c.md` S5)
    bridge_cal_by_lr: Dict[str, Dict] = {}
    probe_cal_by_lr: Dict[str, Dict] = {}
    best_br_lr = lr_grid[0]
    best_br_key = (-1.0, -1.0, -1.0, -1e9)
    best_pr_lr = lr_grid[0]
    best_pr_key = (-1.0, -1.0, -1.0, -1e9)

    for lr_v in lr_grid:
        cal_m, cal_mae = _eval_bridge_and_probe_on_ds(cal_ds, bridges[lr_v], probes[lr_v], include_analytic=False)
        bm = cal_m["learned_soft_logit_mlp_bridge"]
        pm = {**cal_m["probe_logits_a_to_state_exact_sim3b"], **cal_mae}
        bridge_cal_by_lr[str(lr_v)] = bm
        probe_cal_by_lr[str(lr_v)] = pm

        b_key = (float(bm["paired_em"]), float(bm["single_em"]), float(bm["per_reg_acc_pct"]), -float(lr_v))
        if b_key > best_br_key:
            best_br_key = b_key
            best_br_lr = lr_v

        p_key = (float(pm["paired_em"]), float(pm["single_em"]), float(pm["per_reg_acc_pct"]), -float(lr_v))
        if p_key > best_pr_key:
            best_pr_key = p_key
            best_pr_lr = lr_v

    edge_warnings: List[str] = []
    br_interior, br_warn = _check_lr_grid_edge(best_br_lr, lr_grid, f"decode_bridge[{cfg.arm}]")
    pr_interior, pr_warn = _check_lr_grid_edge(best_pr_lr, lr_grid, f"state_probe[{cfg.arm}]")
    for w in (br_warn, pr_warn):
        if w is not None:
            edge_warnings.append(w)

    primary_ds = cal_ds if eval_split == "cal" else test_ds
    methods_primary, probe_mae_primary = _eval_bridge_and_probe_on_ds(
        primary_ds, bridges[best_br_lr], probes[best_pr_lr], include_analytic=True
    )
    methods_unfiltered_m0, probe_mae_m0 = _eval_bridge_and_probe_on_ds(
        test_m0_ds, bridges[best_br_lr], probes[best_pr_lr], include_analytic=True
    )

    max_paired = max(float(v["paired_em"]) for v in methods_primary.values())
    frozen_b_keys = (
        "hard_argmax_omega0_token64",
        "soft_prob_posterior_token64",
        "soft_prob_continuous_geom_embed",
        "learned_soft_logit_mlp_bridge",
    )
    max_frozen_b_paired = max(float(methods_primary[k]["paired_em"]) for k in frozen_b_keys)

    return {
        "mode": "decode_reencode",
        "arm": cfg.arm,
        "seed": seed,
        "eval_split": eval_split,
        "n_eval_pairs": int(n_eval_pairs),
        "bridge_steps": int(bridge_steps),
        "lr_grid": list(lr_grid),
        "cal_selection": {
            "bridge_lr_star_cal": best_br_lr,
            "bridge_is_interior_in_grid": br_interior,
            "bridge_cal_by_lr": bridge_cal_by_lr,
            "probe_lr_star_cal": best_pr_lr,
            "probe_is_interior_in_grid": pr_interior,
            "probe_cal_by_lr": probe_cal_by_lr,
            "grid_edge_warnings": edge_warnings,
        },
        "methods": methods_primary,
        "probe_state_mae_on_eval": probe_mae_primary,
        "methods_test_unfiltered_m0": methods_unfiltered_m0,
        "probe_state_mae_test_unfiltered_m0": probe_mae_m0,
        "max_frozen_b_decode_reencode_paired_em": max_frozen_b_paired,
        "max_decode_reencode_paired_em": max_paired,
        "passes_decode_reencode_le_35pct_gate": bool(max_paired <= 35.0),
    }


# -----------------------------------------------------------------------------
# 5. Streaming Training (`12k + 2x5k`), Fixed-Path Healing & Graded `--compare-heal`
# -----------------------------------------------------------------------------

def _train_phase(
    model: Reg16ElasticBackbone,
    mode: str,
    dev_ds: Dict[str, np.ndarray],
    steps: int,
    batch_size: int,
    lr: float,
    use_elastic_schedule: bool,
    device: torch.device,
    seed: int,
    stream_seed: int,
    select_by: str = "single_em",
    static_train_ds: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[List[Dict], Optional[float], float, int]:
    opt = build_optimizer(model, lr=lr, weight_decay=0.02)
    warmup = max(1, steps // 15)
    eval_every = max(1, steps // 10)
    stream_rng = np.random.default_rng(stream_seed)
    sched_rng = np.random.default_rng(seed + 99999)

    if static_train_ds is not None:
        tr_tok_all = torch.as_tensor(static_train_ds["tokens"], dtype=torch.long, device=device)
        tr_fin_all = torch.as_tensor(static_train_ds["target_final"], dtype=torch.long, device=device)
        tr_stp_all = torch.as_tensor(static_train_ds["step_targets"], dtype=torch.long, device=device)
    else:
        tr_tok_all = tr_fin_all = tr_stp_all = None

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    default_seq = [model.macros[0] for _ in range(4)] if model.cfg.arm == "looped_1core" else list(model.macros)

    best_key = (-1e18, -1e18, -1e18)
    best_step = 0
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    curve: List[Dict] = []
    timed_200_ms: Optional[float] = None
    t_win: Optional[float] = None
    t0 = time.time()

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

        path = sample_elastic_path(sched_rng) if use_elastic_schedule else None
        if tr_tok_all is not None:
            idx = torch.as_tensor(stream_rng.integers(0, tr_tok_all.shape[0], size=batch_size), dtype=torch.long, device=device)
            b_tok, b_fin, b_stp = tr_tok_all[idx], tr_fin_all[idx], tr_stp_all[idx]
        else:
            b_np = sample_p1c_batch(mode, "train", batch_size, stream_rng, paired_perturbation=False)
            b_tok = torch.as_tensor(b_np["tokens"], dtype=torch.long, device=device)
            b_fin = torch.as_tensor(b_np["target_final"], dtype=torch.long, device=device)
            b_stp = torch.as_tensor(b_np["step_targets"], dtype=torch.long, device=device)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            fl, il = model(b_tok, path=path, return_intermediate_logits=True)
            loss = compute_dense_and_intermediate_loss(fl, il, b_fin, b_stp)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()

        if t_win is not None and step == warmup + 200:
            if device.type == "cuda":
                torch.cuda.synchronize()
            timed_200_ms = 1000.0 * (time.time() - t_win) / 200.0

        if step % eval_every == 0 or step == steps:
            dev_ev = summarize_metrics(evaluate_block_sequence(model, default_seq, dev_ds, device))
            curve.append({"step": step, "train_loss": round(float(loss.item()), 4), **dev_ev})
            if select_by == "nll":
                key = (-float(dev_ev["nll"]), float(dev_ev["single_em"]), float(dev_ev["paired_em"]))
            else:
                key = (float(dev_ev["single_em"]), float(dev_ev["paired_em"]), -float(dev_ev["nll"]))
            if key > best_key:
                best_key = key
                best_step = int(step)
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    return curve, timed_200_ms, time.time() - t0, best_step


def train_and_evaluate_p1c(
    arm: str,
    seed: int = 0,
    pretrain_steps: int = 12000,
    finetune_steps: int = 5000,
    batch_size: int = 256,
    n_cal_items: int = 256,
    n_test_items: int = 1024,
    lr_pre: float = 2.5e-3,
    lr_ft: float = 1.5e-3,
    d: int = 256,
    heads: int = 8,
    head_dim: int = 32,
    ff: int = 768,
    pretrain_only: bool = False,
    stream_fresh_batches: bool = True,
    n_static_rows: int = 64000,
    ckpt_out: str = "",
    device_str: str = "cpu",
    data_seed: int = 20270101,
) -> Dict:
    device = torch.device(device_str)
    run_config: Dict = {
        "task_version": "p1c_v1_phase16_butterflyA_kuramotoB",
        "seed": int(seed),
        "data_seed": int(data_seed),
        "d": int(d),
        "heads": int(heads),
        "head_dim": int(head_dim),
        "ff": int(ff),
        "n_macro": 6 if arm == "joint_oracle_d6" else (1 if arm == "looped_1core" else 4),
        "layers_per_macro": 2,
        "pretrain_steps": int(pretrain_steps),
        "finetune_steps": None if (arm == "joint_oracle_d6" or pretrain_only) else int(finetune_steps),
        "batch_size": int(batch_size),
        "n_cal_items": int(n_cal_items),
        "n_test_items": int(n_test_items),
        "lr_pre": float(lr_pre),
        "lr_ft": None if (arm == "joint_oracle_d6" or pretrain_only) else float(lr_ft),
        "pretrain_only": bool(pretrain_only),
        "stream_fresh_batches": bool(stream_fresh_batches),
        "n_static_rows": None if stream_fresh_batches else int(n_static_rows),
        "eval_boundary_margin_deg": EVAL_BOUNDARY_MARGIN_DEG,
    }
    comp_cal = generate_p1c_dataset("composed", "cal", n_cal_items, seed=data_seed + 7, paired_perturbation=True)
    comp_test = generate_p1c_dataset("composed", "test", n_test_items, seed=data_seed + 8, paired_perturbation=True)

    if arm == "joint_oracle_d6":
        static_j = None if stream_fresh_batches else generate_p1c_dataset("composed", "train", n_static_rows, seed=data_seed + 50 + seed)
        torch.manual_seed(10000 + seed)
        np.random.seed(10000 + seed)
        cfg = Reg16Config(arm=arm, d=d, heads=heads, head_dim=head_dim, ff=ff)
        model_j = Reg16ElasticBackbone(cfg).to(device)
        n_params = sum(p.numel() for p in model_j.parameters() if p.requires_grad)
        j_curve, j_ms, j_sec, j_best = _train_phase(
            model_j, "composed", comp_cal, pretrain_steps, batch_size, lr_pre, False,
            device, 500 + seed, data_seed + 50000 + seed, "single_em", static_train_ds=static_j,
        )
        j_test = summarize_metrics(evaluate_block_sequence(model_j, list(model_j.macros), comp_test, device))
        return {
            "arm": arm,
            "seed": seed,
            "run_config": run_config,
            "n_params": n_params,
            "best_step": j_best,
            "timed_200_ms_per_step": j_ms,
            "train_sec": round(j_sec, 2),
            "joint_composed_d6_test": j_test,
            "joint_solves_composed_ge_85_single_em": bool(j_test["single_em"] >= 85.0),
            "learning_curve": j_curve,
        }

    pre_dev = generate_p1c_dataset("pretrain", "cal", n_cal_items, seed=data_seed + 1, paired_perturbation=True)
    pre_test = generate_p1c_dataset("pretrain", "test", n_test_items, seed=data_seed + 2, paired_perturbation=True)
    static_pre = None if stream_fresh_batches else generate_p1c_dataset("pretrain", "train", n_static_rows, seed=data_seed + 100 + seed)

    torch.manual_seed(10000 + seed)
    np.random.seed(10000 + seed)
    cfg = Reg16Config(arm=arm, d=d, heads=heads, head_dim=head_dim, ff=ff)
    model_pre = Reg16ElasticBackbone(cfg).to(device)
    n_params = sum(p.numel() for p in model_pre.parameters() if p.requires_grad)
    use_elastic = arm in (
        "dot_elastic", "dot_tin_only", "dot_tout_only", "chen_scalar", "dense_jitter", "dense_inject", "dense_norm",
    )

    pre_curve, pre_ms, pre_sec, pre_best = _train_phase(
        model_pre, "pretrain", pre_dev, pretrain_steps, batch_size, lr_pre, use_elastic,
        device, 1000 + seed, data_seed + 10000 + seed, "nll", static_train_ds=static_pre,
    )
    default_pre = [model_pre.macros[0] for _ in range(4)] if arm == "looped_1core" else list(model_pre.macros)
    shallow_test_ev = summarize_metrics(evaluate_block_sequence(model_pre, default_pre, pre_test, device))
    heuristics_pre = evaluate_trivial_heuristics_on_dataset(pre_test)

    if pretrain_only:
        return {
            "arm": arm,
            "seed": seed,
            "run_config": run_config,
            "pretrain_only": True,
            "n_params": n_params,
            "best_step_pretrain": pre_best,
            "timed_200_ms_per_step_pretrain": pre_ms,
            "train_sec_pretrain": round(pre_sec, 2),
            "trivial_heuristic_ceilings_on_pretrain_test": heuristics_pre,
            "shallow_pretrain_test": shallow_test_ev,
            "learning_curve_pretrain": pre_curve,
        }

    a_dev_pure3 = generate_p1c_dataset("skill_a", "cal", n_cal_items, seed=data_seed + 3, paired_perturbation=True, pure_3step_only=True)
    a_test_pure3 = generate_p1c_dataset("skill_a", "test", n_test_items, seed=data_seed + 4, paired_perturbation=True, pure_3step_only=True)
    b_dev_pure3 = generate_p1c_dataset("skill_b", "cal", n_cal_items, seed=data_seed + 5, paired_perturbation=True, pure_3step_only=True)
    b_test_pure3 = generate_p1c_dataset("skill_b", "test", n_test_items, seed=data_seed + 6, paired_perturbation=True, pure_3step_only=True)

    static_a = None if stream_fresh_batches else generate_p1c_dataset("skill_a", "train", n_static_rows, seed=data_seed + 200 + seed)
    static_b = None if stream_fresh_batches else generate_p1c_dataset("skill_b", "train", n_static_rows, seed=data_seed + 300 + seed)

    model_a = copy.deepcopy(model_pre)
    model_a.freeze_outer_shell_for_finetune()
    a_curve, ft_ms, a_sec, a_best = _train_phase(
        model_a, "skill_a", a_dev_pure3, finetune_steps, batch_size, lr_ft, use_elastic,
        device, 2000 + seed, data_seed + 20000 + seed, "single_em", static_train_ds=static_a,
    )
    default_a = [model_a.macros[0] for _ in range(4)] if arm == "looped_1core" else list(model_a.macros)
    spec_a_ev = summarize_metrics(evaluate_block_sequence(model_a, default_a, a_test_pure3, device))

    model_b = copy.deepcopy(model_pre)
    model_b.freeze_outer_shell_for_finetune()
    b_curve, _, b_sec, b_best = _train_phase(
        model_b, "skill_b", b_dev_pure3, finetune_steps, batch_size, lr_ft, use_elastic,
        device, 3000 + seed, data_seed + 30000 + seed, "single_em", static_train_ds=static_b,
    )
    default_b = [model_b.macros[0] for _ in range(4)] if arm == "looped_1core" else list(model_b.macros)
    spec_b_ev = summarize_metrics(evaluate_block_sequence(model_b, default_b, b_test_pure3, device))

    wm_d6 = select_best_merge_for_depth(model_pre, model_a, model_b, comp_cal, comp_test, device, "linear", 6)
    ta_d6 = select_best_merge_for_depth(model_pre, model_a, model_b, comp_cal, comp_test, device, "task_arith", 6)

    a_3step_em = float(spec_a_ev["per_mode"].get("3A", spec_a_ev)["single_em"])
    b_3step_em = float(spec_b_ev["per_mode"].get("3B", spec_b_ev)["single_em"])

    blocks_map = {"A": list(model_a.macros), "B": list(model_b.macros)}
    def_path = [("A", 0), ("A", 1), ("A", 2), ("B", 1), ("B", 2), ("B", 3)]
    zero_def = summarize_metrics(
        evaluate_block_sequence(model_pre, [blocks_map[t][i] for t, i in def_path], comp_test, device)
    )

    report: Dict = {
        "arm": arm,
        "seed": seed,
        "run_config": run_config,
        "n_params": n_params,
        "best_steps": {"pretrain": pre_best, "specialist_A": a_best, "specialist_B": b_best},
        "timed_200_ms_per_step_pretrain": pre_ms,
        "timed_200_ms_per_step_finetune": ft_ms,
        "train_sec_total": round(pre_sec + a_sec + b_sec, 2),
        "trivial_heuristic_ceilings_on_pretrain_test": heuristics_pre,
        "shallow_pretrain_test": shallow_test_ev,
        "specialist_A_pure3A_test": spec_a_ev,
        "specialist_B_pure3B_test": spec_b_ev,
        "specialist_A_3step_single_em": a_3step_em,
        "specialist_B_3step_single_em": b_3step_em,
        "specialists_ge_85_single_em": bool(a_3step_em >= 85.0 and b_3step_em >= 85.0),
        "zero_step_A012_B123_test": zero_def,
        "weight_merge_d6": wm_d6,
        "task_arith_d6": ta_d6,
        "curves": {"pretrain": pre_curve, "specialist_A": a_curve, "specialist_B": b_curve},
    }

    if ckpt_out:
        os.makedirs(os.path.dirname(os.path.abspath(ckpt_out)) or ".", exist_ok=True)
        torch.save(
            {
                "cfg": cfg.__dict__,
                "seed": seed,
                "data_seed": data_seed,
                "best_steps": report["best_steps"],
                "best_ab_cand": [[t, i] for t, i in def_path],
                "pre_state_dict": {k: v.detach().cpu() for k, v in model_pre.state_dict().items()},
                "a_macros_state_dict": {k: v.detach().cpu() for k, v in model_a.macros.state_dict().items()},
                "b_macros_state_dict": {k: v.detach().cpu() for k, v in model_b.macros.state_dict().items()},
            },
            ckpt_out,
        )
        report["saved_ckpt_path"] = ckpt_out

    return report


def _first_step_reaching(curve: Dict[str, Dict], thresh: float) -> Optional[int]:
    order = sorted(curve, key=lambda s: int(s.split("_")[1]))
    return next((int(k.split("_")[1]) for k in order if float(curve[k].get("paired_em", 0.0)) >= thresh), None)


def run_fixed_path_healing(
    ckpt_path: str,
    path_str: str = "A0,A1,A2,B1,B2,B3",
    source: str = "spec",
    steps_str: str = "50,100,150,200,250,300,350,400,450,500,700,1000",
    lr: float = 2e-3,
    eval_split: str = "test",
    n_eval_pairs: int = 1024,
    batch_size: int = 256,
    final_loss_only: bool = False,
    seam_only: bool = False,
    seam_after_idx: int = -1,
    auc_horizon: int = 500,
    device_str: str = "cpu",
) -> Dict:
    """Built-in `P1''` healing runner (`68_codex.md` §4 + `69_review_p1c.md` M4, M5, M8):
    evaluates `cal` (`1,024` pairs), `test` (`1,024` pairs, `2.5°` margin), AND `test_unfiltered_m0` (`1,024` pairs,
    `0°` margin) inside ONE single deterministic healing run (guaranteeing `test` scores the exact weights picked on `cal`)."""
    dev = torch.device(device_str)
    b = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg = Reg16Config(**b["cfg"])
    seed, data_seed = int(b["seed"]), int(b["data_seed"])
    pre = Reg16ElasticBackbone(cfg).to(dev)
    pre.load_state_dict(b["pre_state_dict"])
    if source == "spec":
        ma = copy.deepcopy(pre)
        ma.macros.load_state_dict(b["a_macros_state_dict"])
        mb = copy.deepcopy(pre)
        mb.macros.load_state_dict(b["b_macros_state_dict"])
        bm = {"A": list(ma.macros), "B": list(mb.macros)}
    elif source == "pre":
        bm = {"A": list(pre.macros), "B": list(pre.macros)}
    else:
        raise ValueError(f"Unknown --source {source!r}")

    path = [(x[0], int(x[1:])) for x in path_str.split(",") if x.strip()]
    blocks = [bm[t][i] for t, i in path]
    if seam_only:
        if seam_after_idx < 0:
            trans = [i for i in range(len(path) - 1) if path[i][0] != path[i + 1][0]]
            seam_idx = trans[0] if len(trans) == 1 else max(0, len(path) // 2 - 1)
        else:
            seam_idx = seam_after_idx
    else:
        seam_idx = -1

    n_trainable = (cfg.d * cfg.d) if seam_only else sum(p.numel() for blk in blocks for p in blk.parameters())
    eval_datasets = {
        "cal": generate_p1c_dataset("composed", "cal", n_eval_pairs, seed=data_seed + 7, paired_perturbation=True),
        "test": generate_p1c_dataset("composed", "test", n_eval_pairs, seed=data_seed + 8, paired_perturbation=True),
        "test_unfiltered_m0": generate_p1c_dataset(
            "composed", "test", n_eval_pairs, seed=data_seed + 80, paired_perturbation=True, boundary_margin_deg=0.0
        ),
    }

    zeros = {
        sp: _compact_eval_dict(evaluate_block_sequence(pre, blocks, ds_sp, dev, batch_size=batch_size), keep_pair_vectors=True)
        for sp, ds_sp in eval_datasets.items()
    }
    cps = tuple(sorted(set(int(x) for x in steps_str.split(",") if x.strip() and int(x) > 0)))
    t0 = time.time()
    curves_by_sp, heal_train_ms = run_healing_curve(
        pre,
        blocks,
        device=dev,
        checkpoints=cps,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        data_seed=data_seed,
        seam_only=seam_only,
        seam_after_idx=max(0, seam_idx),
        keep_pair_vectors=True,
        final_loss_only=final_loss_only,
        eval_datasets=eval_datasets,
    )
    sec = time.time() - t0

    full_curves = {sp: {"heal_0": zeros[sp], **curves_by_sp[sp]} for sp in eval_datasets}
    cal_auc, _, auc_steps = compute_curve_auc_and_pair_scores(full_curves["cal"], horizon=auc_horizon)
    test_auc, _, _ = compute_curve_auc_and_pair_scores(full_curves["test"], horizon=auc_horizon)
    m0_auc, _, _ = compute_curve_auc_and_pair_scores(full_curves["test_unfiltered_m0"], horizon=auc_horizon)

    alias_sp = "cal" if eval_split == "cal" else "test"
    alias_curve = full_curves[alias_sp]
    alias_auc = cal_auc if alias_sp == "cal" else test_auc

    return {
        "mode": "heal_fixed",
        "arm": cfg.arm,
        "seed": seed,
        "source": source,
        "seam_only": bool(seam_only),
        "seam_after_block_idx": seam_idx if seam_only else None,
        "n_trainable_params": int(n_trainable),
        "lr": float(lr),
        "eval_split": eval_split,
        "eval_splits_included": ["cal", "test", "test_unfiltered_m0"],
        "n_eval_pairs": int(n_eval_pairs),
        "final_loss_only": bool(final_loss_only),
        "path": [f"{t}{i}" for t, i in path],
        "auc_horizon": int(auc_horizon),
        "auc_steps_used": auc_steps,
        "cal_auc_paired_em_0_500": cal_auc,
        "test_auc_paired_em_0_500": test_auc,
        "test_unfiltered_m0_auc_paired_em_0_500": m0_auc,
        "cal_first_step_paired_em_ge_50": _first_step_reaching(full_curves["cal"], 50.0),
        "cal_first_step_paired_em_ge_80": _first_step_reaching(full_curves["cal"], 80.0),
        "test_first_step_paired_em_ge_50": _first_step_reaching(full_curves["test"], 50.0),
        "test_first_step_paired_em_ge_80": _first_step_reaching(full_curves["test"], 80.0),
        "test_unfiltered_m0_first_step_paired_em_ge_50": _first_step_reaching(full_curves["test_unfiltered_m0"], 50.0),
        "test_unfiltered_m0_first_step_paired_em_ge_80": _first_step_reaching(full_curves["test_unfiltered_m0"], 80.0),
        "auc_paired_em_0_500": alias_auc,
        "first_step_paired_em_ge_50": _first_step_reaching(alias_curve, 50.0),
        "first_step_paired_em_ge_80": _first_step_reaching(alias_curve, 80.0),
        "heal_train_ms_per_step": heal_train_ms,
        "heal_seconds": round(sec, 2),
        "cal_curve": full_curves["cal"],
        "test_curve": full_curves["test"],
        "test_unfiltered_m0_curve": full_curves["test_unfiltered_m0"],
        "curve": alias_curve,
    }


def _paired_bootstrap_ci(vec_a: np.ndarray, vec_b: np.ndarray, n_boot: int = 4000, seed: int = 2027) -> Tuple[float, List[float]]:
    if vec_a.shape != vec_b.shape:
        raise ValueError(f"Pair vector length mismatch: {vec_a.shape} vs {vec_b.shape}")
    diff = vec_a - vec_b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    return round(float(diff.mean()), 4), [
        round(float(np.percentile(boots, 2.5)), 4),
        round(float(np.percentile(boots, 97.5)), 4),
    ]


def _stratified_multiseed_bootstrap_ci(
    seed_diff_vecs: Sequence[np.ndarray], n_boot: int = 4000, seed: int = 2027
) -> Tuple[float, List[float]]:
    """Exact stratified paired bootstrap 95% CI for the equal-weight multi-seed mean AUC difference
    `mean_{s=1..S} mean_{i=1..N_s} diff_{s,i}`."""
    if not seed_diff_vecs:
        raise ValueError("Empty seed_diff_vecs")
    rng = np.random.default_rng(seed)
    boot_acc = np.zeros(n_boot, dtype=np.float64)
    seed_means: List[float] = []
    for vec in seed_diff_vecs:
        v = np.asarray(vec, dtype=np.float64)
        n = len(v)
        seed_means.append(float(v.mean()))
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_acc += v[idx].mean(axis=1)
    boot_means = boot_acc / float(len(seed_diff_vecs))
    return round(float(np.mean(seed_means)), 4), [
        round(float(np.percentile(boot_means, 2.5)), 4),
        round(float(np.percentile(boot_means, 97.5)), 4),
    ]


ALL_DENSE_RIVAL_ARMS: Tuple[str, ...] = ("chen_scalar", "dense_inject", "dense_norm", "dense_jitter")


def compare_p1c_healing_suite(
    train_reports: Sequence[Dict],
    heal_cal_reports: Sequence[Dict] = (),
    heal_test_reports: Sequence[Dict] = (),
    pre_test_reports: Sequence[Dict] = (),
    decode_reencode_reports: Sequence[Dict] = (),
    heal_combined_reports: Sequence[Dict] = (),
    seam_reports: Sequence[Dict] = (),
    auc_horizon: int = 500,
    midpoint_step: int = 500,
    equiv_band_pts: float = 1.5,
    dot_arm: str = "dot_elastic",
) -> Dict:
    """Evaluate `P1''` for one seed (`67_brief_regrade.md` + `68_codex.md` §4 + `69_review_p1c.md` S1–S5, M3–M7):
      - S1: Rival pool includes EVERY dense arm with heal reports (never drops dense arms failing `a2`); reports
            every arm's `a2` gate status; if the max rival fails `a2`, labels seed `SEED_INCONCLUSIVE_MAX_RIVAL_FAILED_A2`.
      - M3: Primary rival is picked on `cal` AUC(0..500) (`strongest_dense_cal`); `test-max` rival (`strongest_dense_test`)
            is reported as a secondary robustness row.
      - S3: `--source pre` runs on the same LR grid as `spec`, gating `a4` (`< 5%` at midpoint) on the MAX over all arms × LRs.
      - S5: Requires `--decode-reencode` (with 4-LR `cal`-selected bridge + exact-simulator probe) for all healed 4-block arms.
      - M4: Reports secondary unfiltered (`margin = 0°`) `composed-test` AUC & Paired EM alongside primary `2.5°`-margin `test`.
      - M6: Emits explicit `grid_edge_warnings` whenever any `LR*` sits on an edge of the LR grid.
      - S2/M7: Per-seed labels `SEED_CI_GT_0 / SEED_CI_LT_0 / SEED_CI_CONTAINS_0` + `near_equivalent_within_1p5_auc`."""
    tr_by_arm = {str(r["arm"]): r for r in train_reports}
    if dot_arm not in ("dot_elastic", "dot_tin_only", "dot_tout_only"):
        raise ValueError(f"dot_arm must be a DOT arm, got {dot_arm!r}")
    # Codex R57/72: grade each DOT arm separately (a2 gate + AUC of `dot_arm`, not always dot_elastic).
    req_train = (dot_arm, "chen_scalar", "dense_inject", "dense_norm", "joint_oracle_d6")
    for req in req_train:
        if req not in tr_by_arm:
            raise ValueError(f"--compare-heal requires train report for {req!r}; got {sorted(tr_by_arm.keys())}")

    seed = int(tr_by_arm[dot_arm]["seed"])
    dot_cfg = tr_by_arm[dot_arm]["run_config"]
    for a, r in tr_by_arm.items():
        if int(r["seed"]) != seed:
            raise ValueError(f"Seed mismatch in train_reports: {a} has {r['seed']} != {seed}")
        if a != "joint_oracle_d6" and r["run_config"] != dot_cfg:
            raise ValueError(f"run_config mismatch between {dot_arm} and {a}!")

    cal_by_arm_lr: Dict[str, List[Dict]] = {}
    test_by_arm_lr: Dict[Tuple[str, float], Dict] = {}
    m0_by_arm_lr: Dict[Tuple[str, float], Dict] = {}

    def _ingest_spec_report(r: Dict, mode_hint: str) -> None:
        if r.get("source", "spec") != "spec" or r.get("seam_only", False):
            return
        if int(r["seed"]) != seed:
            raise ValueError(f"Invalid heal report seed for {r.get('arm')}: {r.get('seed')} != {seed}")
        arm_s = str(r["arm"])
        lr_k = round(float(r["lr"]), 10)
        has_both = "cal_curve" in r and "test_curve" in r
        if has_both:
            if mode_hint in ("combined", "cal"):
                auc_c, _, _ = compute_curve_auc_and_pair_scores(r["cal_curve"], horizon=auc_horizon)
                cal_by_arm_lr.setdefault(arm_s, []).append({**r, "curve": r["cal_curve"], "_computed_auc": auc_c})
            if mode_hint in ("combined", "test"):
                test_by_arm_lr[(arm_s, lr_k)] = {
                    **r,
                    "curve": r["test_curve"],
                    "first_step_paired_em_ge_50": r.get("test_first_step_paired_em_ge_50"),
                }
                if "test_unfiltered_m0_curve" in r:
                    m0_by_arm_lr[(arm_s, lr_k)] = r["test_unfiltered_m0_curve"]
        else:
            sp = r.get("eval_split")
            if sp == "cal":
                auc_c, _, _ = compute_curve_auc_and_pair_scores(r["curve"], horizon=auc_horizon)
                cal_by_arm_lr.setdefault(arm_s, []).append({**r, "_computed_auc": auc_c})
            elif sp == "test":
                test_by_arm_lr[(arm_s, lr_k)] = r
                if "test_unfiltered_m0_curve" in r:
                    m0_by_arm_lr[(arm_s, lr_k)] = r["test_unfiltered_m0_curve"]
            else:
                raise ValueError(f"Unexpected eval_split={sp!r} in heal report for {arm_s}")

    for r in heal_combined_reports:
        _ingest_spec_report(r, "combined")
    for r in heal_cal_reports:
        _ingest_spec_report(r, "cal")
    for r in heal_test_reports:
        _ingest_spec_report(r, "test")

    # Deduplicate cal_by_arm_lr by LR in case combined JSONs were passed to both flags
    for arm_s, lst in list(cal_by_arm_lr.items()):
        by_lr_dedup = {round(float(x["lr"]), 10): x for x in lst}
        cal_by_arm_lr[arm_s] = list(by_lr_dedup.values())

    heal_arms = [
        a for a in ("dot_elastic", "dot_tin_only", "chen_scalar", "dense_inject", "dense_norm", "dense_jitter")
        if a in tr_by_arm and (a in cal_by_arm_lr or a in (dot_arm, "chen_scalar", "dense_inject", "dense_norm"))
    ]
    selected_test: Dict[str, Dict] = {}
    lr_selection_summary: Dict[str, Dict] = {}
    spec_lr_grids: Dict[str, Tuple[float, ...]] = {}
    grid_edge_warnings: List[str] = []

    for arm in heal_arms:
        cands = cal_by_arm_lr.get(arm, [])
        if not cands:
            raise ValueError(f"Missing cal healing reports for {arm!r}")
        cands_sorted = sorted(cands, key=lambda x: (float(x["_computed_auc"]), -float(x["lr"])))
        win_cal = cands_sorted[-1]
        lr_star = float(win_cal["lr"])
        cal_auc_star = float(win_cal["_computed_auc"])
        t_rep = test_by_arm_lr.get((arm, round(lr_star, 10)))
        if t_rep is None:
            raise ValueError(f"Missing test healing report for {arm!r} at cal-selected LR*={lr_star}")
        auc_t, pair_auc_t, steps_used = compute_curve_auc_and_pair_scores(t_rep["curve"], horizon=auc_horizon)
        if pair_auc_t is None:
            raise ValueError(f"Test healing curve for {arm!r} lacks per_pair_both_correct needed for paired bootstrap CI")

        m0_curve = m0_by_arm_lr.get((arm, round(lr_star, 10)))
        if m0_curve is not None:
            auc_m0, pair_auc_m0, _ = compute_curve_auc_and_pair_scores(m0_curve, horizon=auc_horizon)
        else:
            auc_m0, pair_auc_m0 = None, None

        lr_grid_sorted = tuple(sorted(float(c["lr"]) for c in cands))
        spec_lr_grids[arm] = lr_grid_sorted
        is_interior, edge_warn = _check_lr_grid_edge(lr_star, lr_grid_sorted, f"spec_heal[{arm}]")
        if edge_warn is not None:
            grid_edge_warnings.append(edge_warn)

        selected_test[arm] = {
            **t_rep,
            "_auc_cal": cal_auc_star,
            "_auc_test": auc_t,
            "_pair_auc_test": pair_auc_t,
            "_auc_test_m0": auc_m0,
            "_pair_auc_test_m0": pair_auc_m0,
            "_m0_curve": m0_curve,
            "_steps_used": steps_used,
        }
        lr_selection_summary[arm] = {
            "lr_star_cal": lr_star,
            "is_interior_in_grid": bool(is_interior),
            "cal_auc_at_lr_star": cal_auc_star,
            "cal_auc_by_lr": {str(c["lr"]): c["_computed_auc"] for c in sorted(cands, key=lambda z: float(z["lr"]))},
            "test_auc_0_500": auc_t,
            "test_unfiltered_m0_auc_0_500": auc_m0,
            "test_first_step_ge_50": t_rep.get("first_step_paired_em_ge_50"),
            "test_paired_em_by_step": {
                k: v["paired_em"] for k, v in sorted(t_rep["curve"].items(), key=lambda kv: int(kv[0].split("_")[1]))
            },
        }

    # Specialist gate status per arm (`69_review_p1c.md` S1: report every arm's gate status, NEVER filter dense pool!)
    specialist_gate_by_arm: Dict[str, Dict] = {}
    for arm in heal_arms:
        r_tr = tr_by_arm[arm]
        specialist_gate_by_arm[arm] = {
            "specialist_A_3step_single_em": float(r_tr["specialist_A_3step_single_em"]),
            "specialist_B_3step_single_em": float(r_tr["specialist_B_3step_single_em"]),
            "passes_a2_ge_85": bool(r_tr["specialists_ge_85_single_em"]),
        }

    oracle_em = float(tr_by_arm["joint_oracle_d6"]["joint_composed_d6_test"]["single_em"])
    oracle_ok = bool(oracle_em >= 85.0)
    dot_spec_ok = bool(specialist_gate_by_arm[dot_arm]["passes_a2_ge_85"])
    dense_candidates = [a for a in ALL_DENSE_RIVAL_ARMS if a in selected_test]
    if not dense_candidates:
        raise ValueError("No dense rival arms found in healing reports!")
    valid_dense = [a for a in dense_candidates if specialist_gate_by_arm[a]["passes_a2_ge_85"]]

    # S3: `--source pre` shortcut control across the SAME LR grid, taking MAX over all arms & LRs!
    mid_key = f"heal_{midpoint_step}"
    pre_by_arm_lr: Dict[str, Dict[float, Dict]] = {}
    for pr in pre_test_reports:
        if int(pr["seed"]) != seed or pr.get("source") != "pre" or pr.get("seam_only", False):
            continue
        t_curve = pr.get("test_curve", pr.get("curve", {}))
        if mid_key not in t_curve:
            continue
        pre_by_arm_lr.setdefault(str(pr["arm"]), {})[round(float(pr["lr"]), 10)] = pr

    if not pre_by_arm_lr:
        raise ValueError(f"Missing --source pre healing reports containing {mid_key}!")
    for arm in heal_arms:
        if arm not in pre_by_arm_lr:
            raise ValueError(f"S3: Missing --source pre healing reports for arm {arm!r} (required for all healed arms)!")
        exp_lrs = {round(x, 10) for x in spec_lr_grids[arm]}
        got_lrs = set(pre_by_arm_lr[arm].keys())
        if exp_lrs != got_lrs:
            raise ValueError(
                f"S3: --source pre LR grid for {arm!r} ({sorted(got_lrs)}) must match spec LR grid ({sorted(exp_lrs)})!"
            )

    pre_mid_max_by_arm: Dict[str, float] = {}
    pre_mid_by_arm_lr_table: Dict[str, Dict[str, float]] = {}
    pre_mid_at_cal_star_by_arm: Dict[str, Optional[float]] = {}
    for arm in heal_arms:
        by_lr = pre_by_arm_lr[arm]
        lr_scores: Dict[str, float] = {}
        best_pre_cal = (-1e18, -1e18)
        best_pre_lr: Optional[float] = None
        for lr_k in sorted(by_lr.keys()):
            pr = by_lr[lr_k]
            tc = pr["test_curve"] if "test_curve" in pr else pr["curve"]
            lr_scores[str(pr["lr"])] = float(tc[mid_key]["paired_em"])
            if "cal_curve" in pr:
                c_auc, _, _ = compute_curve_auc_and_pair_scores(pr["cal_curve"], horizon=auc_horizon)
                ck = (float(c_auc), -float(pr["lr"]))
                if ck > best_pre_cal:
                    best_pre_cal = ck
                    best_pre_lr = lr_k
        pre_mid_by_arm_lr_table[arm] = lr_scores
        pre_mid_max_by_arm[arm] = max(lr_scores.values())
        if best_pre_lr is not None:
            pr_star = by_lr[best_pre_lr]
            tc_star = pr_star["test_curve"] if "test_curve" in pr_star else pr_star["curve"]
            pre_mid_at_cal_star_by_arm[arm] = float(tc_star[mid_key]["paired_em"])
        else:
            pre_mid_at_cal_star_by_arm[arm] = None

    max_pre_mid = max(pre_mid_max_by_arm.values())
    pre_ok = bool(max_pre_mid < 5.0)

    # S5: Require `--decode-reencode` for ALL healed 4-block arms
    dec_by_arm = {str(dr["arm"]): dr for dr in decode_reencode_reports if int(dr["seed"]) == seed}
    missing_dec = [a for a in heal_arms if a not in dec_by_arm]
    if missing_dec:
        raise ValueError(f"S5: Missing --decode-reencode report(s) for arms: {missing_dec}")
    for arm in heal_arms:
        for w in dec_by_arm[arm].get("cal_selection", {}).get("grid_edge_warnings", []):
            grid_edge_warnings.append(w)
    decode_max_by_arm = {a: float(dec_by_arm[a]["max_decode_reencode_paired_em"]) for a in heal_arms}
    max_dec_re = max(decode_max_by_arm.values())
    dec_re_ok = bool(max_dec_re <= 35.0)

    for w in grid_edge_warnings:
        print(f"[WARN M6 grid-edge seed={seed}] {w}", file=sys.stderr)

    # S1 + M3: Dense rival selection over ALL dense_candidates (no a2 filtering!)
    # Primary: picked on `cal` AUC (`strongest_dense_cal`); Secondary robustness row: `test-max` (`strongest_dense_test`)
    strongest_dense_cal = max(dense_candidates, key=lambda a: (float(selected_test[a]["_auc_cal"]), a))
    strongest_dense_test = max(dense_candidates, key=lambda a: (float(selected_test[a]["_auc_test"]), a))
    max_rival_cal_passes_a2 = bool(specialist_gate_by_arm[strongest_dense_cal]["passes_a2_ge_85"])
    max_rival_test_passes_a2 = bool(specialist_gate_by_arm[strongest_dense_test]["passes_a2_ge_85"])

    core_task_valid = bool(oracle_ok and dot_spec_ok and pre_ok and dec_re_ok)

    dot_obj = selected_test[dot_arm]
    riv_cal_obj = selected_test[strongest_dense_cal]
    riv_test_obj = selected_test[strongest_dense_test]

    auc_diff, auc_ci95 = _paired_bootstrap_ci(dot_obj["_pair_auc_test"], riv_cal_obj["_pair_auc_test"])
    auc_diff_tmax, auc_ci95_tmax = _paired_bootstrap_ci(dot_obj["_pair_auc_test"], riv_test_obj["_pair_auc_test"])

    # M4: Secondary unfiltered (`boundary_margin_deg = 0.0`) comparison
    unfiltered_m0_comparison: Optional[Dict] = None
    pair_diff_vec_m0: Optional[List[float]] = None
    if dot_obj["_pair_auc_test_m0"] is not None and riv_cal_obj["_pair_auc_test_m0"] is not None:
        m0_diff, m0_ci95 = _paired_bootstrap_ci(dot_obj["_pair_auc_test_m0"], riv_cal_obj["_pair_auc_test_m0"])
        pair_diff_vec_m0 = [round(float(x), 4) for x in (dot_obj["_pair_auc_test_m0"] - riv_cal_obj["_pair_auc_test_m0"])]
        dot_m0_mid = dot_obj["_m0_curve"].get(mid_key, {}).get("paired_em") if dot_obj["_m0_curve"] else None
        riv_m0_mid = riv_cal_obj["_m0_curve"].get(mid_key, {}).get("paired_em") if riv_cal_obj["_m0_curve"] else None
        unfiltered_m0_comparison = {
            "boundary_margin_deg": 0.0,
            "dot_auc_0_500_unfiltered_m0": dot_obj["_auc_test_m0"],
            "strongest_dense_cal_arm": strongest_dense_cal,
            "strongest_dense_cal_auc_0_500_unfiltered_m0": riv_cal_obj["_auc_test_m0"],
            "dot_minus_strongest_dense_cal_auc_unfiltered_m0_pts": m0_diff,
            "paired_bootstrap_ci95_unfiltered_m0_pts": m0_ci95,
            "dot_midpoint_paired_em_unfiltered_m0": dot_m0_mid,
            "strongest_dense_cal_midpoint_paired_em_unfiltered_m0": riv_m0_mid,
        }

    vs_each_dense: Dict[str, Dict] = {}
    for da in dense_candidates:
        d_obj = selected_test[da]
        ad, aci = _paired_bootstrap_ci(dot_obj["_pair_auc_test"], d_obj["_pair_auc_test"])
        step_diffs: Dict[str, Dict] = {}
        for st_check in sorted({100, 200, 500, int(midpoint_step)}):
            sk = f"heal_{st_check}"
            if sk in dot_obj["curve"] and sk in d_obj["curve"]:
                pa = np.asarray(dot_obj["curve"][sk]["per_pair_both_correct"], dtype=np.float64) * 100.0
                pb = np.asarray(d_obj["curve"][sk]["per_pair_both_correct"], dtype=np.float64) * 100.0
                sd, sci = _paired_bootstrap_ci(pa, pb, seed=2027 + st_check)
                step_diffs[str(st_check)] = {"diff_paired_em": sd, "ci95": sci}
        vs_each_dense[da] = {
            "specialist_valid_ge_85": bool(specialist_gate_by_arm[da]["passes_a2_ge_85"]),
            "cal_auc_0_500": d_obj["_auc_cal"],
            "test_auc_0_500": d_obj["_auc_test"],
            "test_unfiltered_m0_auc_0_500": d_obj["_auc_test_m0"],
            "auc_diff_pts": ad,
            "auc_ci95": aci,
            "step_diffs": step_diffs,
        }

    def _classify_seed_ci(ci_bounds: Sequence[float], rival_passes_a2: bool) -> str:
        if not core_task_valid:
            return "SEED_INVALID_TASK"
        if not rival_passes_a2:
            return "SEED_INCONCLUSIVE_MAX_RIVAL_FAILED_A2"
        if float(ci_bounds[0]) > 0.0:
            return "SEED_CI_GT_0"
        if float(ci_bounds[1]) < 0.0:
            return "SEED_CI_LT_0"
        return "SEED_CI_CONTAINS_0"

    seed_label = _classify_seed_ci(auc_ci95, max_rival_cal_passes_a2)
    seed_label_test_max = _classify_seed_ci(auc_ci95_tmax, max_rival_test_passes_a2)
    near_equiv = bool(
        core_task_valid
        and max_rival_cal_passes_a2
        and float(auc_ci95[0]) >= -float(equiv_band_pts)
        and float(auc_ci95[1]) <= float(equiv_band_pts)
    )

    # Optional `--seam-only` summary if seam reports were supplied (`69_review_p1c.md` M9)
    seam_summary: Dict[str, Dict] = {}
    if seam_reports:
        seam_by_arm: Dict[str, List[Dict]] = {}
        for sr in seam_reports:
            if int(sr["seed"]) == seed and sr.get("seam_only", False):
                c_curve = sr["cal_curve"] if "cal_curve" in sr else sr["curve"]
                t_curve = sr["test_curve"] if "test_curve" in sr else sr["curve"]
                c_auc, _, _ = compute_curve_auc_and_pair_scores(c_curve, horizon=auc_horizon)
                t_auc, _, _ = compute_curve_auc_and_pair_scores(t_curve, horizon=auc_horizon)
                seam_by_arm.setdefault(str(sr["arm"]), []).append(
                    {
                        "lr": float(sr["lr"]),
                        "cal_auc": c_auc,
                        "test_auc": t_auc,
                        "test_mid_paired_em": t_curve.get(mid_key, {}).get("paired_em"),
                    }
                )
        for arm_s, s_cands in seam_by_arm.items():
            w_s = sorted(s_cands, key=lambda x: (float(x["cal_auc"]), -float(x["lr"])))[-1]
            seam_summary[arm_s] = {
                "lr_star_cal": w_s["lr"],
                "cal_auc_0_500": w_s["cal_auc"],
                "test_auc_0_500": w_s["test_auc"],
                "test_midpoint_paired_em": w_s["test_mid_paired_em"],
            }

    cost_ms_by_arm: Dict[str, Dict] = {}
    for arm_s, r_tr in sorted(tr_by_arm.items()):
        cost_ms_by_arm[arm_s] = {
            "n_params": r_tr.get("n_params"),
            "pretrain_ms_per_step": r_tr.get("timed_200_ms_per_step_pretrain", r_tr.get("timed_200_ms_per_step")),
            "finetune_ms_per_step": r_tr.get("timed_200_ms_per_step_finetune"),
            "heal_train_ms_per_step": selected_test[arm_s].get("heal_train_ms_per_step") if arm_s in selected_test else None,
            "heal_total_seconds": selected_test[arm_s].get("heal_seconds") if arm_s in selected_test else None,
        }

    # Legacy stacked gate (`>= 50` steps earlier to 50% EM AND `>= +10` pts at midpoint with `CI > 0`) kept for reference
    dot_f50 = dot_obj.get("first_step_paired_em_ge_50")
    dense_f50s = [
        selected_test[da].get("first_step_paired_em_ge_50")
        for da in dense_candidates
        if selected_test[da].get("first_step_paired_em_ge_50") is not None
    ]
    earliest_dense_f50 = min(dense_f50s) if dense_f50s else None
    earlier_by_50 = bool(
        dot_f50 is not None and (earliest_dense_f50 is None or (earliest_dense_f50 - dot_f50) >= 50)
    )
    mid_vs_strongest = vs_each_dense[strongest_dense_cal]["step_diffs"].get(
        str(midpoint_step), {"diff_paired_em": 0.0, "ci95": [-1.0, -1.0]}
    )
    legacy_mid_10 = bool(float(mid_vs_strongest["diff_paired_em"]) >= 10.0 and float(mid_vs_strongest["ci95"][0]) > 0.0)
    legacy_pass = bool(core_task_valid and max_rival_cal_passes_a2 and earlier_by_50 and legacy_mid_10)

    return {
        "mode": "compare_heal",
        "dot_arm": dot_arm,
        "seed": seed,
        "grading_protocol": "R57_69_per_seed_CI_classification_cal_selected_max_dense_rival",
        "seed_label": seed_label,
        "verdict": seed_label,
        "near_equivalent_within_1p5_auc": near_equiv,
        "equivalence_band_pts": float(equiv_band_pts),
        "equivalence_label": "GAN_NHU_NGANG_NHAU_WITHIN_1P5_AUC" if near_equiv else None,
        "equivalence_label_vi": "gần như ngang nhau" if near_equiv else None,
        "single_seed_note": (
            "On s0 alone, SEED_CI_GT_0 only opens confirmation seeds s1-s2; run --aggregate across seeds for final verdict."
            if seed == 0
            else "Combine per-seed compare JSONs via --aggregate for multi-seed verdict."
        ),
        "task_validity": {
            "core_task_valid": core_task_valid,
            "all_valid": bool(core_task_valid and max_rival_cal_passes_a2),
            "joint_oracle_d6_single_em": oracle_em,
            "oracle_ge_85": oracle_ok,
            "dot_specialists_ge_85": dot_spec_ok,
            "specialist_gate_by_arm": specialist_gate_by_arm,
            "dense_arms_in_rival_pool": dense_candidates,
            "dense_arms_passing_a2_ge_85": valid_dense,
            "max_rival_cal_arm": strongest_dense_cal,
            "max_rival_cal_passes_a2": max_rival_cal_passes_a2,
            "max_rival_test_arm": strongest_dense_test,
            "max_rival_test_passes_a2": max_rival_test_passes_a2,
            "decode_reencode_max_paired_em_by_arm": decode_max_by_arm,
            "max_decode_reencode_paired_em": max_dec_re,
            "decode_reencode_le_35": dec_re_ok,
            "pre_midpoint_max_over_lr_grid_by_arm": pre_mid_max_by_arm,
            "pre_midpoint_at_cal_lr_star_by_arm": pre_mid_at_cal_star_by_arm,
            "pre_midpoint_by_arm_and_lr": pre_mid_by_arm_lr_table,
            "max_pre_midpoint_paired_em": max_pre_mid,
            "pre_midpoint_lt_5": pre_ok,
        },
        "primary_auc_comparison": {
            "rival_selection": "cal_auc_0_500_over_all_dense_arms",
            "auc_horizon": int(auc_horizon),
            "dot_auc_0_500": dot_obj["_auc_test"],
            "strongest_dense_arm": strongest_dense_cal,
            "strongest_dense_cal_auc_0_500": riv_cal_obj["_auc_cal"],
            "strongest_dense_auc_0_500": riv_cal_obj["_auc_test"],
            "strongest_dense_passes_a2": max_rival_cal_passes_a2,
            "dot_minus_strongest_dense_auc_pts": auc_diff,
            "paired_bootstrap_ci95_pts": auc_ci95,
            "dot_first_step_ge_50": dot_f50,
            "earliest_dense_first_step_ge_50": earliest_dense_f50,
            "midpoint_step": int(midpoint_step),
            "midpoint_vs_strongest_dense": mid_vs_strongest,
        },
        "secondary_test_max_dense_comparison": {
            "rival_selection": "post_hoc_test_max_auc_0_500_over_all_dense_arms",
            "seed_label": seed_label_test_max,
            "strongest_dense_test_arm": strongest_dense_test,
            "strongest_dense_test_passes_a2": max_rival_test_passes_a2,
            "strongest_dense_test_auc_0_500": riv_test_obj["_auc_test"],
            "dot_minus_strongest_dense_test_auc_pts": auc_diff_tmax,
            "paired_bootstrap_ci95_pts": auc_ci95_tmax,
        },
        "secondary_unfiltered_m0_comparison": unfiltered_m0_comparison,
        "seam_only_linear_stitch_summary": seam_summary or None,
        "grid_edge_warnings": grid_edge_warnings,
        "cost_ms_per_step_by_arm": cost_ms_by_arm,
        "legacy_stacked_gate_for_reference": {
            "earlier_to_50pct_by_ge_50_steps": earlier_by_50,
            "midpoint_lead_ge_10pts_and_ci_gt_0": legacy_mid_10,
            "passes_legacy_stacked_gate": legacy_pass,
        },
        "lr_selection_by_arm": lr_selection_summary,
        "dot_vs_each_dense_arm": vs_each_dense,
        "pair_auc_diff_vectors_for_aggregate": {
            "cal_selected_rival": [round(float(x), 4) for x in (dot_obj["_pair_auc_test"] - riv_cal_obj["_pair_auc_test"])],
            "test_max_rival": [round(float(x), 4) for x in (dot_obj["_pair_auc_test"] - riv_test_obj["_pair_auc_test"])],
            "unfiltered_m0_cal_rival": pair_diff_vec_m0,
        },
    }


def aggregate_p1c_seeds(
    seed_compare_reports: Sequence[Dict],
    equiv_band_pts: float = 1.5,
) -> Dict:
    """Multi-seed aggregator (`68_codex.md` §4 + `69_review_p1c.md` S2 & M7):
      - `PROMISING` ('có triển vọng') iff `CI_low > 0` (`SEED_CI_GT_0`) on MORE THAN HALF the seeds AND NO seed has `CI_high < 0`;
      - `NEGATIVE` ('âm') iff `CI_high < 0` (`SEED_CI_LT_0`) on AT LEAST 2 seeds;
      - `INCONCLUSIVE` ('chưa phân định') otherwise (including single-seed runs where `s0` `CI_low > 0` only opens `s1-s2`);
      - Pre-registered near-equivalence label `'gần như ngang nhau'` (`GAN_NHU_NGANG_NHAU_WITHIN_1P5_AUC`) when the
        multi-seed 95% CI lies wholly within `[-equiv_band_pts, +equiv_band_pts]` (`±1.5` AUC pts)."""
    if not seed_compare_reports:
        raise ValueError("--aggregate requires at least one per-seed --compare-heal JSON report!")
    seen_seeds = set()
    reps = sorted(seed_compare_reports, key=lambda r: int(r["seed"]))
    for r in reps:
        if r.get("mode") != "compare_heal":
            raise ValueError(f"--aggregate expected mode='compare_heal', got {r.get('mode')!r}")
        s = int(r["seed"])
        if s in seen_seeds:
            raise ValueError(f"Duplicate seed {s} passed to --aggregate!")
        seen_seeds.add(s)

    n_seeds = len(reps)
    labels = [str(r["seed_label"]) for r in reps]
    n_invalid = sum(lb == "SEED_INVALID_TASK" for lb in labels)
    n_inconc_a2 = sum(lb == "SEED_INCONCLUSIVE_MAX_RIVAL_FAILED_A2" for lb in labels)
    n_gt_0 = sum(lb == "SEED_CI_GT_0" for lb in labels)
    n_lt_0 = sum(lb == "SEED_CI_LT_0" for lb in labels)
    n_contains_0 = sum(lb == "SEED_CI_CONTAINS_0" for lb in labels)

    raw_any_ci_high_lt_0 = any(
        float(r["primary_auc_comparison"]["paired_bootstrap_ci95_pts"][1]) < 0.0 for r in reps
    )

    if n_invalid > 0:
        verdict = "INVALID_TASK_PRECONDITION_FAILED"
        verdict_vi = "bài không hợp lệ"
    elif n_seeds < 2:
        verdict = "INCONCLUSIVE_SINGLE_SEED_ONLY_OPENS_S1_S2" if n_gt_0 == 1 else "INCONCLUSIVE_SINGLE_SEED"
        verdict_vi = "chưa phân định (1 seed chỉ dùng để mở s1-s2)"
    elif n_gt_0 > (n_seeds / 2.0) and n_lt_0 == 0 and not raw_any_ci_high_lt_0:
        verdict = "PROMISING"
        verdict_vi = "có triển vọng"
    elif n_lt_0 >= 2:
        verdict = "NEGATIVE"
        verdict_vi = "âm"
    else:
        verdict = "INCONCLUSIVE"
        verdict_vi = "chưa phân định"

    per_seed_rows: List[Dict] = []
    cal_vecs: List[np.ndarray] = []
    tmax_vecs: List[np.ndarray] = []
    m0_vecs: List[np.ndarray] = []
    all_edge_warnings: List[str] = []

    for r in reps:
        p = r["primary_auc_comparison"]
        tm = r.get("secondary_test_max_dense_comparison", {})
        m0 = r.get("secondary_unfiltered_m0_comparison")
        pvecs = r.get("pair_auc_diff_vectors_for_aggregate", {})
        if pvecs.get("cal_selected_rival") is not None:
            cal_vecs.append(np.asarray(pvecs["cal_selected_rival"], dtype=np.float64))
        if pvecs.get("test_max_rival") is not None:
            tmax_vecs.append(np.asarray(pvecs["test_max_rival"], dtype=np.float64))
        if pvecs.get("unfiltered_m0_cal_rival") is not None:
            m0_vecs.append(np.asarray(pvecs["unfiltered_m0_cal_rival"], dtype=np.float64))
        for w in r.get("grid_edge_warnings", []):
            all_edge_warnings.append(f"s{r['seed']}: {w}")

        per_seed_rows.append(
            {
                "seed": int(r["seed"]),
                "seed_label": r["seed_label"],
                "near_equivalent_within_1p5_auc": bool(r.get("near_equivalent_within_1p5_auc", False)),
                "dot_auc_0_500": float(p["dot_auc_0_500"]),
                "strongest_dense_cal_arm": p["strongest_dense_arm"],
                "strongest_dense_cal_auc_0_500": float(p["strongest_dense_auc_0_500"]),
                "auc_diff_pts": float(p["dot_minus_strongest_dense_auc_pts"]),
                "ci95_pts": list(p["paired_bootstrap_ci95_pts"]),
                "test_max_dense_arm": tm.get("strongest_dense_test_arm"),
                "test_max_auc_diff_pts": tm.get("dot_minus_strongest_dense_test_auc_pts"),
                "test_max_ci95_pts": tm.get("paired_bootstrap_ci95_pts"),
                "unfiltered_m0_auc_diff_pts": (
                    m0.get("dot_minus_strongest_dense_cal_auc_unfiltered_m0_pts") if m0 else None
                ),
                "unfiltered_m0_ci95_pts": m0.get("paired_bootstrap_ci95_unfiltered_m0_pts") if m0 else None,
            }
        )

    mean_dot_auc = round(float(np.mean([x["dot_auc_0_500"] for x in per_seed_rows])), 4)
    mean_riv_auc = round(float(np.mean([x["strongest_dense_cal_auc_0_500"] for x in per_seed_rows])), 4)
    if len(cal_vecs) == n_seeds:
        mean_diff, mean_ci95 = _stratified_multiseed_bootstrap_ci(cal_vecs, seed=2027)
    else:
        mean_diff = round(float(np.mean([x["auc_diff_pts"] for x in per_seed_rows])), 4)
        mean_ci95 = [
            round(float(min(x["ci95_pts"][0] for x in per_seed_rows)), 4),
            round(float(max(x["ci95_pts"][1] for x in per_seed_rows)), 4),
        ]

    if len(tmax_vecs) == n_seeds:
        tmax_mean_diff, tmax_mean_ci95 = _stratified_multiseed_bootstrap_ci(tmax_vecs, seed=2028)
    else:
        tmax_mean_diff, tmax_mean_ci95 = None, None

    if len(m0_vecs) == n_seeds and n_seeds > 0:
        m0_mean_diff, m0_mean_ci95 = _stratified_multiseed_bootstrap_ci(m0_vecs, seed=2029)
    else:
        m0_mean_diff, m0_mean_ci95 = None, None

    pooled_ci_within_band = bool(
        n_invalid == 0
        and n_inconc_a2 == 0
        and float(mean_ci95[0]) >= -float(equiv_band_pts)
        and float(mean_ci95[1]) <= float(equiv_band_pts)
    )
    all_seeds_ci_within_band = bool(
        n_invalid == 0
        and n_inconc_a2 == 0
        and all(
            float(x["ci95_pts"][0]) >= -float(equiv_band_pts) and float(x["ci95_pts"][1]) <= float(equiv_band_pts)
            for x in per_seed_rows
        )
    )

    # Aggregate ms/step cost across seeds per arm
    all_cost_arms = sorted({a for r in reps for a in r.get("cost_ms_per_step_by_arm", {}).keys()})
    cost_summary: Dict[str, Dict] = {}
    for arm_s in all_cost_arms:
        pre_vals = [
            float(r["cost_ms_per_step_by_arm"][arm_s]["pretrain_ms_per_step"])
            for r in reps
            if r.get("cost_ms_per_step_by_arm", {}).get(arm_s, {}).get("pretrain_ms_per_step") is not None
        ]
        ft_vals = [
            float(r["cost_ms_per_step_by_arm"][arm_s]["finetune_ms_per_step"])
            for r in reps
            if r.get("cost_ms_per_step_by_arm", {}).get(arm_s, {}).get("finetune_ms_per_step") is not None
        ]
        hl_vals = [
            float(r["cost_ms_per_step_by_arm"][arm_s]["heal_train_ms_per_step"])
            for r in reps
            if r.get("cost_ms_per_step_by_arm", {}).get(arm_s, {}).get("heal_train_ms_per_step") is not None
        ]
        n_par = next(
            (
                r["cost_ms_per_step_by_arm"][arm_s].get("n_params")
                for r in reps
                if arm_s in r.get("cost_ms_per_step_by_arm", {})
            ),
            None,
        )
        cost_summary[arm_s] = {
            "n_params": n_par,
            "mean_pretrain_ms_per_step": round(float(np.mean(pre_vals)), 3) if pre_vals else None,
            "mean_finetune_ms_per_step": round(float(np.mean(ft_vals)), 3) if ft_vals else None,
            "mean_heal_train_ms_per_step": round(float(np.mean(hl_vals)), 3) if hl_vals else None,
        }

    return {
        "mode": "aggregate_seeds",
        "seeds": [int(r["seed"]) for r in reps],
        "n_seeds": n_seeds,
        "verdict": verdict,
        "verdict_vi": verdict_vi,
        "equivalence_band_pts": float(equiv_band_pts),
        "near_equivalent_within_1p5_auc": pooled_ci_within_band,
        "all_individual_seed_cis_within_1p5_auc": all_seeds_ci_within_band,
        "equivalence_label": "GAN_NHU_NGANG_NHAU_WITHIN_1P5_AUC" if pooled_ci_within_band else None,
        "equivalence_label_vi": "gần như ngang nhau" if pooled_ci_within_band else None,
        "seed_label_counts": {
            "SEED_CI_GT_0": n_gt_0,
            "SEED_CI_CONTAINS_0": n_contains_0,
            "SEED_CI_LT_0": n_lt_0,
            "SEED_INCONCLUSIVE_MAX_RIVAL_FAILED_A2": n_inconc_a2,
            "SEED_INVALID_TASK": n_invalid,
        },
        "primary_multiseed_auc_summary": {
            "mean_dot_auc_0_500": mean_dot_auc,
            "mean_strongest_dense_cal_auc_0_500": mean_riv_auc,
            "mean_dot_minus_strongest_dense_auc_pts": mean_diff,
            "stratified_paired_bootstrap_ci95_pts": mean_ci95,
        },
        "secondary_test_max_multiseed_summary": {
            "mean_dot_minus_test_max_dense_auc_pts": tmax_mean_diff,
            "stratified_paired_bootstrap_ci95_pts": tmax_mean_ci95,
        },
        "secondary_unfiltered_m0_multiseed_summary": {
            "mean_dot_minus_strongest_dense_cal_auc_unfiltered_m0_pts": m0_mean_diff,
            "stratified_paired_bootstrap_ci95_pts": m0_mean_ci95,
        },
        "per_seed_auc_comparisons": per_seed_rows,
        "cost_ms_per_step_summary": cost_summary,
        "grid_edge_warnings": all_edge_warnings,
    }


# -----------------------------------------------------------------------------
# 6. CPU Unit Tests & Fast CPU End-to-End Smoke Runner
# -----------------------------------------------------------------------------

class P1cPhase16CPUTests(unittest.TestCase):
    def test_simulator_volume_preserving_inverse_split_disjointness_and_7_oracle_ceilings(self):
        tr_a = {tuple(x.tolist()) for x in _RULE_A_TABLES["train"]}
        ca_a = {tuple(x.tolist()) for x in _RULE_A_TABLES["cal"]}
        te_a = {tuple(x.tolist()) for x in _RULE_A_TABLES["test"]}
        self.assertEqual(len(tr_a & ca_a), 0)
        self.assertEqual(len(tr_a & te_a), 0)
        self.assertEqual(len(ca_a & te_a), 0)

        sim = evaluate_simulator_decode_reencode_ceilings(n_test_pairs=256, data_seed=20270101)
        self.assertLess(sim["volume_preserving_inverse_max_err_rad"]["step_A"], 1e-11)
        self.assertLess(sim["volume_preserving_inverse_max_err_rad"]["step_B"], 1e-11)
        self.assertGreaterEqual(sim["non_commutativity_3A3B_vs_3B3A_pct"], 98.0)
        self.assertEqual(sim["exact_continuous_latent_3A_to_3B_sanity"]["single_em"], 100.0)
        ceilings = sim["oracle_decode_reencode_ceilings"]
        self.assertIn("oracle_exact_theta_omega_reencode_token64", ceilings)
        self.assertIn("oracle_q8_center_exact_omega", ceilings)
        self.assertEqual(len(ceilings), 7)
        self.assertLessEqual(sim["max_oracle_decode_reencode_single_em"], 15.0)
        self.assertTrue(sim["passes_oracle_decode_reencode_le_15pct_gate"])

        # Determinism check (both filtered default and unfiltered margin=0)
        ds1 = generate_p1c_dataset("composed", "cal", 16, seed=99, paired_perturbation=True)
        ds2 = generate_p1c_dataset("composed", "cal", 16, seed=99, paired_perturbation=True)
        self.assertTrue(np.array_equal(ds1["tokens"], ds2["tokens"]))
        self.assertTrue(np.array_equal(ds1["target_final"], ds2["target_final"]))
        ds_m0 = generate_p1c_dataset("composed", "test", 16, seed=99, paired_perturbation=True, boundary_margin_deg=0.0)
        self.assertEqual(ds_m0["tokens"].shape, (32, 32))

    def test_shared_init_single_pass_heal_5arm_decode_probe_s1_m3_s2_aggregate(self):
        arms = ("dot_elastic", "dot_tin_only", "chen_scalar", "dense_inject", "dense_norm", "dense_jitter")
        models = {}
        for a in arms:
            torch.manual_seed(77)
            models[a] = Reg16ElasticBackbone(Reg16Config(arm=a, d=32, heads=4, head_dim=8, ff=64))
        sd_ref = dict(models["dense_norm"].named_parameters())
        for a in arms:
            sd_cur = dict(models[a].named_parameters())
            for k in sd_ref:
                self.assertEqual(float((sd_cur[k].detach() - sd_ref[k].detach()).abs().max()), 0.0)
            models[a].freeze_outer_shell_for_finetune()
            for n, p in models[a].named_parameters():
                self.assertEqual(p.requires_grad, n.startswith("macros."))

        # End-to-end mini pipeline across all 6 arms -> single-run cal+test+m0 heal (spec & pre on same LR grid)
        # + 5-arm decode-reencode (with 2-LR cal-selected bridge + exact-sim state probe) -> compare-heal
        with tempfile.TemporaryDirectory() as tmp:
            tr_reps, spec_heals, pre_heals, seam_heals, dec_reps = [], [], [], [], []
            for a in ("dot_elastic", "dot_tin_only", "chen_scalar", "dense_inject", "dense_norm", "joint_oracle_d6"):
                ck = os.path.join(tmp, f"{a}_s0.pt") if a != "joint_oracle_d6" else ""
                rep = train_and_evaluate_p1c(
                    arm=a, seed=0, pretrain_steps=3, finetune_steps=2, batch_size=8,
                    n_cal_items=8, n_test_items=8, d=32, heads=4, head_dim=8, ff=64,
                    ckpt_out=ck, device_str="cpu",
                )
                tr_reps.append(rep)
                if a != "joint_oracle_d6":
                    for lr_v in (1e-3, 3e-3):
                        hl = run_fixed_path_healing(
                            ck, steps_str="2,4", lr=lr_v, n_eval_pairs=8, batch_size=8, auc_horizon=4, device_str="cpu"
                        )
                        self.assertIn("cal_curve", hl)
                        self.assertIn("test_curve", hl)
                        self.assertIn("test_unfiltered_m0_curve", hl)
                        spec_heals.append(hl)
                        pre_heals.append(
                            run_fixed_path_healing(
                                ck, source="pre", steps_str="2,4", lr=lr_v, n_eval_pairs=8,
                                batch_size=8, auc_horizon=4, device_str="cpu",
                            )
                        )
                    seam_heals.append(
                        run_fixed_path_healing(
                            ck, seam_only=True, steps_str="2,4", lr=2e-3, n_eval_pairs=8,
                            batch_size=8, auc_horizon=4, device_str="cpu",
                        )
                    )
                    dec_r = evaluate_neural_decode_reencode(
                        ck, eval_split="test", bridge_steps=2, batch_size=8,
                        lrs=(1e-3, 3e-3), n_eval_pairs=8, device_str="cpu",
                    )
                    self.assertIn("learned_soft_logit_mlp_bridge", dec_r["methods"])
                    self.assertIn("probe_logits_a_to_state_exact_sim3b", dec_r["methods"])
                    self.assertIn("methods_test_unfiltered_m0", dec_r)
                    dec_reps.append(dec_r)

            cmp0 = compare_p1c_healing_suite(
                tr_reps,
                pre_test_reports=pre_heals,
                decode_reencode_reports=dec_reps,
                heal_combined_reports=spec_heals,
                seam_reports=seam_heals,
                auc_horizon=4,
                midpoint_step=4,
            )
            self.assertIn("seed_label", cmp0)
            self.assertIn("secondary_test_max_dense_comparison", cmp0)
            self.assertIsNotNone(cmp0["secondary_unfiltered_m0_comparison"])
            self.assertIsNotNone(cmp0["seam_only_linear_stitch_summary"])
            self.assertTrue(len(cmp0["grid_edge_warnings"]) > 0)  # 2-point grid always hits an edge (M6 check!)
            self.assertEqual(cmp0["dot_arm"], "dot_elastic")
            # Codex R57/72: the same suite graded for dot_tin_only must use dot_tin_only's own a2 gate and AUC.
            cmp_tin = compare_p1c_healing_suite(
                tr_reps,
                pre_test_reports=pre_heals,
                decode_reencode_reports=dec_reps,
                heal_combined_reports=spec_heals,
                seam_reports=seam_heals,
                auc_horizon=4,
                midpoint_step=4,
                dot_arm="dot_tin_only",
            )
            self.assertEqual(cmp_tin["dot_arm"], "dot_tin_only")
            tin_tr = [r for r in tr_reps if r["arm"] == "dot_tin_only"][0]
            self.assertEqual(cmp_tin["task_validity"]["dot_specialists_ge_85"], bool(tin_tr["specialists_ge_85_single_em"]))

            # S1 + M3 + S2 + M7 synthetic verification:
            # Build valid task reports where `dense_norm` has highest `cal` AUC (`80`) and fails `a2` (`70% < 85%`),
            # while `chen_scalar` passes `a2` (`95%`) with lower `cal` AUC (`55`), and DOT has `AUC = 70`:
            # S1 MUST keep `dense_norm` as the max rival and label the seed `SEED_INCONCLUSIVE_MAX_RIVAL_FAILED_A2`!
            tr_syn = copy.deepcopy(tr_reps)
            for r in tr_syn:
                if r["arm"] == "joint_oracle_d6":
                    r["joint_composed_d6_test"]["single_em"] = 96.0
                else:
                    r["specialist_A_3step_single_em"] = 95.0
                    r["specialist_B_3step_single_em"] = 70.0 if r["arm"] == "dense_norm" else 95.0
                    r["specialists_ge_85_single_em"] = r["arm"] != "dense_norm"

            def _mk_curve(vec01: List[int]) -> Dict[str, Dict]:
                pem = round(100.0 * float(np.mean(vec01)), 2)
                pt = {"nll": 0.1, "per_reg_acc_pct": pem, "single_em": pem, "paired_em": pem, "per_pair_both_correct": vec01}
                return {"heal_0": copy.deepcopy(pt), "heal_2": copy.deepcopy(pt), "heal_4": copy.deepcopy(pt)}

            spec_syn, pre_syn, dec_syn = [], [], []
            for a in ("dot_elastic", "dot_tin_only", "chen_scalar", "dense_inject", "dense_norm"):
                for lr_v in (1e-3, 2e-3, 4e-3):
                    is_mid = abs(lr_v - 2e-3) < 1e-9
                    if a == "dense_norm":
                        v_cal = [1] * 14 + [0] * 2 if is_mid else [1] * 8 + [0] * 8
                        v_tst = [1] * 14 + [0] * 2
                    elif a == "dot_elastic":
                        v_cal = [1] * 12 + [0] * 4 if is_mid else [1] * 8 + [0] * 8
                        v_tst = [1] * 12 + [0] * 4
                    else:
                        v_cal = [1] * 9 + [0] * 7 if is_mid else [1] * 6 + [0] * 10
                        v_tst = [1] * 9 + [0] * 7
                    spec_syn.append(
                        {
                            "arm": a, "seed": 0, "source": "spec", "seam_only": False, "lr": lr_v,
                            "cal_curve": _mk_curve(v_cal), "test_curve": _mk_curve(v_tst),
                            "test_unfiltered_m0_curve": _mk_curve(v_tst),
                            "test_first_step_paired_em_ge_50": 2, "heal_train_ms_per_step": 10.0, "heal_seconds": 0.2,
                        }
                    )
                    pre_syn.append(
                        {
                            "arm": a, "seed": 0, "source": "pre", "seam_only": False, "lr": lr_v,
                            "cal_curve": _mk_curve([0] * 16), "test_curve": _mk_curve([0] * 16),
                        }
                    )
                dec_syn.append({"arm": a, "seed": 0, "max_decode_reencode_paired_em": 0.0, "cal_selection": {"grid_edge_warnings": []}})

            cmp_s1 = compare_p1c_healing_suite(
                tr_syn, pre_test_reports=pre_syn, decode_reencode_reports=dec_syn,
                heal_combined_reports=spec_syn, auc_horizon=4, midpoint_step=4,
            )
            self.assertEqual(cmp_s1["primary_auc_comparison"]["strongest_dense_arm"], "dense_norm")
            self.assertEqual(cmp_s1["seed_label"], "SEED_INCONCLUSIVE_MAX_RIVAL_FAILED_A2")
            self.assertEqual(len(cmp_s1["grid_edge_warnings"]), 0)  # interior LR*=2e-3 in {1e-3, 2e-3, 4e-3}

            # Verify multi-seed `--aggregate` rules (S2 + M7):
            def _stub_seed_cmp(s: int, label: str, diff_val: float, ci_lo: float, ci_hi: float) -> Dict:
                c = copy.deepcopy(cmp_s1)
                c["seed"] = s
                c["seed_label"] = label
                c["verdict"] = label
                c["near_equivalent_within_1p5_auc"] = bool(ci_lo >= -1.5 and ci_hi <= 1.5)
                c["primary_auc_comparison"]["dot_minus_strongest_dense_auc_pts"] = diff_val
                c["primary_auc_comparison"]["paired_bootstrap_ci95_pts"] = [ci_lo, ci_hi]
                c["pair_auc_diff_vectors_for_aggregate"]["cal_selected_rival"] = [diff_val] * 64
                c["pair_auc_diff_vectors_for_aggregate"]["test_max_rival"] = [diff_val] * 64
                c["pair_auc_diff_vectors_for_aggregate"]["unfiltered_m0_cal_rival"] = [diff_val] * 64
                return c

            # 1) Single-seed s0 GT_0 -> opens s1-s2 (NOT final PROMISING!)
            agg_1 = aggregate_p1c_seeds([_stub_seed_cmp(0, "SEED_CI_GT_0", 4.0, 1.5, 6.5)])
            self.assertEqual(agg_1["verdict"], "INCONCLUSIVE_SINGLE_SEED_ONLY_OPENS_S1_S2")

            # 2) 2/3 seeds GT_0 and 0 seeds LT_0 -> PROMISING
            agg_prom = aggregate_p1c_seeds([
                _stub_seed_cmp(0, "SEED_CI_GT_0", 4.0, 1.5, 6.5),
                _stub_seed_cmp(1, "SEED_CI_GT_0", 3.2, 0.8, 5.6),
                _stub_seed_cmp(2, "SEED_CI_CONTAINS_0", 0.5, -1.0, 2.0),
            ])
            self.assertEqual(agg_prom["verdict"], "PROMISING")

            # 3) 2/3 seeds GT_0 but 1 seed LT_0 -> INCONCLUSIVE (violates "no seed CI_high < 0")
            agg_mixed = aggregate_p1c_seeds([
                _stub_seed_cmp(0, "SEED_CI_GT_0", 4.0, 1.5, 6.5),
                _stub_seed_cmp(1, "SEED_CI_GT_0", 3.2, 0.8, 5.6),
                _stub_seed_cmp(2, "SEED_CI_LT_0", -3.0, -5.5, -0.5),
            ])
            self.assertEqual(agg_mixed["verdict"], "INCONCLUSIVE")

            # 4) >= 2 seeds LT_0 -> NEGATIVE
            agg_neg = aggregate_p1c_seeds([
                _stub_seed_cmp(0, "SEED_CI_LT_0", -3.5, -6.0, -1.0),
                _stub_seed_cmp(1, "SEED_CI_LT_0", -2.8, -5.0, -0.6),
                _stub_seed_cmp(2, "SEED_CI_CONTAINS_0", -0.4, -2.0, 1.2),
            ])
            self.assertEqual(agg_neg["verdict"], "NEGATIVE")

            # 5) M7 near-equivalence within ±1.5 AUC pts -> 'gần như ngang nhau'
            agg_eq = aggregate_p1c_seeds([
                _stub_seed_cmp(0, "SEED_CI_CONTAINS_0", 0.2, -0.6, 1.0),
                _stub_seed_cmp(1, "SEED_CI_CONTAINS_0", -0.1, -0.8, 0.6),
                _stub_seed_cmp(2, "SEED_CI_CONTAINS_0", 0.1, -0.7, 0.9),
            ])
            self.assertEqual(agg_eq["verdict"], "INCONCLUSIVE")
            self.assertTrue(agg_eq["near_equivalent_within_1p5_auc"])
            self.assertEqual(agg_eq["equivalence_label"], "GAN_NHU_NGANG_NHAU_WITHIN_1P5_AUC")
            self.assertEqual(agg_eq["equivalence_label_vi"], "gần như ngang nhau")


def run_cpu_smoke() -> Dict:
    """Fast CPU smoke verifying exact `d = 256` parameter counts, simulator Oracle ceilings (`1,024` test pairs),
    and a short `d = 64` learnability + soft-decode + healing AUC check."""
    t0 = time.time()
    sim = evaluate_simulator_decode_reencode_ceilings(n_test_pairs=1024, data_seed=20270101)
    param_counts_d256 = {
        arm: sum(p.numel() for p in Reg16ElasticBackbone(Reg16Config(arm=arm)).parameters() if p.requires_grad)
        for arm in ("dot_elastic", "dot_tin_only", "chen_scalar", "dense_inject", "dense_norm", "joint_oracle_d6")
    }
    with tempfile.TemporaryDirectory() as tmp:
        ck = os.path.join(tmp, "dot_smoke.pt")
        rep = train_and_evaluate_p1c(
            arm="dot_elastic", seed=0, pretrain_steps=120, finetune_steps=120, batch_size=64,
            n_cal_items=64, n_test_items=64, d=64, heads=4, head_dim=16, ff=192,
            ckpt_out=ck, device_str="cpu",
        )
        dec = evaluate_neural_decode_reencode(
            ck, eval_split="cal", bridge_steps=40, batch_size=64, lrs=(1e-3, 3e-3), n_eval_pairs=64, device_str="cpu"
        )
        hl = run_fixed_path_healing(
            ck, steps_str="20,40", lr=3e-3, eval_split="cal", n_eval_pairs=64, batch_size=64, auc_horizon=40, device_str="cpu"
        )
    return {
        "status": "P1C_PHASE16_CPU_SMOKE_OK",
        "elapsed_sec": round(time.time() - t0, 2),
        "param_counts_d256": param_counts_d256,
        "simulator_check_1024_pairs": sim,
        "mini_smoke_d64": {
            "pretrain_nll": rep["shallow_pretrain_test"]["nll"],
            "spec_A_per_reg_pct": rep["specialist_A_pure3A_test"]["per_reg_acc_pct"],
            "spec_B_per_reg_pct": rep["specialist_B_pure3B_test"]["per_reg_acc_pct"],
            "decode_reencode_methods": dec["methods"],
            "heal_auc_0_40": hl["auc_paired_em_0_500"],
        },
    }


def _load_json_globs(patterns: Sequence[str]) -> List[Dict]:
    out: List[Dict] = []
    for pat in patterns:
        matches = sorted(glob.glob(pat)) or ([pat] if os.path.isfile(pat) else [])
        for p in matches:
            with open(p, "r", encoding="utf-8") as f:
                out.append(json.load(f))
    return out


def _strip_curve_vectors_for_stdout(curve: Dict[str, Dict]) -> Dict[str, Dict]:
    return {
        kk: {q: vv.get(q) for q in ("nll", "per_reg_acc_pct", "single_em", "paired_em")}
        for kk, vv in curve.items()
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="R57 P1'' 16-Oscillator Continuous Phase-Momentum Compositional Merging")
    ap.add_argument("--test", action="store_true", help="Run CPU unit tests")
    ap.add_argument("--sim-check", action="store_true", help="Run 1,024-pair CPU simulator & Oracle decode->re-encode check")
    ap.add_argument("--smoke-cpu", action="store_true", help="Run CPU simulator + d256 param + mini healing/soft-decode smoke")

    ap.add_argument("--train", action="store_true", help="Run 12k + 2x5k training protocol")
    ap.add_argument("--pretrain-only", action="store_true")
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--arm", type=str, default="dot_elastic", choices=ALL_ARMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pretrain-steps", type=int, default=12000)
    ap.add_argument("--finetune-steps", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--ckpt-out", type=str, default="")

    ap.add_argument("--heal-fixed", action="store_true", help="Run built-in single-pass cal+test+unfiltered healing curve")
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--path", type=str, default="A0,A1,A2,B1,B2,B3")
    ap.add_argument("--source", choices=("spec", "pre"), default="spec")
    ap.add_argument("--steps", type=str, default="50,100,150,200,250,300,350,400,450,500,700,1000")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval-split", choices=("cal", "test"), default="test")
    ap.add_argument("--heal-eval-pairs", type=int, default=1024)
    ap.add_argument("--final-loss-only", action="store_true")
    ap.add_argument("--seam-only", action="store_true")
    ap.add_argument("--seam-after-idx", type=int, default=-1)
    ap.add_argument("--auc-horizon", type=int, default=500)

    ap.add_argument("--decode-reencode", action="store_true", help="Evaluate hard + soft + exact-sim state probe decode->re-encode")
    ap.add_argument("--bridge-steps", type=int, default=500)
    ap.add_argument("--lrs", type=str, default="1e-3,2e-3,4e-3,8e-3")
    ap.add_argument("--decode-eval-pairs", type=int, default=1024)

    ap.add_argument("--compare-heal", action="store_true", help="Evaluate per-seed validity + cal-selected max-dense AUC CI")
    ap.add_argument("--dot-arm", type=str, default="dot_elastic", choices=("dot_elastic", "dot_tin_only", "dot_tout_only"), help="DOT arm graded by --compare-heal (Codex R57/72: grade each DOT arm separately)")
    ap.add_argument("--train-jsons", nargs="+", default=[])
    ap.add_argument("--heal-jsons", nargs="+", default=[], help="Single-run healing JSONs containing both cal_curve and test_curve")
    ap.add_argument("--heal-cal-jsons", nargs="+", default=[])
    ap.add_argument("--heal-test-jsons", nargs="+", default=[])
    ap.add_argument("--pre-jsons", nargs="+", default=[], help="--source pre healing JSONs across the full LR grid")
    ap.add_argument("--pre-test-jsons", nargs="+", default=[])
    ap.add_argument("--seam-jsons", nargs="+", default=[], help="Optional --seam-only healing JSONs")
    ap.add_argument("--decode-jsons", nargs="+", default=[])
    ap.add_argument("--midpoint-step", type=int, default=500)
    ap.add_argument("--equiv-band", type=float, default=1.5)

    ap.add_argument("--aggregate", action="store_true", help="Aggregate per-seed --compare-heal JSONs into multi-seed verdict")
    ap.add_argument("--seed-compare-jsons", nargs="+", default=[])

    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    def _emit(obj: Dict, strip_keys_stdout: Tuple[str, ...] = ()) -> None:
        txt_full = json.dumps(obj, indent=2)
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(txt_full + "\n")
            if strip_keys_stdout:
                obj_print = {k: v for k, v in obj.items() if k not in strip_keys_stdout}
                print(json.dumps(obj_print, indent=2))
                return
        print(txt_full)

    if args.train:
        ckpt_p = args.ckpt_out
        if not ckpt_p and args.out and not args.pretrain_only and args.arm != "joint_oracle_d6":
            stem = args.out[:-5] if args.out.endswith(".json") else args.out
            ckpt_p = stem + ".pt"
        rep = train_and_evaluate_p1c(
            arm=args.arm,
            seed=args.seed,
            pretrain_steps=args.pretrain_steps,
            finetune_steps=args.finetune_steps,
            batch_size=args.batch_size,
            pretrain_only=args.pretrain_only,
            stream_fresh_batches=not args.no_stream,
            ckpt_out=ckpt_p,
            device_str=args.device,
        )
        _emit(rep)
        return

    if args.heal_fixed:
        if not args.ckpt:
            raise ValueError("--heal-fixed requires --ckpt PATH")
        rep = run_fixed_path_healing(
            ckpt_path=args.ckpt,
            path_str=args.path,
            source=args.source,
            steps_str=args.steps,
            lr=args.lr,
            eval_split=args.eval_split,
            n_eval_pairs=args.heal_eval_pairs,
            batch_size=args.batch_size,
            final_loss_only=args.final_loss_only,
            seam_only=args.seam_only,
            seam_after_idx=args.seam_after_idx,
            auc_horizon=args.auc_horizon,
            device_str=args.device,
        )
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(rep, f, indent=1)
        curve_keys = {"curve", "cal_curve", "test_curve", "test_unfiltered_m0_curve"}
        print(
            json.dumps(
                {k: (_strip_curve_vectors_for_stdout(v) if k in curve_keys else v) for k, v in rep.items()},
                indent=2,
            ),
            flush=True,
        )
        return

    if args.decode_reencode:
        if not args.ckpt:
            raise ValueError("--decode-reencode requires --ckpt PATH")
        _emit(
            evaluate_neural_decode_reencode(
                ckpt_path=args.ckpt,
                eval_split=args.eval_split,
                bridge_steps=args.bridge_steps,
                batch_size=args.batch_size,
                lrs=_parse_lr_grid(args.lrs),
                n_eval_pairs=args.decode_eval_pairs,
                device_str=args.device,
            )
        )
        return

    if args.compare_heal:
        _emit(
            compare_p1c_healing_suite(
                train_reports=_load_json_globs(args.train_jsons),
                heal_cal_reports=_load_json_globs(args.heal_cal_jsons),
                heal_test_reports=_load_json_globs(args.heal_test_jsons),
                pre_test_reports=_load_json_globs(list(args.pre_jsons) + list(args.pre_test_jsons)),
                decode_reencode_reports=_load_json_globs(args.decode_jsons),
                heal_combined_reports=_load_json_globs(args.heal_jsons),
                seam_reports=_load_json_globs(args.seam_jsons),
                auc_horizon=args.auc_horizon,
                midpoint_step=args.midpoint_step,
                equiv_band_pts=args.equiv_band,
                dot_arm=args.dot_arm,
            ),
            strip_keys_stdout=("pair_auc_diff_vectors_for_aggregate",),
        )
        return

    if args.aggregate:
        _emit(
            aggregate_p1c_seeds(
                seed_compare_reports=_load_json_globs(args.seed_compare_jsons),
                equiv_band_pts=args.equiv_band,
            )
        )
        return

    run_default = not (args.test or args.sim_check or args.smoke_cpu)
    if args.test or run_default:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(P1cPhase16CPUTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        if not res.wasSuccessful():
            raise SystemExit(1)
    if args.sim_check:
        _emit(evaluate_simulator_decode_reencode_ceilings(n_test_pairs=1024))
    if args.smoke_cpu:
        _emit(run_cpu_smoke())


if __name__ == "__main__":
    main()
