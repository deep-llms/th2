"""R57 Item 5 — P1' (`DOT-Elastic-Rel` vs `Dense-Jitter` / `Dense-Inject` / `Dense-Norm`) 16-Register Compositional Merging.

Updated per independent CPU code reviews (`temp/council/R57/18_review_p1b.md` & `temp/council/R57/30_review_p1b_fix.md`):
  1. Strict 5-Arm Gate & `run_config` Parity in `--compare` (`compare_p1b_runs`):
       - Requires `dot_elastic` + all three matched-parameter dense rivals (`dense_jitter`, `dense_inject`, `dense_norm`)
         AND `joint_oracle_d6`, asserting identical `run_config` across all 4-block arms and all shared config fields
         with `joint_oracle_d6`.
       - Gates in strict order:
           (i)   `joint_oracle_d6 >= 90.0%` Single EM (`UNDECIDED_ORACLE_BELOW_90`),
           (ii)  pure 3-step specialist Single EM `>= 90.0%` on `3A` and `3B` across `dot_elastic` and all dense rivals
                 (`UNDECIDED_SPECIALISTS_BELOW_90`),
           (iii) `dot_elastic` beats `max(dense_norm, dense_inject, dense_jitter)` AND every internal/merging control by
                 `>= +10.0` pts Paired EM, WITH paired bootstrap 95% CI lower bound `> 0` against EVERY dense rival
                 (`dense_jitter`, `dense_inject`, `dense_norm`, plus `dense_fixed` if included) -> `PASS_ZERO_STEP_10PT_GATE`,
           (iv)  universal zero-step floor `< 5.0%` Paired EM across all splicing/merging arms
                 (`UNDECIDED_ZERO_STEP_FLOOR_ALL_ARMS_BELOW_5PCT`), or ceiling headroom `< 10.0` pts
                 (`UNDECIDED_CEILING_HEADROOM_BELOW_10PTS`), else `NO_GO_BELOW_10PT_MARGIN`.
  2. Redesigned Fast-Learning Symmetric 4-Key Split-Isolated `Z_8^16` Task (`p1b_v2_z8x16_butterflyA_feistelB`):
       - Domain: `16` parallel registers `R = (r_0, ..., r_15) in Z_8^16` (`MOD_P = 8`, fixed input length `SEQ_LEN = 32`;
         chance per-register accuracy = `12.50%`, chance all-16 board Single EM = `8^-16 = 3.55e-13% ~ 0.00%`).
       - Input tokens (`0..31`, NEVER contains any intermediate or final answer tokens!):
           * `0..2`  (`3` tokens) : Dedicated Stage-A Tape Slots in `{NOP, OP_A}^3`
           * `3..5`  (`3` tokens) : Dedicated Stage-B Tape Slots in `{NOP, OP_B}^3`
           * `6`     (`1` token)  : `TOK_SEP`
           * `7..10` (`4` tokens) : `Rule_A` quadrant sum-threshold keys `(q_0, q_1, q_2, q_3)` in `{1..7}^4` (2,401 rules, SHA-isolated)
           * `11..14`(`4` tokens) : `Rule_B` threshold-Feistel keys `(k_0, m_0, k_1, m_1)` in `{1..7}^4` (2,401 rules, SHA-isolated)
           * `15`    (`1` token)  : `TOK_SEP`
           * `16..31`(`16` tokens): Initial register values `R^(0)_0 .. R^(0)_15` in `Z_8^16`
       - Two strictly bijective, strongly non-commutative multi-step circuit primitives (100.0% answer change under any
         1-register input perturbation -> zero `*0` or `max` absorbing shortcuts!):
           * `Skill A` (`step_A` — Pure Value-Preserving Stone Shuffle-Exchange Global Butterfly Routing):
               1) Data-dependent cross-chip switch on all 8 long-range `XOR-8` pairs `(i, i + 8)` (`i in 0..7`) using
                  the 4 quadrant sum thresholds `T_h = 4 + (q_h mod 7)` (`h = i // 2 in 0..3`):
                  if `r_i + r_{i+8} >= T_{i // 2}`, swap `(r_i, r_{i+8})`! (Exact involution -> 100% bijective!)
               2) Global 4-bit circular bit-rotate Shuffle-Exchange interconnect `r'_d = u[((d >> 1) | ((d & 1) << 3))]`
                  (so `3` sequential steps `3A` sweep across `XOR-8`, `XOR-4`, and `XOR-2` — a full 3-stage Omega /
                  Shuffle-Exchange global butterfly network that never collapses to any static permutation!).
           * `Skill B` (`step_B` — Nonlinear Local Threshold-Feistel Ring Stencil + `+1` Shift):
               even `2j` (`0..6` use `k_0, m_0`; `8..14` use `k_1, m_1`):
                 `u_{2j} = (r_{2j} + 1[r_{2j-1} >= k_h] + 2 * 1[r_{2j+1} >= m_h] + 1) mod 8`, `u_{2j+1} = r_{2j+1}`,
               followed by `r'_i = u_{(i - 1) mod 16}`! (100% exact bijection!).
       - Zero-Init Block-Agnostic DOT Translators (`dot_elastic`, `dot_tin_only`, `dot_tout_only`) vs Matched Controls:
           * `dot_elastic` uses zero-initialized additive linear maps `W_in = 0, W_out = 0` on normalized program tokens
             `0..15`, zero-initialized per-register-slot anchors `c_reg = 0, c_out = 0` on register tokens `16..31`, and
             `RMSNorm` (`weight = 1` at init) at every Macro-Block entry (`T_in`) and before `coda` (`T_out`):
               `T_in(h, e) = norm_t_in(h + a_in); h <- blk(T_in(h, e)); q = norm_t_out(h + a_out)`.
             (Unlike repo `SandT` in `efficient_llm/warm_order/dot_recurrent.py:1288-1313`, which projects `W n(e)` on all
             positions and adds per-receiver block-ID codes `c_j`, `dot_elastic` omits receiver block-ID codes so blocks
             spliced across `Specialist A` and `Specialist B` remain source- and position-interchangeable, and never leaks
             initial register values `R^(0)` via `a_in / a_out`.)
           * `dot_tin_only` (`R57/45,47` §b): keeps `T_in` (`W_in + c_reg` + `norm_t_in`) between blocks, while readout
             uses parameter-free `unit_rms(h)` like `dense_norm` (isolates inter-block `T_in`).
           * `dot_tout_only` (`R57/45,47` §b): uses parameter-free `unit_rms(h)` between blocks like `dense_norm`, while
             keeping `T_out` (`W_out + c_out` + `norm_t_out`) for readout (isolates readout `T_out`).
           * `dense_norm` sets `a_raw = 0` and applies parameter-free `unit_rms(h)` between blocks and before `coda`
             (matching `dot_elastic`, `dot_tin_only`, and `dot_tout_only` bit-for-bit at initialization).
           * `dense_inject` applies parameter-free `unit_rms(h + a_raw)` with fixed `0.25 * unit_rms(e_prog)` on program
             slots `0..15` (isolating fixed unlearned program re-injection + normalization).
           * `chen_scalar` (`R57/56` §a1, Chen et al. `arXiv:2609.19107` control): applies `norm_t_in(h + [alpha * norm_e_in(e_prog), 0])`
             between blocks with learned scalar `alpha` (init `0.25` like `dense_inject`) + learned `RMSNorm` gains
             (`norm_e_in`, `norm_t_in`), while readout uses parameter-free `unit_rms(h)` like `dense_inject` (`+2d + 1`
             params, isolating learned scalar anchor strength + RMSNorm gain vs full `d x d` `W_in` + `c_reg`).
  3. Vectorized Fresh Online Batch Streaming (`--no-stream` optional) + Per-Submode Logging + `--pretrain-only`:
       - Pre-enumerates disjoint `train / cal / test` rule tables at startup and streams fresh batches every step (~2–3 ms
         per batch on CPU) from an identical seeded RNG across all arms (`3.072M` unique pretrain samples at `12k x 256`).
       - Logs per-submode Single EM & per-register accuracy (`0step`, `1A`, `1B`, `1A1B`, `3A`, `3B`, `3A3B`) plus
         analytical heuristic ceilings (`copy_r0`, `perm_no_swap_1step`, `shift_no_feistel_1step`, `tape_aware_no_swap_no_feistel`).
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(min(12, max(1, os.cpu_count() or 1)))

MOD_P = 8
N_REG = 16
TAPE_LEN = 6
SEQ_LEN = 32       # 6 tape + 1 SEP + 4 Rule_A + 4 Rule_B + 1 SEP + 16 R^(0) = 32
RULE_A_START = 7   # indices 7..10
RULE_B_START = 11  # indices 11..14
REG_START = 16     # indices 16..31 are the 16 live register slots!
VOCAB_SIZE = 40

# Vocabulary layout (< 40)
TOK_PAD = 0
TOK_SEP = 1
TOK_OP_NOP = 2
TOK_OP_A = 3
TOK_OP_B = 4
TOK_KEY0 = 8       # rule keys 1..7 -> tokens 9..15
TOK_VAL0 = 24      # 8 modular register values 0..7 -> tokens 24..31

SUBMODE_NAMES: Dict[int, str] = {
    0: "0step",
    1: "1A",
    2: "1B",
    3: "1A1B",
    4: "2A",
    5: "3A",
    6: "2B",
    7: "3B",
    8: "3A3B",
}

VALID_LOCAL_PERMS_4: Tuple[Tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),
    (1, 0, 2, 3),
    (0, 2, 1, 3),
    (0, 1, 3, 2),
    (1, 0, 3, 2),
)

LOCKED_8_PATHS_D6: Tuple[Tuple[int, ...], ...] = (
    (0, 1, 2, 1, 2, 3),
    (0, 1, 2, 2, 3, 3),
    (0, 0, 1, 2, 3, 3),
    (0, 1, 1, 2, 2, 3),
    (0, 1, 2, 3, 2, 3),
    (0, 1, 2, 3, 1, 3),
    (0, 1, 2, 0, 2, 3),
    (1, 0, 1, 2, 3, 2),
)
WM_COEF_GRID_8: Tuple[float, ...] = (0.15, 0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75)
TA_COEF_GRID_8: Tuple[float, ...] = (0.35, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.15)


# -----------------------------------------------------------------------------
# 1. Exact Bijective Register Primitives `step_A` and `step_B` over Z_8^16
# -----------------------------------------------------------------------------

def apply_step_a(regs: np.ndarray, rule_a: Sequence[int]) -> np.ndarray:
    """Single-row Skill A (`step_A`, 100% bijective value-preserving routing + data-dependent pair-swap on Z_8^16)."""
    return apply_step_a_batch(regs[None, :], np.asarray(rule_a, dtype=np.int64)[None, :])[0]


_SHUFFLE_SRC_FOR_DEST = np.array([((d >> 1) | ((d & 1) << 3)) for d in range(16)], dtype=np.int64)


def apply_step_a_batch(regs: np.ndarray, rule_a: np.ndarray) -> np.ndarray:
    """Vectorized `(N, 16)` Skill A step (Stone Shuffle-Exchange Global Butterfly Routing, 100% bijective on Z_8^16):
      1) Long-range `XOR-8` cross-chip pairs `(i, i + 8)` (`i = 0..7`) swap iff `r_i + r_{i+8} >= T_{i // 2}`,
         where `T_h = 4 + (rule_a[:, h] % 7)` in `{4..10}` (`2,401` split-isolated programs).
      2) Global 4-bit circular bit-rotate wire shuffle `out[:, d] = u[:, ((d >> 1) | ((d & 1) << 3))]`."""
    lo = regs[:, 0:8]
    hi = regs[:, 8:16]
    # 4 quadrant thresholds repeated twice each -> (N, 8)
    th4 = 4 + (rule_a % 7)  # (N, 4)
    thresh = np.repeat(th4, 2, axis=1)  # (N, 8)
    swap_mask = (lo + hi) >= thresh

    u = np.empty_like(regs)
    u[:, 0:8] = np.where(swap_mask, hi, lo)
    u[:, 8:16] = np.where(swap_mask, lo, hi)
    return u[:, _SHUFFLE_SRC_FOR_DEST]


def apply_step_b(regs: np.ndarray, rule_b: Sequence[int]) -> np.ndarray:
    """Single-row Skill B (`step_B`, 100% bijective threshold-Feistel + cyclic `+1` shift on Z_8^16)."""
    return apply_step_b_batch(regs[None, :], np.asarray(rule_b, dtype=np.int64)[None, :])[0]


def apply_step_b_batch(regs: np.ndarray, rule_b: np.ndarray) -> np.ndarray:
    """Vectorized `(N, 16)` Skill B step:
      even `2j` (`0..6` use `k_0, m_0`; `8..14` use `k_1, m_1`):
        `u_{2j} = (r_{2j} + 1[r_{2j-1} >= k_h] + 2 * 1[r_{2j+1} >= m_h] + 1) mod 8`, `u_{2j+1} = r_{2j+1}`
      followed by cyclic `+1` ring shift `r'_i = u_{(i - 1) mod 16}`."""
    u = regs.astype(np.int64, copy=True)
    odd = u[:, 1::2]
    odd_left = np.roll(odd, 1, axis=1)
    odd_right = odd

    ks = np.concatenate([np.repeat(rule_b[:, 0:1], 4, axis=1), np.repeat(rule_b[:, 2:3], 4, axis=1)], axis=1)
    ms = np.concatenate([np.repeat(rule_b[:, 1:2], 4, axis=1), np.repeat(rule_b[:, 3:4], 4, axis=1)], axis=1)
    delta = (odd_left >= ks).astype(np.int64) + 2 * (odd_right >= ms).astype(np.int64) + 1
    u[:, 0::2] = (u[:, 0::2] + delta) % MOD_P
    return np.roll(u, 1, axis=1)


def execute_tape(
    r0: np.ndarray,
    tape_ops: Sequence[int],
    rule_a: Sequence[int],
    rule_b: Sequence[int],
) -> Tuple[np.ndarray, List[np.ndarray]]:
    cur = r0.astype(np.int64, copy=True)
    traj: List[np.ndarray] = []
    for op in tape_ops:
        if op == TOK_OP_A:
            cur = apply_step_a(cur, rule_a)
            traj.append(cur.copy())
        elif op == TOK_OP_B:
            cur = apply_step_b(cur, rule_b)
            traj.append(cur.copy())
        elif op == TOK_OP_NOP:
            continue
        else:
            raise ValueError(f"Unknown tape op: {op}")
    if not traj:
        traj.append(cur.copy())
    return cur, traj


# -----------------------------------------------------------------------------
# 2. Pre-Enumerated Split-Isolated Rule Tables & Fast Vectorized Batch Streaming
# -----------------------------------------------------------------------------

def _stable_bucket(key: str) -> int:
    h = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") % 100


def _build_disjoint_rule_tables(prefix: str) -> Dict[str, np.ndarray]:
    splits: Dict[str, List[Tuple[int, int, int, int]]] = {"train": [], "cal": [], "test": []}
    for tup in itertools.product(range(1, MOD_P), repeat=4):
        b = _stable_bucket(f"{prefix}:{tup}")
        if b < 70:
            splits["train"].append(tup)
        elif b < 85:
            splits["cal"].append(tup)
        else:
            splits["test"].append(tup)
    return {k: np.asarray(v, dtype=np.int64) for k, v in splits.items()}


_RULE_A_TABLES: Dict[str, np.ndarray] = _build_disjoint_rule_tables("p1b_v2_rule_a")
_RULE_B_TABLES: Dict[str, np.ndarray] = _build_disjoint_rule_tables("p1b_v2_rule_b")


def _vectorized_pack_batch(
    ops_mat: np.ndarray,
    ra_mat: np.ndarray,
    rb_mat: np.ndarray,
    r0_mat: np.ndarray,
    submodes: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Vectorized execution of `(N, 6)` tapes in `{NOP, OP_A, OP_B}^6` -> `(tokens, target_final, step_targets, submode)`."""
    n = ops_mat.shape[0]
    tokens = np.zeros((n, SEQ_LEN), dtype=np.int64)
    tokens[:, 0:6] = ops_mat
    tokens[:, 6] = TOK_SEP
    tokens[:, RULE_A_START : RULE_A_START + 4] = TOK_KEY0 + ra_mat
    tokens[:, RULE_B_START : RULE_B_START + 4] = TOK_KEY0 + rb_mat
    tokens[:, 15] = TOK_SEP
    tokens[:, REG_START : REG_START + N_REG] = TOK_VAL0 + (r0_mat % MOD_P)

    cur = r0_mat.astype(np.int64, copy=True)
    step_targets = np.repeat(cur[:, None, :], 6, axis=1)  # (N, 6, 16)
    active_cnt = np.zeros(n, dtype=np.int64)

    for col in range(6):
        op_col = ops_mat[:, col]
        m_a = op_col == TOK_OP_A
        m_b = op_col == TOK_OP_B
        if np.any(m_a):
            cur[m_a] = apply_step_a_batch(cur[m_a], ra_mat[m_a])
        if np.any(m_b):
            cur[m_b] = apply_step_b_batch(cur[m_b], rb_mat[m_b])
        m_act = m_a | m_b
        if np.any(m_act):
            act_rows = np.flatnonzero(m_act)
            slots = active_cnt[act_rows]
            # Write `cur[act_rows]` into `step_targets[act_rows, s_i, :]` for all `s_i >= slots` so hold targets pad cleanly!
            for r_i, sl in zip(act_rows, slots):
                step_targets[r_i, sl:, :] = cur[r_i]
            active_cnt[act_rows] += 1

    return {
        "tokens": tokens,
        "target_final": cur,
        "step_targets": step_targets,
        "n_active_steps": active_cnt,
        "submode": submodes.astype(np.int64),
    }


def sample_p1b_batch(
    mode: str,
    split: str,
    n_items: int,
    rng: np.random.Generator,
    paired_perturbation: bool = False,
    pure_3step_only: bool = False,
) -> Dict[str, np.ndarray]:
    """Fast vectorized sampler for online fresh training batches AND deterministic split-isolated eval sets."""
    ra_pool = _RULE_A_TABLES[split]
    rb_pool = _RULE_B_TABLES[split]
    ra = ra_pool[rng.integers(0, len(ra_pool), size=n_items)]
    rb = rb_pool[rng.integers(0, len(rb_pool), size=n_items)]
    r0 = rng.integers(0, MOD_P, size=(n_items, N_REG), dtype=np.int64)

    ops = np.full((n_items, 6), TOK_OP_NOP, dtype=np.int64)
    submodes = np.zeros(n_items, dtype=np.int64)

    if mode == "pretrain":
        u = rng.random(n_items)
        for i in range(n_items):
            if u[i] < 0.20:
                submodes[i] = 0  # 0step
            elif u[i] < 0.45:
                ops[i, int(rng.integers(0, 3))] = TOK_OP_A
                submodes[i] = 1  # 1A
            elif u[i] < 0.70:
                ops[i, 3 + int(rng.integers(0, 3))] = TOK_OP_B
                submodes[i] = 2  # 1B
            else:
                ops[i, int(rng.integers(0, 3))] = TOK_OP_A
                ops[i, 3 + int(rng.integers(0, 3))] = TOK_OP_B
                submodes[i] = 3  # 1A1B
    elif mode == "skill_a":
        u = rng.random(n_items)
        for i in range(n_items):
            if pure_3step_only or u[i] < 0.85:
                ops[i, 0:3] = TOK_OP_A
                submodes[i] = 5  # 3A
            elif u[i] < 0.93:
                c = rng.choice(3, size=2, replace=False)
                ops[i, c] = TOK_OP_A
                submodes[i] = 4  # 2A
            else:
                ops[i, int(rng.integers(0, 3))] = TOK_OP_A
                submodes[i] = 1  # 1A
    elif mode == "skill_b":
        u = rng.random(n_items)
        for i in range(n_items):
            if pure_3step_only or u[i] < 0.85:
                ops[i, 3:6] = TOK_OP_B
                submodes[i] = 7  # 3B
            elif u[i] < 0.93:
                c = 3 + rng.choice(3, size=2, replace=False)
                ops[i, c] = TOK_OP_B
                submodes[i] = 6  # 2B
            else:
                ops[i, 3 + int(rng.integers(0, 3))] = TOK_OP_B
                submodes[i] = 2  # 1B
    elif mode == "composed":
        ops[:, 0:3] = TOK_OP_A
        ops[:, 3:6] = TOK_OP_B
        submodes[:] = 8  # 3A3B
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if not paired_perturbation:
        return _vectorized_pack_batch(ops, ra, rb, r0, submodes)

    # Interleave `(base_0, pert_0, base_1, pert_1, ...)` and assert 100% bijection!
    r_pert = r0.copy()
    j_pos = rng.integers(0, N_REG, size=n_items)
    delta = rng.integers(1, MOD_P, size=n_items)
    rows_i = np.arange(n_items)
    r_pert[rows_i, j_pos] = (r_pert[rows_i, j_pos] + delta) % MOD_P

    ops2 = np.repeat(ops, 2, axis=0)
    ra2 = np.repeat(ra, 2, axis=0)
    rb2 = np.repeat(rb, 2, axis=0)
    sub2 = np.repeat(submodes, 2, axis=0)
    r0_2 = np.empty((2 * n_items, N_REG), dtype=np.int64)
    r0_2[0::2] = r0
    r0_2[1::2] = r_pert

    packed = _vectorized_pack_batch(ops2, ra2, rb2, r0_2, sub2)
    same_any = np.all(packed["target_final"][0::2] == packed["target_final"][1::2], axis=1)
    assert not np.any(same_any), "Bijection violated: 1-register perturbation left output unchanged!"
    return packed


def generate_p1b_dataset(
    mode: str,
    split: str,
    n_items: int,
    seed: int,
    paired_perturbation: bool = False,
    pure_3step_only: bool = False,
) -> Dict[str, np.ndarray]:
    return sample_p1b_batch(
        mode=mode,
        split=split,
        n_items=n_items,
        rng=np.random.default_rng(seed),
        paired_perturbation=paired_perturbation,
        pure_3step_only=pure_3step_only,
    )


def evaluate_trivial_heuristics_on_dataset(ds: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    """Compute exact analytical heuristic ceilings (`copy_r0`, `perm_no_swap`, `shift_no_feistel`,
    and composite `tape_aware_no_swap_no_feistel`) per Review #2."""
    toks = ds["tokens"]
    targ = ds["target_final"]
    ops = toks[:, 0:6]
    r0 = toks[:, REG_START : REG_START + N_REG] - TOK_VAL0

    # Heuristic 1: copy R^(0)
    c_copy = r0 == targ

    # Heuristic 2: apply pure Shuffle-Exchange wire permutation (without data-dependent XOR-8 swap) once
    p_only = r0[:, _SHUFFLE_SRC_FOR_DEST]
    c_perm = p_only == targ

    # Heuristic 3: cyclic +1 ring shift (without nonlinear threshold Feistel)
    c_shift = np.roll(r0, 1, axis=1) == targ

    # Heuristic 4 (Reviewer's composite heuristic): perfect tape reading + wire shuffle / shift+1, zero key swaps/Feistel
    cur_comp = r0.copy()
    for col in range(6):
        m_a = ops[:, col] == TOK_OP_A
        m_b = ops[:, col] == TOK_OP_B
        if np.any(m_a):
            cur_comp[m_a] = cur_comp[m_a][:, _SHUFFLE_SRC_FOR_DEST]
        if np.any(m_b):
             u_b = cur_comp[m_b].copy()
             u_b[:, 0::2] = (u_b[:, 0::2] + 1) % MOD_P
             cur_comp[m_b] = np.roll(u_b, 1, axis=1)
    c_comp = cur_comp == targ

    out = {}
    for name, mat in (
        ("copy_r0", c_copy),
        ("perm_no_swap_1step", c_perm),
        ("shift_no_feistel_1step", c_shift),
        ("tape_aware_no_swap_no_feistel", c_comp),
    ):
        out[name] = {
            "per_reg_acc_pct": round(100.0 * float(mat.mean()), 2),
            "single_em": round(100.0 * float(np.all(mat, axis=1).mean()), 2),
        }
    return out


# -----------------------------------------------------------------------------
# 3. Elastic Schedule & 64-Candidate Depth-6 Pools (`A+B`, `A-only`, `B-only`)
# -----------------------------------------------------------------------------

def sample_elastic_path(rng: np.random.Generator) -> Tuple[int, ...]:
    perm = list(VALID_LOCAL_PERMS_4[int(rng.integers(0, len(VALID_LOCAL_PERMS_4)))])
    u = float(rng.random())
    if u < 0.50:
        return tuple(perm)
    if u < 0.75:
        drop_pos = int(rng.integers(0, 4))
        return tuple(perm[:drop_pos] + perm[drop_pos + 1 :])
    rep_pos = int(rng.integers(0, 4))
    return tuple(perm[: rep_pos + 1] + [perm[rep_pos]] + perm[rep_pos + 1 :])


def build_locked_64_ab_candidates(seed: int = 20270101) -> List[Tuple[Tuple[str, int], ...]]:
    cands: List[Tuple[Tuple[str, int], ...]] = []
    seen = set()

    def add_cand(seq: Sequence[Tuple[str, int]]) -> None:
        t = tuple(seq)
        tags = {tag for tag, _ in t}
        if len(t) == 6 and ("A" in tags and "B" in tags) and t not in seen and len(cands) < 64:
            seen.add(t)
            cands.append(t)

    add_cand([("A", 0), ("A", 1), ("A", 2), ("B", 1), ("B", 2), ("B", 3)])
    add_cand([("A", 0), ("A", 1), ("A", 2), ("B", 0), ("B", 1), ("B", 2)])
    add_cand([("A", 1), ("A", 2), ("A", 3), ("B", 1), ("B", 2), ("B", 3)])
    add_cand([("A", 1), ("A", 2), ("A", 3), ("B", 0), ("B", 1), ("B", 2)])
    add_cand([("A", 0), ("A", 1), ("A", 3), ("B", 0), ("B", 2), ("B", 3)])
    add_cand([("A", 0), ("A", 2), ("A", 3), ("B", 1), ("B", 2), ("B", 3)])
    add_cand([("A", 0), ("A", 1), ("A", 2), ("A", 3), ("B", 1), ("B", 3)])
    add_cand([("A", 0), ("A", 2), ("B", 0), ("B", 1), ("B", 2), ("B", 3)])
    for k in range(1, 6):
        seq = []
        for pos in range(6):
            blk_idx = min(3, round(pos * 3.0 / 5.0))
            tag = "A" if pos < k else "B"
            seq.append((tag, blk_idx))
        add_cand(seq)
    add_cand([("A", 0), ("B", 0), ("A", 1), ("B", 1), ("A", 2), ("B", 3)])
    add_cand([("A", 0), ("A", 1), ("B", 1), ("A", 2), ("B", 2), ("B", 3)])

    rng = np.random.default_rng(seed)
    base_indices = [0, 1, 1, 2, 2, 3]
    while len(cands) < 64:
        seq = []
        for pos in range(6):
            b_idx = int(np.clip(base_indices[pos] + int(rng.choice([-1, 0, 1])), 0, 3))
            p_a = 0.75 if pos < 3 else 0.25
            tag = "A" if float(rng.random()) < p_a else "B"
            seq.append((tag, b_idx))
        add_cand(seq)
    return cands


def build_locked_64_single_model_candidates(tag: str, seed: int = 20270102) -> List[Tuple[Tuple[str, int], ...]]:
    cands: List[Tuple[Tuple[str, int], ...]] = []
    seen = set()

    def add_cand(idxs: Sequence[int]) -> None:
        t = tuple((tag, int(i)) for i in idxs)
        if t not in seen and len(cands) < 64:
            seen.add(t)
            cands.append(t)

    for p in LOCKED_8_PATHS_D6:
        add_cand(p)
    for perm in VALID_LOCAL_PERMS_4:
        for r1 in range(4):
            for r2 in range(r1, 4):
                seq = []
                for idx, val in enumerate(perm):
                    seq.append(val)
                    if idx == r1:
                        seq.append(val)
                    if idx == r2:
                        seq.append(val)
                add_cand(seq)
    rng = np.random.default_rng(seed)
    while len(cands) < 64:
        add_cand(rng.integers(0, 4, size=6).tolist())
    return cands


# -----------------------------------------------------------------------------
# 4. Bidirectional Register-Circuit Backbones (`dot_elastic`, `dense_jitter`, `dense_inject`, `dense_fixed`, ...)
# -----------------------------------------------------------------------------

ALL_ARMS: Tuple[str, ...] = (
    "dot_elastic",
    "dot_tin_only",
    "dot_tout_only",
    "chen_scalar",
    "dense_jitter",
    "dense_inject",
    "dense_norm",
    "dense_fixed",
    "looped_1core",
    "joint_oracle_d6",
)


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


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * (x.float() * rms).to(x.dtype)


class BidirectionalSelfAttention(nn.Module):
    def __init__(self, d: int, heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(d, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d, heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d, heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, self.heads * self.head_dim))


class SwiGLU(nn.Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d, ff, bias=False)
        self.up_proj = nn.Linear(d, ff, bias=False)
        self.down_proj = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class RegisterTransformerLayer(nn.Module):
    def __init__(self, cfg: Reg16Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d)
        self.attn = BidirectionalSelfAttention(cfg.d, cfg.heads, cfg.head_dim)
        self.norm2 = RMSNorm(cfg.d)
        self.mlp = SwiGLU(cfg.d, cfg.ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class MacroBlock(nn.Module):
    def __init__(self, cfg: Reg16Config):
        super().__init__()
        self.layers = nn.ModuleList([RegisterTransformerLayer(cfg) for _ in range(cfg.layers_per_macro)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class IdentityInitSeamLinear(nn.Module):
    """Unconstrained `d x d` linear model-stitching layer `W_seam = I_d + Delta` initialized at exact identity `I_d`
    (`Delta = 0`), inserted at the `A2 -> B1` boundary during `--seam-only` healing (`R57/56` §a3)."""

    def __init__(self, d: int):
        super().__init__()
        self.d = d
        self.delta = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.delta.weight)

    def effective_weight(self) -> torch.Tensor:
        eye = torch.eye(self.d, dtype=self.delta.weight.dtype, device=self.delta.weight.device)
        return eye + self.delta.weight

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.delta(h)


class Reg16ElasticBackbone(nn.Module):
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

        self.embed = nn.Embedding(cfg.vocab, cfg.d)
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
        shared_roots = (self.embed, self.prelude, self.macros, self.coda, self.head)
        for root in shared_roots:
            for m in root.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=1.0 / math.sqrt(m.in_features))
                elif isinstance(m, nn.Embedding):
                    # 1:1 balanced token + positional wire-address variance: 0.70^2 + 0.70^2 ~ 1.00 unit RMS at every width d!
                    nn.init.normal_(m.weight, std=0.70 / math.sqrt(self.cfg.d))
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
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        b = tokens.shape[0]
        x = self.embed(tokens) * math.sqrt(self.cfg.d) + self.pos_emb.to(torch.float32)
        e = self.prelude(x)

        inter_logits: List[torch.Tensor] = []
        if self.has_translators:
            # Block-agnostic zero-init DOT Sandwich Translator (`dot_elastic`, `dot_tin_only`, `dot_tout_only`):
            #   T_in(h, e)  = norm_t_in(h + [W_in n(e_prog), c_reg])  if has_t_in  else _unit_rms(h)
            #   h           <- blk(T_in(h, e))
            #   T_out(h, e) = norm_t_out(h + [W_out n(e_prog), c_out]) if has_t_out else _unit_rms(h)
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
            # Chen-style learned scalar program re-injection + learned RMSNorm gains (`R57/56` §a1):
            #   inter-block: norm_t_in(h + [alpha * norm_e_in(e_prog), 0]), readout: _unit_rms(h)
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
            # Ablation control 1: boundary unit-RMS + fixed unlearned program re-injection (zero learned translators)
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
            # Ablation control 2 (`30_review_p1b_fix.md` #3): `a_raw = 0`, pure parameter-free unit-RMS between blocks
            # and before coda (matches `dot_elastic` bit-for-bit at step 0, isolating learned translators & RMSNorm gains)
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


def build_optimizer(model: nn.Module, lr: float = 1.5e-3, weight_decay: float = 0.02) -> torch.optim.Optimizer:
    if hasattr(model, "tag_no_weight_decay"):
        model.tag_no_weight_decay()
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if getattr(p, "_no_weight_decay", False) or p.ndim < 2 or "norm" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )


# -----------------------------------------------------------------------------
# 5. Identical Dense + Intermediate Loss & Per-Submode Blind Evaluation
# -----------------------------------------------------------------------------

def compute_dense_and_intermediate_loss(
    final_logits: torch.Tensor,
    inter_logits: List[torch.Tensor],
    target_final: torch.Tensor,
    step_targets: torch.Tensor,
) -> torch.Tensor:
    fin_loss = F.cross_entropy(final_logits.reshape(-1, MOD_P), target_final.reshape(-1))
    if len(inter_logits) <= 1:
        return fin_loss
    m_inter = len(inter_logits) - 1
    aux_acc = torch.zeros((), dtype=fin_loss.dtype, device=fin_loss.device)
    for m_idx in range(m_inter):
        t_m = step_targets[:, min(m_idx, step_targets.shape[1] - 1), :]
        aux_acc = aux_acc + F.cross_entropy(inter_logits[m_idx].reshape(-1, MOD_P), t_m.reshape(-1))
    return 0.55 * fin_loss + 0.45 * (aux_acc / float(m_inter))


@torch.no_grad()
def evaluate_block_sequence(
    shell_model: Reg16ElasticBackbone,
    block_sequence: Sequence[MacroBlock],
    ds: Dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 256,
    seam_proj: Optional[nn.Module] = None,
    seam_after_idx: int = 2,
) -> Dict:
    """BLIND evaluation on 32 input tokens (zero answers in input!), with per-submode EM & per-reg breakdown."""
    shell_model.eval()
    for blk in block_sequence:
        blk.eval()
    if seam_proj is not None:
        seam_proj.eval()

    tok_np = ds["tokens"]
    targ_np = ds["target_final"]
    sub_np = ds.get("submode")
    n = tok_np.shape[0]
    row_nlls: List[np.ndarray] = []
    reg_correct_list: List[np.ndarray] = []

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        sub_tok = torch.as_tensor(tok_np[start:end], dtype=torch.long, device=device)
        sub_targ = torch.as_tensor(targ_np[start:end], dtype=torch.long, device=device)
        logits, _ = shell_model.forward_blocks(
            sub_tok,
            block_sequence,
            return_intermediate_logits=False,
            seam_proj=seam_proj,
            seam_after_idx=seam_after_idx,
        )
        ce_per_tok = F.cross_entropy(logits.reshape(-1, MOD_P), sub_targ.reshape(-1), reduction="none").view(end - start, N_REG)
        row_nlls.append(ce_per_tok.mean(dim=-1).cpu().numpy())
        preds = logits.argmax(dim=-1)
        reg_correct_list.append((preds == sub_targ).cpu().numpy())

    nll_arr = np.concatenate(row_nlls, axis=0)
    reg_corr = np.concatenate(reg_correct_list, axis=0)
    board_corr = np.all(reg_corr, axis=1)

    per_reg_acc = 100.0 * float(reg_corr.mean())
    single_em = 100.0 * float(board_corr.mean())
    assert n % 2 == 0
    pair_both = board_corr[0::2] & board_corr[1::2]
    paired_em = 100.0 * float(pair_both.mean())

    per_mode_dict: Dict[str, Dict] = {}
    if sub_np is not None:
        for sm_code in sorted(int(v) for v in set(sub_np.tolist())):
            m_mask = sub_np == sm_code
            sm_name = SUBMODE_NAMES.get(sm_code, f"mode_{sm_code}")
            per_mode_dict[sm_name] = {
                "n_rows": int(m_mask.sum()),
                "nll": round(float(nll_arr[m_mask].mean()), 5),
                "per_reg_acc_pct": round(100.0 * float(reg_corr[m_mask].mean()), 2),
                "single_em": round(100.0 * float(board_corr[m_mask].mean()), 2),
            }

    return {
        "nll": round(float(nll_arr.mean()), 5),
        "per_reg_acc_pct": round(per_reg_acc, 2),
        "single_em": round(single_em, 2),
        "paired_em": round(paired_em, 2),
        "per_mode": per_mode_dict,
        "per_pair_both_correct": pair_both.astype(np.float64).tolist(),
    }


def summarize_metrics(ev: Dict) -> Dict:
    return {k: v for k, v in ev.items() if k != "per_pair_both_correct"}


# -----------------------------------------------------------------------------
# 6. Merging Controls: 64-Path Search, WeightMerge, TaskArithmetic, Healing
# -----------------------------------------------------------------------------

def _cand_selection_key(ev: Dict) -> Tuple[float, float, float]:
    return (float(ev["paired_em"]), float(ev["single_em"]), -float(ev["nll"]))


def build_weight_merged_model(
    model_pre: Reg16ElasticBackbone,
    model_a: Reg16ElasticBackbone,
    model_b: Reg16ElasticBackbone,
    lam: float,
    mode: str = "linear",
) -> Reg16ElasticBackbone:
    merged = copy.deepcopy(model_pre)
    merged.tag_no_weight_decay()
    sd_pre = model_pre.macros.state_dict()
    sd_a = model_a.macros.state_dict()
    sd_b = model_b.macros.state_dict()
    new_sd = {}
    for k in sd_pre:
        if mode == "linear":
            new_sd[k] = (1.0 - lam) * sd_a[k] + lam * sd_b[k]
        elif mode == "task_arith":
            new_sd[k] = sd_pre[k] + lam * ((sd_a[k] - sd_pre[k]) + (sd_b[k] - sd_pre[k]))
        else:
            raise ValueError(mode)
    merged.macros.load_state_dict(new_sd)
    return merged


def select_best_candidate_on_cal(
    shell_model: Reg16ElasticBackbone,
    blocks_map: Dict[str, Sequence[MacroBlock]],
    candidates: Sequence[Tuple[Tuple[str, int], ...]],
    cal_ds: Dict[str, np.ndarray],
    device: torch.device,
) -> Tuple[int, Tuple[Tuple[str, int], ...], Dict]:
    best_idx = 0
    best_key = (-1e18, -1e18, -1e18)
    best_ev: Dict = {}
    for idx, cand in enumerate(candidates):
        seq = [blocks_map[t][i] for t, i in cand]
        ev = summarize_metrics(evaluate_block_sequence(shell_model, seq, cal_ds, device))
        key = _cand_selection_key(ev)
        if key > best_key:
            best_key = key
            best_idx = idx
            best_ev = ev
    return best_idx, candidates[best_idx], best_ev


def select_best_merge_for_depth(
    model_pre: Reg16ElasticBackbone,
    model_a: Reg16ElasticBackbone,
    model_b: Reg16ElasticBackbone,
    cal_ds: Dict[str, np.ndarray],
    test_ds: Dict[str, np.ndarray],
    device: torch.device,
    mode: str,
    depth: int,
) -> Dict:
    coef_grid = WM_COEF_GRID_8 if mode == "linear" else TA_COEF_GRID_8
    is_looped = model_pre.cfg.arm == "looped_1core"
    paths: Sequence[Tuple[int, ...]] = (
        (tuple([0] * depth),) if is_looped else (((0, 1, 2, 3),) if depth == 4 else LOCKED_8_PATHS_D6)
    )
    best_key = (-1e18, -1e18, -1e18)
    best_coef = coef_grid[0]
    best_path = paths[0]
    best_cal: Dict = {}
    best_model: Optional[Reg16ElasticBackbone] = None

    for coef in coef_grid:
        m_cand = build_weight_merged_model(model_pre, model_a, model_b, lam=coef, mode=mode)
        for p in paths:
            seq = [m_cand.macros[0] for _ in range(depth)] if is_looped else [m_cand.macros[i] for i in p]
            ev_c = summarize_metrics(evaluate_block_sequence(m_cand, seq, cal_ds, device))
            key = _cand_selection_key(ev_c)
            if key > best_key:
                best_key = key
                best_coef = coef
                best_path = p
                best_cal = ev_c
                best_model = m_cand

    assert best_model is not None
    win_seq = [best_model.macros[0] for _ in range(depth)] if is_looped else [best_model.macros[i] for i in best_path]
    ev_t = summarize_metrics(evaluate_block_sequence(best_model, win_seq, test_ds, device))
    return {
        "role": "diagnostic_d4_non_gated_4blocks_for_6steps" if depth == 4 else "gated_d6_64eval_control",
        "best_cal_coef": best_coef,
        "best_cal_path": list(best_path),
        "n_cal_evaluations": len(coef_grid) * len(paths),
        "cal": best_cal,
        "test": ev_t,
    }


def run_healing_curve(
    shell_model: Reg16ElasticBackbone,
    chosen_blocks: Sequence[MacroBlock],
    composed_test: Dict[str, np.ndarray],
    device: torch.device,
    checkpoints: Tuple[int, ...] = (100, 500),
    batch_size: int = 256,
    lr: float = 5e-4,
    seed: int = 0,
    data_seed: int = 20270101,
    seam_only: bool = False,
    seam_after_idx: int = 2,
) -> Dict[str, Dict]:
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
    results: Dict[str, Dict] = {}

    for step in range(1, max_step + 1):
        if seam_proj is not None:
            healed_blocks.eval()
            seam_proj.train()
        else:
            healed_blocks.train()
        batch_np = sample_p1b_batch("composed", "train", batch_size, stream_rng, paired_perturbation=False)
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
        loss = compute_dense_and_intermediate_loss(fl, il, fin, stp)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        if step in checkpoints:
            results[f"heal_{step}"] = summarize_metrics(
                evaluate_block_sequence(
                    shell_copy,
                    list(healed_blocks),
                    composed_test,
                    device,
                    seam_proj=seam_proj,
                    seam_after_idx=seam_after_idx,
                )
            )
    return results


# -----------------------------------------------------------------------------
# 7. Streaming Training Phases + Pure 3A/3B Specialist Gate + Strict Comparison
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
    """Train `model` with identical fresh online streaming batches (`static_train_ds=None`, zero memorization!)
    or a static pool if explicitly supplied; logs per-submode dev metrics every 10% of training."""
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
            b_np = sample_p1b_batch(mode, "train", batch_size, stream_rng, paired_perturbation=False)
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


def train_and_evaluate_p1b(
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
    run_healing: bool = False,
    ckpt_out: str = "",
    device_str: str = "cpu",
    data_seed: int = 20270101,
) -> Dict:
    device = torch.device(device_str)
    run_config: Dict = {
        "task_version": "p1b_v2_z8x16_butterflyA_feistelB",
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
    }
    comp_cal = generate_p1b_dataset("composed", "cal", n_cal_items, seed=data_seed + 7, paired_perturbation=True)
    comp_test = generate_p1b_dataset("composed", "test", n_test_items, seed=data_seed + 8, paired_perturbation=True)

    # Positive capacity control (`R57/01_codex.md` §3: 6-block network trained directly on Composed 3A->3B)
    if arm == "joint_oracle_d6":
        static_j = None if stream_fresh_batches else generate_p1b_dataset("composed", "train", n_static_rows, seed=data_seed + 50 + seed)
        torch.manual_seed(10000 + seed)
        np.random.seed(10000 + seed)
        cfg = Reg16Config(arm=arm, d=d, heads=heads, head_dim=head_dim, ff=ff)
        model_j = Reg16ElasticBackbone(cfg).to(device)
        n_params = sum(p.numel() for p in model_j.parameters() if p.requires_grad)
        j_curve, j_ms, j_sec, j_best = _train_phase(
            model_j,
            "composed",
            comp_cal,
            pretrain_steps,
            batch_size,
            lr_pre,
            False,
            device,
            500 + seed,
            data_seed + 50000 + seed,
            "single_em",
            static_train_ds=static_j,
        )
        j_test = summarize_metrics(evaluate_block_sequence(model_j, list(model_j.macros), comp_test, device))
        return {
            "arm": arm,
            "seed": seed,
            "run_config": run_config,
            "stream_fresh_batches": stream_fresh_batches,
            "n_params": n_params,
            "best_step": j_best,
            "timed_200_ms_per_step": j_ms,
            "train_sec": round(j_sec, 2),
            "joint_composed_d6_test": j_test,
            "joint_solves_composed_ge_90_single_em": bool(j_test["single_em"] >= 90.0),
            "learning_curve": j_curve,
        }

    pre_dev = generate_p1b_dataset("pretrain", "cal", n_cal_items, seed=data_seed + 1, paired_perturbation=True)
    pre_test = generate_p1b_dataset("pretrain", "test", n_test_items, seed=data_seed + 2, paired_perturbation=True)
    static_pre = None if stream_fresh_batches else generate_p1b_dataset("pretrain", "train", n_static_rows, seed=data_seed + 100 + seed)

    torch.manual_seed(10000 + seed)
    np.random.seed(10000 + seed)
    cfg = Reg16Config(arm=arm, d=d, heads=heads, head_dim=head_dim, ff=ff)
    model_pre = Reg16ElasticBackbone(cfg).to(device)
    n_params = sum(p.numel() for p in model_pre.parameters() if p.requires_grad)
    use_elastic = arm in (
        "dot_elastic",
        "dot_tin_only",
        "dot_tout_only",
        "chen_scalar",
        "dense_jitter",
        "dense_inject",
        "dense_norm",
    )

    pre_curve, pre_ms, pre_sec, pre_best = _train_phase(
        model_pre,
        "pretrain",
        pre_dev,
        pretrain_steps,
        batch_size,
        lr_pre,
        use_elastic,
        device,
        1000 + seed,
        data_seed + 10000 + seed,
        "nll",
        static_train_ds=static_pre,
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
            "stream_fresh_batches": stream_fresh_batches,
            "n_params": n_params,
            "best_step_pretrain": pre_best,
            "timed_200_ms_per_step_pretrain": pre_ms,
            "train_sec_pretrain": round(pre_sec, 2),
            "trivial_heuristic_ceilings_on_pretrain_test": heuristics_pre,
            "shallow_pretrain_test": shallow_test_ev,
            "pretrain_1A_single_em": shallow_test_ev["per_mode"].get("1A", {}).get("single_em", 0.0),
            "pretrain_1B_single_em": shallow_test_ev["per_mode"].get("1B", {}).get("single_em", 0.0),
            "learning_curve_pretrain": pre_curve,
        }

    # Pure 3A and pure 3B dev/test sets for clean 3-step specialist selection & gating (`18_review_p1b.md` #6)
    a_dev_pure3 = generate_p1b_dataset("skill_a", "cal", n_cal_items, seed=data_seed + 3, paired_perturbation=True, pure_3step_only=True)
    a_test_pure3 = generate_p1b_dataset("skill_a", "test", n_test_items, seed=data_seed + 4, paired_perturbation=True, pure_3step_only=True)
    b_dev_pure3 = generate_p1b_dataset("skill_b", "cal", n_cal_items, seed=data_seed + 5, paired_perturbation=True, pure_3step_only=True)
    b_test_pure3 = generate_p1b_dataset("skill_b", "test", n_test_items, seed=data_seed + 6, paired_perturbation=True, pure_3step_only=True)

    static_a = None if stream_fresh_batches else generate_p1b_dataset("skill_a", "train", n_static_rows, seed=data_seed + 200 + seed)
    static_b = None if stream_fresh_batches else generate_p1b_dataset("skill_b", "train", n_static_rows, seed=data_seed + 300 + seed)

    model_a = copy.deepcopy(model_pre)
    model_a.freeze_outer_shell_for_finetune()
    a_curve, ft_ms, a_sec, a_best = _train_phase(
        model_a,
        "skill_a",
        a_dev_pure3,
        finetune_steps,
        batch_size,
        lr_ft,
        use_elastic,
        device,
        2000 + seed,
        data_seed + 20000 + seed,
        "single_em",
        static_train_ds=static_a,
    )
    default_a = [model_a.macros[0] for _ in range(4)] if arm == "looped_1core" else list(model_a.macros)
    spec_a_ev = summarize_metrics(evaluate_block_sequence(model_a, default_a, a_test_pure3, device))

    model_b = copy.deepcopy(model_pre)
    model_b.freeze_outer_shell_for_finetune()
    b_curve, _, b_sec, b_best = _train_phase(
        model_b,
        "skill_b",
        b_dev_pure3,
        finetune_steps,
        batch_size,
        lr_ft,
        use_elastic,
        device,
        3000 + seed,
        data_seed + 30000 + seed,
        "single_em",
        static_train_ds=static_b,
    )
    default_b = [model_b.macros[0] for _ in range(4)] if arm == "looped_1core" else list(model_b.macros)
    spec_b_ev = summarize_metrics(evaluate_block_sequence(model_b, default_b, b_test_pure3, device))

    wm_d4 = select_best_merge_for_depth(model_pre, model_a, model_b, comp_cal, comp_test, device, "linear", 4)
    wm_d6 = select_best_merge_for_depth(model_pre, model_a, model_b, comp_cal, comp_test, device, "linear", 6)
    ta_d4 = select_best_merge_for_depth(model_pre, model_a, model_b, comp_cal, comp_test, device, "task_arith", 4)
    ta_d6 = select_best_merge_for_depth(model_pre, model_a, model_b, comp_cal, comp_test, device, "task_arith", 6)

    a_3step_em = float(spec_a_ev["per_mode"].get("3A", spec_a_ev)["single_em"])
    b_3step_em = float(spec_b_ev["per_mode"].get("3B", spec_b_ev)["single_em"])

    report: Dict = {
        "arm": arm,
        "seed": seed,
        "run_config": run_config,
        "stream_fresh_batches": stream_fresh_batches,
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
        "specialists_ge_90_single_em": bool(a_3step_em >= 90.0 and b_3step_em >= 90.0),
        "weight_merge_d4_diagnostic": wm_d4,
        "weight_merge_d6": wm_d6,
        "task_arith_d4_diagnostic": ta_d4,
        "task_arith_d6": ta_d6,
        "curves": {"pretrain": pre_curve, "specialist_A": a_curve, "specialist_B": b_curve},
    }

    best_ab_cand = None
    if arm != "looped_1core":
        blocks_map = {"A": list(model_a.macros), "B": list(model_b.macros)}
        cands_ab = build_locked_64_ab_candidates()
        cands_a = build_locked_64_single_model_candidates("A")
        cands_b = build_locked_64_single_model_candidates("B")

        idx_ab, best_ab_cand, cal_ab = select_best_candidate_on_cal(model_pre, blocks_map, cands_ab, comp_cal, device)
        idx_ao, best_ao_cand, cal_ao = select_best_candidate_on_cal(model_pre, blocks_map, cands_a, comp_cal, device)
        idx_bo, best_bo_cand, cal_bo = select_best_candidate_on_cal(model_pre, blocks_map, cands_b, comp_cal, device)

        ab_test = evaluate_block_sequence(model_pre, [blocks_map[t][i] for t, i in best_ab_cand], comp_test, device)
        ao_test = summarize_metrics(
            evaluate_block_sequence(model_pre, [blocks_map[t][i] for t, i in best_ao_cand], comp_test, device)
        )
        bo_test = summarize_metrics(
            evaluate_block_sequence(model_pre, [blocks_map[t][i] for t, i in best_bo_cand], comp_test, device)
        )

        same_a = summarize_metrics(
            evaluate_block_sequence(model_pre, [blocks_map["A"][i] for _, i in best_ab_cand], comp_test, device)
        )
        same_b = summarize_metrics(
            evaluate_block_sequence(model_pre, [blocks_map["B"][i] for _, i in best_ab_cand], comp_test, device)
        )

        def_cand = cands_ab[0]
        def_ab = summarize_metrics(
            evaluate_block_sequence(model_pre, [blocks_map[t][i] for t, i in def_cand], comp_test, device)
        )
        def_same_a = summarize_metrics(
            evaluate_block_sequence(model_pre, [blocks_map["A"][i] for _, i in def_cand], comp_test, device)
        )
        def_same_b = summarize_metrics(
            evaluate_block_sequence(model_pre, [blocks_map["B"][i] for _, i in def_cand], comp_test, device)
        )

        report.update(
            {
                "cal_selected_AB_d6_idx": idx_ab,
                "cal_selected_AB_d6_path": [f"{t}{i}" for t, i in best_ab_cand],
                "cal_selected_AB_d6_cal": cal_ab,
                "cal_selected_AB_d6_test": summarize_metrics(ab_test),
                "cal_selected_AB_d6_per_pair_both_correct": ab_test["per_pair_both_correct"],
                "cal_selected_A_only_d6_path": [f"{t}{i}" for t, i in best_ao_cand],
                "cal_selected_A_only_d6_test": ao_test,
                "cal_selected_B_only_d6_path": [f"{t}{i}" for t, i in best_bo_cand],
                "cal_selected_B_only_d6_test": bo_test,
                "same_path_as_best_AB_A_only_d6_test": same_a,
                "same_path_as_best_AB_B_only_d6_test": same_b,
                "label_free_default_splice_path": [f"{t}{i}" for t, i in def_cand],
                "label_free_default_splice_test": def_ab,
                "default_path_A_only_d6_test": def_same_a,
                "default_path_B_only_d6_test": def_same_b,
            }
        )

        if run_healing:
            report["healing_curve_100_500"] = run_healing_curve(
                model_pre,
                [blocks_map[t][i] for t, i in best_ab_cand],
                comp_test,
                device,
                seed=seed,
                data_seed=data_seed,
            )

    if ckpt_out:
        os.makedirs(os.path.dirname(os.path.abspath(ckpt_out)), exist_ok=True)
        torch.save(
            {
                "cfg": cfg.__dict__,
                "seed": seed,
                "data_seed": data_seed,
                "best_steps": report["best_steps"],
                "best_ab_cand": [list(x) for x in best_ab_cand] if best_ab_cand is not None else None,
                "pre_state_dict": {k: v.detach().cpu() for k, v in model_pre.state_dict().items()},
                "a_macros_state_dict": {k: v.detach().cpu() for k, v in model_a.macros.state_dict().items()},
                "b_macros_state_dict": {k: v.detach().cpu() for k, v in model_b.macros.state_dict().items()},
            },
            ckpt_out,
        )
        report["saved_ckpt_path"] = ckpt_out

    return report


def compare_p1b_runs(
    dot_rep: Dict,
    rival_reps: Sequence[Dict],
    min_margin_pts: float = 10.0,
    floor_threshold_pts: float = 5.0,
) -> Dict:
    """Strict 5-arm gate (`18_review_p1b.md` & `30_review_p1b_fix.md` #1-#3):
      - Requires `dot_elastic` + `dense_jitter` + `dense_inject` + `dense_norm` + `joint_oracle_d6` (same seed).
      - Asserts exact `run_config` equality across all 4-block arms and all shared fields with `joint_oracle_d6`.
      - Gates against `max(dense_norm, dense_inject, dense_jitter)` (`>= +10.0` pts) AND requires paired bootstrap
        95% CI lower bound `> 0` against EVERY dense rival (`dense_jitter`, `dense_inject`, `dense_norm`, ...)."""
    if dot_rep.get("arm") != "dot_elastic":
        raise ValueError("First report must be arm=='dot_elastic'!")
    if dot_rep.get("pretrain_only"):
        raise ValueError("Cannot run full zero-step merge gate on a --pretrain-only report!")
    dot_cfg = dot_rep.get("run_config")
    if not isinstance(dot_cfg, dict):
        raise ValueError("BLOCKING: dot_elastic report is missing 'run_config' dict!")

    seed = int(dot_rep["seed"])
    by_arm: Dict[str, Dict] = {}
    shared_oracle_keys = (
        "task_version",
        "seed",
        "data_seed",
        "d",
        "heads",
        "head_dim",
        "ff",
        "layers_per_macro",
        "pretrain_steps",
        "batch_size",
        "n_cal_items",
        "n_test_items",
        "lr_pre",
        "pretrain_only",
        "stream_fresh_batches",
        "n_static_rows",
    )

    for r in rival_reps:
        r_arm = str(r.get("arm"))
        if r.get("pretrain_only"):
            raise ValueError(f"Rival report {r_arm} is --pretrain-only!")
        if int(r.get("seed", -999)) != seed:
            raise ValueError(f"Seed mismatch in compare_p1b_runs: dot seed={seed}, {r_arm} seed={r.get('seed')}")
        r_cfg = r.get("run_config")
        if not isinstance(r_cfg, dict):
            raise ValueError(f"BLOCKING: Rival report '{r_arm}' is missing 'run_config' dict!")
        if r_arm in (
            "dot_tin_only",
            "dot_tout_only",
            "chen_scalar",
            "dense_jitter",
            "dense_inject",
            "dense_norm",
            "dense_fixed",
        ):
            if r_cfg != dot_cfg:
                diffs = {k: (dot_cfg.get(k), r_cfg.get(k)) for k in set(dot_cfg) | set(r_cfg) if dot_cfg.get(k) != r_cfg.get(k)}
                raise ValueError(f"BLOCKING: run_config mismatch between dot_elastic and {r_arm}: {diffs}")
        elif r_arm == "joint_oracle_d6":
            bad = {k: (dot_cfg.get(k), r_cfg.get(k)) for k in shared_oracle_keys if dot_cfg.get(k) != r_cfg.get(k)}
            if bad or r_cfg.get("n_macro") != 6:
                raise ValueError(f"BLOCKING: run_config mismatch between dot_elastic and joint_oracle_d6: {bad}, n_macro={r_cfg.get('n_macro')}")
        elif r_arm == "looped_1core":
            bad = {k: (dot_cfg.get(k), r_cfg.get(k)) for k in shared_oracle_keys if dot_cfg.get(k) != r_cfg.get(k)}
            if bad or r_cfg.get("finetune_steps") != dot_cfg.get("finetune_steps") or r_cfg.get("lr_ft") != dot_cfg.get("lr_ft"):
                raise ValueError(f"BLOCKING: run_config mismatch between dot_elastic and looped_1core: {bad}")

        if r_arm in by_arm:
            raise ValueError(f"Duplicate rival arm '{r_arm}' passed to compare_p1b_runs!")
        by_arm[r_arm] = r

    for req_arm in ("dense_jitter", "dense_inject", "dense_norm", "joint_oracle_d6"):
        if req_arm not in by_arm:
            raise ValueError(f"BLOCKING: compare_p1b_runs requires a matching-config '{req_arm}' report!")

    oracle_rep = by_arm["joint_oracle_d6"]
    oracle_ok = bool(oracle_rep.get("joint_solves_composed_ge_90_single_em", False))
    oracle_em = float(oracle_rep.get("joint_composed_d6_test", {}).get("single_em", 0.0))

    dense_rival_arms = [
        a for a in ("dense_jitter", "dense_inject", "dense_norm", "chen_scalar", "dense_fixed") if a in by_arm
    ]
    spec_ok_dot = bool(dot_rep.get("specialists_ge_90_single_em", False))
    spec_ok_rivals = all(bool(by_arm[a].get("specialists_ge_90_single_em", False)) for a in dense_rival_arms)

    ab_score = float(dot_rep["cal_selected_AB_d6_test"]["paired_em"])
    dot_pairs = np.asarray(dot_rep["cal_selected_AB_d6_per_pair_both_correct"], dtype=np.float64)

    margins: Dict[str, float] = {
        "dot_64search_A_only_d6": round(ab_score - float(dot_rep["cal_selected_A_only_d6_test"]["paired_em"]), 3),
        "dot_64search_B_only_d6": round(ab_score - float(dot_rep["cal_selected_B_only_d6_test"]["paired_em"]), 3),
        "dot_same_path_A_only_d6": round(ab_score - float(dot_rep["same_path_as_best_AB_A_only_d6_test"]["paired_em"]), 3),
        "dot_same_path_B_only_d6": round(ab_score - float(dot_rep["same_path_as_best_AB_B_only_d6_test"]["paired_em"]), 3),
        "dot_default_path_A_only_d6": round(ab_score - float(dot_rep["default_path_A_only_d6_test"]["paired_em"]), 3),
        "dot_default_path_B_only_d6": round(ab_score - float(dot_rep["default_path_B_only_d6_test"]["paired_em"]), 3),
        "dot_weight_merge_d6": round(ab_score - float(dot_rep["weight_merge_d6"]["test"]["paired_em"]), 3),
        "dot_task_arith_d6": round(ab_score - float(dot_rep["task_arith_d6"]["test"]["paired_em"]), 3),
    }

    paired_cis: Dict[str, List[float]] = {}
    ceiling_headroom_below_10 = False
    all_zero_step_scores: List[float] = [
        ab_score,
        float(dot_rep["weight_merge_d6"]["test"]["paired_em"]),
        float(dot_rep["task_arith_d6"]["test"]["paired_em"]),
    ]

    for r_arm, r in by_arm.items():
        if r_arm == "joint_oracle_d6":
            continue
        if "cal_selected_AB_d6_test" in r:
            r_sc = float(r["cal_selected_AB_d6_test"]["paired_em"])
            all_zero_step_scores.append(r_sc)
            if 100.0 - r_sc < min_margin_pts:
                ceiling_headroom_below_10 = True
            margins[f"{r_arm}_AB_d6"] = round(ab_score - r_sc, 3)
            if "cal_selected_AB_d6_per_pair_both_correct" in r:
                r_pairs = np.asarray(r["cal_selected_AB_d6_per_pair_both_correct"], dtype=np.float64)
                diff = 100.0 * (dot_pairs - r_pairs)
                rng = np.random.default_rng(901)
                boots = [float(diff[rng.integers(0, len(diff), size=len(diff))].mean()) for _ in range(3000)]
                paired_cis[f"{r_arm}_AB_d6"] = [
                    round(float(np.percentile(boots, 2.5)), 3),
                    round(float(np.percentile(boots, 97.5)), 3),
                ]
        wm_sc = float(r["weight_merge_d6"]["test"]["paired_em"])
        ta_sc = float(r["task_arith_d6"]["test"]["paired_em"])
        all_zero_step_scores.extend([wm_sc, ta_sc])
        margins[f"{r_arm}_weight_merge_d6"] = round(ab_score - wm_sc, 3)
        margins[f"{r_arm}_task_arith_d6"] = round(ab_score - ta_sc, 3)

    strongest_dense_pool = tuple(
        a for a in ("dense_norm", "dense_inject", "dense_jitter", "chen_scalar") if a in by_arm
    )
    strongest_dense_arm = max(
        strongest_dense_pool,
        key=lambda a: float(by_arm[a]["cal_selected_AB_d6_test"]["paired_em"]),
    )
    strongest_dense_score = float(by_arm[strongest_dense_arm]["cal_selected_AB_d6_test"]["paired_em"])
    margins["max_dense_rival_AB_d6"] = round(ab_score - strongest_dense_score, 3)

    all_ge_10 = all(v >= min_margin_pts for v in margins.values())
    ci_all_dense_rivals_gt_0 = all(
        bool(paired_cis.get(f"{a}_AB_d6", [-1.0, -1.0])[0] > 0.0) for a in dense_rival_arms
    )
    universal_floor = all(sc < floor_threshold_pts for sc in all_zero_step_scores)

    if not oracle_ok:
        status = "UNDECIDED_ORACLE_BELOW_90"
    elif not (spec_ok_dot and spec_ok_rivals):
        status = "UNDECIDED_SPECIALISTS_BELOW_90"
    elif all_ge_10 and ci_all_dense_rivals_gt_0:
        status = "PASS_ZERO_STEP_10PT_GATE"
    elif universal_floor:
        status = "UNDECIDED_ZERO_STEP_FLOOR_ALL_ARMS_BELOW_5PCT"
    elif ceiling_headroom_below_10:
        status = "UNDECIDED_CEILING_HEADROOM_BELOW_10PTS"
    else:
        status = "NO_GO_BELOW_10PT_MARGIN"

    return {
        "seed": seed,
        "status": status,
        "joint_oracle_d6_single_em": oracle_em,
        "joint_oracle_ge_90": oracle_ok,
        "dot_specialists_ge_90": spec_ok_dot,
        "rival_specialists_ge_90": spec_ok_rivals,
        "dot_AB_d6_paired_em": ab_score,
        "strongest_dense_rival_arm": strongest_dense_arm,
        "strongest_dense_rival_AB_d6_paired_em": strongest_dense_score,
        "margin_vs_max_dense_rival_pts": margins["max_dense_rival_AB_d6"],
        "paired_ci95_vs_strongest_dense_rival_pts": paired_cis[f"{strongest_dense_arm}_AB_d6"],
        "ci_gt_0_all_dense_rivals": ci_all_dense_rivals_gt_0,
        "max_zero_step_paired_em_any_arm": round(max(all_zero_step_scores), 2),
        "universal_zero_step_floor_below_5pct": universal_floor,
        "ceiling_headroom_below_10": ceiling_headroom_below_10,
        "margins_pts": margins,
        "paired_bootstrap_ci95_pts": paired_cis,
    }


def run_healing_from_saved_ckpt(ckpt_path: str, device_str: str = "cpu") -> Dict:
    device = torch.device(device_str)
    bundle = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = Reg16Config(**bundle["cfg"])
    seed = int(bundle["seed"])
    data_seed = int(bundle["data_seed"])
    model_pre = Reg16ElasticBackbone(cfg).to(device)
    model_pre.load_state_dict(bundle["pre_state_dict"])
    model_a = copy.deepcopy(model_pre)
    model_a.macros.load_state_dict(bundle["a_macros_state_dict"])
    model_b = copy.deepcopy(model_pre)
    model_b.macros.load_state_dict(bundle["b_macros_state_dict"])
    blocks_map = {"A": list(model_a.macros), "B": list(model_b.macros)}
    cand = [(str(t), int(i)) for t, i in bundle["best_ab_cand"]]
    comp_test = generate_p1b_dataset("composed", "test", 1024, seed=data_seed + 8, paired_perturbation=True)
    return {
        "arm": cfg.arm,
        "seed": seed,
        "ckpt_path": ckpt_path,
        "healed_path": [f"{t}{i}" for t, i in cand],
        "healing_curve_100_500": run_healing_curve(
            model_pre, [blocks_map[t][i] for t, i in cand], comp_test, device, seed=seed, data_seed=data_seed
        ),
    }


# -----------------------------------------------------------------------------
# 8. CPU Unit Tests & Empirical Pretrain Learnability Proof (`1A` & `1B` >> Heuristics!)
# -----------------------------------------------------------------------------

class P1bReg16CPUTests(unittest.TestCase):
    def test_bijection_noncommutativity_split_disjointness_and_zero_answer_in_input(self):
        tr_a = {tuple(x.tolist()) for x in _RULE_A_TABLES["train"]}
        ca_a = {tuple(x.tolist()) for x in _RULE_A_TABLES["cal"]}
        te_a = {tuple(x.tolist()) for x in _RULE_A_TABLES["test"]}
        self.assertEqual(len(tr_a & ca_a), 0)
        self.assertEqual(len(tr_a & te_a), 0)
        self.assertEqual(len(ca_a & te_a), 0)
        self.assertEqual(len(tr_a) + len(ca_a) + len(te_a), 7 ** 4)

        tr_b = {tuple(x.tolist()) for x in _RULE_B_TABLES["train"]}
        ca_b = {tuple(x.tolist()) for x in _RULE_B_TABLES["cal"]}
        te_b = {tuple(x.tolist()) for x in _RULE_B_TABLES["test"]}
        self.assertEqual(len(tr_b & ca_b), 0)
        self.assertEqual(len(tr_b & te_b), 0)
        self.assertEqual(len(ca_b & te_b), 0)
        self.assertEqual(len(tr_b) + len(ca_b) + len(te_b), 7 ** 4)

        ds_comp = generate_p1b_dataset("composed", "test", 128, seed=7, paired_perturbation=True)
        self.assertEqual(ds_comp["tokens"].shape, (256, SEQ_LEN))

        rng = np.random.default_rng(42)
        non_comm = 0
        for i in range(64):
            ra = _RULE_A_TABLES["test"][i % len(_RULE_A_TABLES["test"])]
            rb = _RULE_B_TABLES["test"][i % len(_RULE_B_TABLES["test"])]
            r0 = rng.integers(0, MOD_P, size=N_REG, dtype=np.int64)
            f_ab, _ = execute_tape(r0, [TOK_OP_A] * 3 + [TOK_OP_B] * 3, ra, rb)
            f_ba, _ = execute_tape(r0, [TOK_OP_B] * 3 + [TOK_OP_A] * 3, ra, rb)
            if not np.array_equal(f_ab, f_ba):
                non_comm += 1
        self.assertEqual(non_comm, 64)

    def test_compare_gate_blocks_missing_arms_config_mismatch_ci_and_flags_floor(self):
        reps = {}
        for arm in ("dot_elastic", "dense_jitter", "dense_inject", "dense_norm", "joint_oracle_d6"):
            reps[arm] = train_and_evaluate_p1b(
                arm=arm,
                seed=0,
                pretrain_steps=4,
                finetune_steps=4,
                batch_size=8,
                n_cal_items=8,
                n_test_items=8,
                d=32,
                heads=4,
                head_dim=8,
                ff=64,
                device_str="cpu",
            )
        # 1) Missing any required arm (dense_jitter, dense_inject, dense_norm, joint_oracle_d6) -> MUST raise ValueError!
        for drop_arm in ("dense_jitter", "dense_inject", "dense_norm", "joint_oracle_d6"):
            rem = [reps[a] for a in ("dense_jitter", "dense_inject", "dense_norm", "joint_oracle_d6") if a != drop_arm]
            with self.assertRaises(ValueError):
                compare_p1b_runs(reps["dot_elastic"], rem)

        # 2) run_config mismatch (e.g. d=16 or pretrain_steps=2 or --no-stream on dense_jitter / dense_norm / oracle) -> ValueError!
        bad_jit = copy.deepcopy(reps["dense_jitter"])
        bad_jit["run_config"]["d"] = 16
        with self.assertRaises(ValueError):
            compare_p1b_runs(reps["dot_elastic"], [bad_jit, reps["dense_inject"], reps["dense_norm"], reps["joint_oracle_d6"]])

        bad_ora = copy.deepcopy(reps["joint_oracle_d6"])
        bad_ora["run_config"]["stream_fresh_batches"] = False
        with self.assertRaises(ValueError):
            compare_p1b_runs(reps["dot_elastic"], [reps["dense_jitter"], reps["dense_inject"], reps["dense_norm"], bad_ora])

        # 3) Low oracle (< 90%) -> MUST return UNDECIDED_ORACLE_BELOW_90 even if fake DOT has 100%!
        fake_dot = copy.deepcopy(reps["dot_elastic"])
        fake_dot["specialists_ge_90_single_em"] = True
        fake_dot["cal_selected_AB_d6_test"]["paired_em"] = 100.0
        fake_dot["cal_selected_AB_d6_per_pair_both_correct"] = [1.0] * 8
        low_ora = copy.deepcopy(reps["joint_oracle_d6"])
        low_ora["joint_solves_composed_ge_90_single_em"] = False
        cmp_low_ora = compare_p1b_runs(
            fake_dot, [reps["dense_jitter"], reps["dense_inject"], reps["dense_norm"], low_ora]
        )
        self.assertEqual(cmp_low_ora["status"], "UNDECIDED_ORACLE_BELOW_90")

        # 4) Oracle >= 90% & specialists >= 90%, but all zero-step arms < 5% -> UNDECIDED_ZERO_STEP_FLOOR_ALL_ARMS_BELOW_5PCT
        hi_ora = copy.deepcopy(reps["joint_oracle_d6"])
        hi_ora["joint_solves_composed_ge_90_single_em"] = True
        hi_ora["joint_composed_d6_test"]["single_em"] = 96.0
        rivals_ok = []
        for a in ("dense_jitter", "dense_inject", "dense_norm"):
            rc = copy.deepcopy(reps[a])
            rc["specialists_ge_90_single_em"] = True
            rc["cal_selected_AB_d6_test"]["paired_em"] = 0.0
            rc["cal_selected_AB_d6_per_pair_both_correct"] = [0.0] * 8
            rc["weight_merge_d6"]["test"]["paired_em"] = 0.0
            rc["task_arith_d6"]["test"]["paired_em"] = 0.0
            rivals_ok.append(rc)
        floor_dot = copy.deepcopy(reps["dot_elastic"])
        floor_dot["specialists_ge_90_single_em"] = True
        floor_dot["cal_selected_AB_d6_test"]["paired_em"] = 0.0
        floor_dot["cal_selected_AB_d6_per_pair_both_correct"] = [0.0] * 8
        floor_dot["weight_merge_d6"]["test"]["paired_em"] = 0.0
        floor_dot["task_arith_d6"]["test"]["paired_em"] = 0.0
        cmp_floor = compare_p1b_runs(floor_dot, rivals_ok + [hi_ora])
        self.assertEqual(cmp_floor["status"], "UNDECIDED_ZERO_STEP_FLOOR_ALL_ARMS_BELOW_5PCT")

        # 5) CI gate enforced on dense_inject & dense_norm too (not just dense_jitter):
        #    Give dot 50% ([1,1,1,1,0,0,0,0]), jitter 0%, inject 37.5% ([0,0,0,0,1,1,1,0] -> margin +12.5 >= 10,
        #    but discordant pairs give wide CI crossing 0!), norm 0% -> MUST FAIL CI gate (NO_GO_BELOW_10PT_MARGIN)!
        win_dot = copy.deepcopy(floor_dot)
        win_dot["cal_selected_AB_d6_test"]["paired_em"] = 50.0
        win_dot["cal_selected_AB_d6_per_pair_both_correct"] = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        for k in ("cal_selected_A_only_d6_test", "cal_selected_B_only_d6_test", "same_path_as_best_AB_A_only_d6_test",
                  "same_path_as_best_AB_B_only_d6_test", "default_path_A_only_d6_test", "default_path_B_only_d6_test"):
            win_dot[k]["paired_em"] = 0.0
        riv_ci = copy.deepcopy(rivals_ok)
        riv_ci[1]["cal_selected_AB_d6_test"]["paired_em"] = 37.5  # dense_inject +12.5 margin, but CI crosses 0!
        riv_ci[1]["cal_selected_AB_d6_per_pair_both_correct"] = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]
        cmp_ci_fail = compare_p1b_runs(win_dot, riv_ci + [hi_ora])
        self.assertEqual(cmp_ci_fail["strongest_dense_rival_arm"], "dense_inject")
        self.assertFalse(cmp_ci_fail["ci_gt_0_all_dense_rivals"])
        self.assertEqual(cmp_ci_fail["status"], "NO_GO_BELOW_10PT_MARGIN")

    def test_shared_init_freeze_and_step0_dot_vs_dense_norm_equivalence(self):
        arms_to_check = (
            "dot_elastic",
            "dot_tin_only",
            "dot_tout_only",
            "chen_scalar",
            "dense_jitter",
            "dense_inject",
            "dense_norm",
        )
        models = {}
        for arm in arms_to_check:
            torch.manual_seed(99)
            models[arm] = Reg16ElasticBackbone(Reg16Config(arm=arm, d=48, heads=4, head_dim=12, ff=96))

        sd_ref = dict(models["dense_jitter"].named_parameters())
        for arm in arms_to_check:
            sd_cur = dict(models[arm].named_parameters())
            for k in sd_ref:
                self.assertEqual(float((sd_cur[k].detach() - sd_ref[k].detach()).abs().max()), 0.0)

        # Verify exact translator parameter split:
        #   T_in = d^2 + 18d, T_out = d^2 + 18d, T_in + T_out = 2*(d^2 + 18d), chen_scalar = 2d + 1
        d = 48
        t_half_expected = d * d + (N_REG + 2) * d
        n_base = sum(p.numel() for p in models["dense_norm"].parameters())
        self.assertEqual(sum(p.numel() for p in models["dot_tin_only"].parameters()), n_base + t_half_expected)
        self.assertEqual(sum(p.numel() for p in models["dot_tout_only"].parameters()), n_base + t_half_expected)
        self.assertEqual(sum(p.numel() for p in models["dot_elastic"].parameters()), n_base + 2 * t_half_expected)
        self.assertEqual(sum(p.numel() for p in models["chen_scalar"].parameters()), n_base + 2 * d + 1)
        self.assertTrue(hasattr(models["dot_tin_only"], "w_in_prog") and not hasattr(models["dot_tin_only"], "w_out_prog"))
        self.assertTrue(hasattr(models["dot_tout_only"], "w_out_prog") and not hasattr(models["dot_tout_only"], "w_in_prog"))
        self.assertTrue(hasattr(models["chen_scalar"], "chen_alpha") and not hasattr(models["chen_scalar"], "w_in_prog"))
        self.assertAlmostEqual(float(models["chen_scalar"].chen_alpha.item()), 0.25, places=6)

        # At step 0 (before training):
        #   - dot_elastic, dot_tin_only, dot_tout_only, and dense_norm are forward-identical!
        #   - chen_scalar and dense_inject are forward-identical!
        tok = torch.randint(0, VOCAB_SIZE, (4, SEQ_LEN))
        with torch.no_grad():
            lg_nrm, il_nrm = models["dense_norm"](tok, return_intermediate_logits=True)
            for arm in ("dot_elastic", "dot_tin_only", "dot_tout_only"):
                lg_c, il_c = models[arm](tok, return_intermediate_logits=True)
                self.assertLess(float((lg_c - lg_nrm).abs().max()), 1e-5)
                for l1, l2 in zip(il_c, il_nrm):
                    self.assertLess(float((l1 - l2).abs().max()), 1e-5)

            lg_inj, il_inj = models["dense_inject"](tok, return_intermediate_logits=True)
            lg_chn, il_chn = models["chen_scalar"](tok, return_intermediate_logits=True)
            self.assertLess(float((lg_chn - lg_inj).abs().max()), 1e-5)
            for l1, l2 in zip(il_chn, il_inj):
                self.assertLess(float((l1 - l2).abs().max()), 1e-5)

        # Verify gradients flow immediately at step 0 into W_in, W_out, and chen_scalar's (chen_alpha, norm_e_in, norm_t_in)
        targ = torch.randint(0, MOD_P, (4, N_REG))
        stp = torch.randint(0, MOD_P, (4, 6, N_REG))
        for arm, attr in (("dot_tin_only", "w_in_prog"), ("dot_tout_only", "w_out_prog")):
            fl, il = models[arm](tok, return_intermediate_logits=True)
            loss = compute_dense_and_intermediate_loss(fl, il, targ, stp)
            loss.backward()
            w_grad = getattr(models[arm], attr).weight.grad
            self.assertIsNotNone(w_grad)
            self.assertGreater(float(w_grad.norm().item()), 0.0)
            models[arm].zero_grad(set_to_none=True)

        fl_c, il_c = models["chen_scalar"](tok, return_intermediate_logits=True)
        loss_c = compute_dense_and_intermediate_loss(fl_c, il_c, targ, stp)
        loss_c.backward()
        self.assertIsNotNone(models["chen_scalar"].chen_alpha.grad)
        self.assertGreater(abs(float(models["chen_scalar"].chen_alpha.grad.item())), 0.0)
        self.assertGreater(float(models["chen_scalar"].norm_e_in.weight.grad.norm().item()), 0.0)
        self.assertGreater(float(models["chen_scalar"].norm_t_in.weight.grad.norm().item()), 0.0)
        models["chen_scalar"].zero_grad(set_to_none=True)

        # Verify identical freeze boundary (only macros.* trainable) and full train_and_evaluate_p1b + ckpt compatibility
        for arm in arms_to_check:
            models[arm].freeze_outer_shell_for_finetune()
            for n, p in models[arm].named_parameters():
                self.assertEqual(p.requires_grad, n.startswith("macros."))

        for arm in ("dot_tin_only", "dot_tout_only", "chen_scalar"):
            rep = train_and_evaluate_p1b(
                arm=arm, seed=0, pretrain_steps=2, finetune_steps=2, batch_size=8,
                n_cal_items=8, n_test_items=8, d=32, heads=4, head_dim=8, ff=64, device_str="cpu",
            )
            self.assertEqual(rep["arm"], arm)
            self.assertIn("cal_selected_AB_d6_test", rep)

    def test_seam_only_linear_stitching_freezes_6_blocks_and_matches_step0_across_arms(self):
        comp_ds = generate_p1b_dataset("composed", "test", 8, seed=123, paired_perturbation=True)
        tok = torch.as_tensor(comp_ds["tokens"][:4], dtype=torch.long)
        for arm in ("dot_elastic", "dot_tin_only", "dot_tout_only", "chen_scalar", "dense_inject", "dense_norm", "dense_jitter"):
            torch.manual_seed(101)
            m = Reg16ElasticBackbone(Reg16Config(arm=arm, d=32, heads=4, head_dim=8, ff=64))
            blks = [m.macros[0], m.macros[1], m.macros[2], m.macros[1], m.macros[2], m.macros[3]]
            snap_before = [
                {k: v.detach().clone() for k, v in b.state_dict().items()}
                for b in blks
            ]
            seam0 = IdentityInitSeamLinear(32)
            self.assertEqual(sum(p.numel() for p in seam0.parameters()), 32 * 32)
            self.assertLess(float((seam0.effective_weight().detach() - torch.eye(32)).abs().max()), 1e-6)
            with torch.no_grad():
                lg_plain, _ = m.forward_blocks(tok, blks, return_intermediate_logits=False)
                lg_seam0, _ = m.forward_blocks(tok, blks, return_intermediate_logits=False, seam_proj=seam0, seam_after_idx=2)
                self.assertEqual(float((lg_plain - lg_seam0).abs().max()), 0.0)

            curve = run_healing_curve(
                m,
                blks,
                comp_ds,
                torch.device("cpu"),
                checkpoints=(2, 4),
                batch_size=8,
                lr=2e-3,
                seed=0,
                data_seed=20270101,
                seam_only=True,
                seam_after_idx=2,
            )
            self.assertIn("heal_2", curve)
            self.assertIn("heal_4", curve)
            # Confirm input block objects were untouched AND verify grad flows ONLY to W_seam (never to blocks or shell)
            for b, sb in zip(blks, snap_before):
                for k, v in b.state_dict().items():
                    self.assertEqual(float((v - sb[k]).abs().max()), 0.0)

            # Direct 1-step gradient isolation check: only seam.delta.weight gets grad!
            for p in m.parameters():
                p.requires_grad_(False)
            seam1 = IdentityInitSeamLinear(32)
            fl, il = m.forward_blocks(tok, blks, return_intermediate_logits=True, seam_proj=seam1, seam_after_idx=2)
            fin = torch.as_tensor(comp_ds["target_final"][:4], dtype=torch.long)
            stp = torch.as_tensor(comp_ds["step_targets"][:4], dtype=torch.long)
            loss = compute_dense_and_intermediate_loss(fl, il, fin, stp)
            loss.backward()
            self.assertIsNotNone(seam1.delta.weight.grad)
            self.assertGreater(float(seam1.delta.weight.grad.norm().item()), 0.0)
            for p in m.parameters():
                self.assertIsNone(p.grad)


def run_cpu_learnability_precheck(steps_pre: int = 1200) -> Dict:
    """Empirical CPU learnability proof (`18_review_p1b.md` #2 & #3):
    Runs streaming fresh-batch `--pretrain-only` (`d = 128`, `batch = 96`, `1,200` steps) on CPU for BOTH
    `dense_jitter` AND `dot_elastic`, reporting per-submode (`0step`, `1A`, `1B`, `1A1B`) Single EM & per-register
    accuracy on unseen test rules alongside analytical heuristic ceilings (`copy_r0`, `perm_no_swap`, `shift_no_feistel`)."""
    t0 = time.time()
    arms_out = {}
    for arm in ("dense_jitter", "dot_elastic"):
        rep = train_and_evaluate_p1b(
            arm=arm,
            seed=0,
            pretrain_steps=steps_pre,
            batch_size=96,
            n_cal_items=128,
            n_test_items=256,
            lr_pre=3e-3,
            d=128,
            heads=8,
            head_dim=16,
            ff=384,
            pretrain_only=True,
            stream_fresh_batches=True,
            device_str="cpu",
        )
        arms_out[arm] = {
            "train_sec": rep["train_sec_pretrain"],
            "best_step": rep["best_step_pretrain"],
            "shallow_pretrain_test": rep["shallow_pretrain_test"],
            "trivial_heuristic_ceilings": rep["trivial_heuristic_ceilings_on_pretrain_test"],
        }

    param_counts = {
        arm: sum(p.numel() for p in Reg16ElasticBackbone(Reg16Config(arm=arm)).parameters() if p.requires_grad)
        for arm in ALL_ARMS
    }
    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "rule_split_counts": {
            "rule_a": {k: int(len(v)) for k, v in _RULE_A_TABLES.items()},
            "rule_b": {k: int(len(v)) for k, v in _RULE_B_TABLES.items()},
        },
        "chance_per_reg_acc_pct": round(100.0 / MOD_P, 2),
        "chance_nll": round(math.log(MOD_P), 4),
        "chance_all16_board_em_pct": 0.0,
        "cpu_streaming_pretrain_d128_1200steps": arms_out,
        "param_counts_d256": param_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="R57 P1' 16-Register Dense-Supervision Compositional Merging (v2)")
    parser.add_argument("--test", action="store_true", help="Run CPU unit tests")
    parser.add_argument("--precheck", action="store_true", help="Run empirical CPU 1A/1B learnability proof")
    parser.add_argument("--train", action="store_true", help="Run training (+ merging unless --pretrain-only)")
    parser.add_argument("--pretrain-only", action="store_true", help="Run fast pretrain-only pilot checking 1A & 1B EM")
    parser.add_argument("--no-stream", action="store_true", help="Disable fresh batch streaming and use static pool")
    parser.add_argument("--arm", type=str, default="dot_elastic", choices=ALL_ARMS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pretrain-steps", type=int, default=12000)
    parser.add_argument("--finetune-steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--run-healing", action="store_true")
    parser.add_argument("--ckpt-out", type=str, default="")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--heal-from-ckpt", type=str, default="", help="Run 100/500-step healing from saved .pt bundle")
    parser.add_argument("--compare", nargs="+", default=None, help="Compare dot_elastic JSON against rival JSONs")
    args = parser.parse_args()

    if args.heal_from_ckpt:
        txt = json.dumps(run_healing_from_saved_ckpt(args.heal_from_ckpt, device_str=args.device), indent=2)
        print(txt)
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(txt + "\n")
        return

    if args.compare:
        with open(args.compare[0], "r", encoding="utf-8") as f:
            dot_r = json.load(f)
        rivs = []
        for p in args.compare[1:]:
            with open(p, "r", encoding="utf-8") as f:
                rivs.append(json.load(f))
        print(json.dumps(compare_p1b_runs(dot_r, rivs), indent=2))
        return

    if args.train:
        ckpt_p = args.ckpt_out
        if not ckpt_p and args.out and not args.pretrain_only:
            stem = args.out[:-5] if args.out.endswith(".json") else args.out
            ckpt_p = stem + ".pt"
        rep = train_and_evaluate_p1b(
            arm=args.arm,
            seed=args.seed,
            pretrain_steps=args.pretrain_steps,
            finetune_steps=args.finetune_steps,
            batch_size=args.batch_size,
            pretrain_only=args.pretrain_only,
            stream_fresh_batches=not args.no_stream,
            run_healing=args.run_healing,
            ckpt_out=ckpt_p,
            device_str=args.device,
        )
        txt = json.dumps(rep, indent=2)
        print(txt)
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(txt + "\n")
        return

    run_both = not (args.test or args.precheck)
    if args.test or run_both:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(P1bReg16CPUTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        if not res.wasSuccessful():
            raise SystemExit(1)
    if args.precheck or run_both:
        print(json.dumps(run_cpu_learnability_precheck(), indent=2))


if __name__ == "__main__":
    main()
