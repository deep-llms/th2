"""LM Specialist Composition & Interface-Healing Pilot (`P1'` -> `d768 57.8M` DOT LM).

Implements the full council-agreed design from:
  - `temp/council/R57/61_brief_b200_lm_compose.md`
  - `temp/council/R57/62_gemini.md` (§2-§4)
  - `temp/council/R57/62_codex.md` (items 1-4)

Base Architectures (`efficient_llm/warm_order/loop_screen.py`, `(1, 6, 1)` layout, `d = 768`):
  `P0 = "dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_"`
  - `eqw2`        (`P0 + "eqw2"`)       : DOT paired translators (`T_in`, `T_out`)
  - `bo_all_eqw2` (`P0 + "bo_all_eqw2"`): Chen et al. (`arXiv:2609.19107`) `Norm(s) + alpha * e` boundary (`bo_alpha`)
  - `xA_eqw2`     (`P0 + "xA_eqw2"`)    : Same `(1, 6, 1)` backbone with both translators off (`tin_off=True, final_t=False`)

Data (`R41` / `DOT_R41` = `dot_r41_data_20261229`, `PackedRows` `.bin` + `.starts`, `512` tokens/row):
  - Sources: `opc` (650k train), `finemath` (470k train), `codeio` (20.75k train), `edu` (`cal`/`test` transfer check).
  - Scoring mask matches `scripts/r37_eval.py`: positions `t >= model.c.prefix` (`32`) with `starts[:, t] == 0`
    (excludes first token of joined documents `starts == 1` and CodeI/O EOS padding `starts == 2`).
  - Strict disjoint partition seeded ONLY by `(41, seed, source)` (identical rows across all arms, stacks, and LRs):
      * Specialist fine-tuning (`--finetune-core {opc,finemath}`): first `ft_steps * ft_batch` (`8,192 * 32 = 262,144`)
        permuted rows of that domain (`0` repeats).
      * Composition healing (`--compose`): reserved unused tail starting at `ft_reserve_rows` (`262,144` for `opc` and
        `finemath`, `0` for `codeio`), mixed identically per step (`default: 12 opc + 12 finemath + 8 codeio = 32`).

Modes:
  1. `--finetune-core {opc,finemath}`:
       Freeze outer shell (`embed`, `blocks[0]`, `prelude_extra`, `translators`, `t_mid_more`, `bo_alpha`, `blocks[3]`,
       `coda_extra`, `head_output_norm`), open ONLY the 6 core blocks (`blocks[1], blocks[2], *core_extra`, `42.48M`
       params at `d = 768`), fresh `AdamW`, `8,192` steps x `32`, peak LR `4.2e-4` (`30%` of `1.4e-3` pretrain peak),
       `R ~ U{1, 2}` full backprop (`train_steps = (0, R)`).
  2. `--soup`:
       Verify each specialist wins on its own domain on `cal` before composing; sweep 0-step linear weight soup
       `Core_soup(lam) = (1 - lam) * Core_C + lam * Core_M` over `lam in {0.25, 0.35, 0.50, 0.65, 0.75}` at `R = 2` on
       `cal` (`macro_cal` over `opc, finemath, codeio`), lock `lam*`, save `core_soup_star.pt`, and score `cal` + `test`.
  3. `--compose --stack {c_to_m,m_to_c,soup_to_soup,pre_to_pre,all}`:
       Attach two untied 6-block cores (`loop 1 -> Core_1`, `loop 2 -> Core_2` via `DotPair.loop_layers`), freeze shell,
       open both cores (`2 x 42.48M = 84.96M` trainable params), sweep LR grid (`{1e-4, 3e-4, 1e-3, 3e-3}`) on identical
       reserved `R41` healing batches at `R = 2` full backprop, evaluate checkpoints `0, 50, 100, 200, 500, 1000`, and
       run specialist-retention / loop-erasure diagnostics on the `cal`-selected checkpoint.
       Includes BOTH controls:
         * `soup_to_soup` (Codex R57/62 §2 decisive control): 2 untied copies of `Core_soup(lam*)` healed identically.
         * `pre_to_pre`   (Gemini R57/62 §3.2 control)      : 2 untied copies of base `Core_pre` healed identically.
  4. `--drop-core`:
       Evaluate healed `[Core_1 -> Core_2]` against `[Core_1 -> Core_1]` (`R=2`), `[Core_2 -> Core_2]` (`R=2`),
       `[Core_pre -> Core_2]` (`R=2`, Codex §3 direct loop-1 replacement on identical rows keeping `e` and `Core_2`),
       `[Core_1 -> Core_pre]` (`R=2`), and single-loop `R=1` (`[Core_1]`, `[Core_2]`), reporting per-domain NLL deltas.
  5. `--compare`:
       Lock common milestone `t* in {100, 200, 500}`, `LR*`, and `order*` strictly on `cal`, then report `test` for both
       orders, per-domain NLL (`opc, finemath, codeio, edu`), 3-domain macro-NLL, paired row-level bootstrap 95% CIs,
       Codex's decisive interface gain `G_X = NLL(soup->soup healed) - NLL(C->M healed)` across architectures, and gates.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from efficient_llm.warm_order.adaptation_runtime import measurement_runtime, training_runtime
from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
from efficient_llm.warm_order.loop_screen import SPECS, config_for, make_model, native_path
from efficient_llm.warm_order.model import Config
from efficient_llm.warm_order.r37_data import ROW, PackedRows

P0_PREFIX = "dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_"
ARM_ALIASES: Dict[str, str] = {
    "eqw2": P0_PREFIX + "eqw2",
    "dot": P0_PREFIX + "eqw2",
    "bo_all_eqw2": P0_PREFIX + "bo_all_eqw2",
    "bo_all": P0_PREFIX + "bo_all_eqw2",
    "xA_eqw2": P0_PREFIX + "xA_eqw2",
    "xA": P0_PREFIX + "xA_eqw2",
    "xB_eqw2": P0_PREFIX + "xB_eqw2",  # T_in only (final_t=False); council R57/81-82: LM analogue of P1'' dot_tin_only
    "xB": P0_PREFIX + "xB_eqw2",
}

MACRO_DOMAINS: Tuple[str, ...] = ("opc", "finemath", "codeio")
EVAL_SOURCES_CAL: Tuple[str, ...] = ("opc", "finemath", "codeio", "edu")
EVAL_SOURCES_TEST: Tuple[str, ...] = ("opc", "finemath", "codeio", "edu")
DEFAULT_SOUP_LAMBDAS: Tuple[float, ...] = (0.25, 0.35, 0.50, 0.65, 0.75)
DEFAULT_HEAL_LRS: Tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3)
DEFAULT_HEAL_CHECKPOINTS: Tuple[int, ...] = (0, 50, 100, 200, 500, 1000)
CANDIDATE_MILESTONES: Tuple[int, ...] = (100, 200, 500)
ALL_STACK_KINDS: Tuple[str, ...] = ("c_to_m", "m_to_c", "soup_to_soup", "pre_to_pre")


# -----------------------------------------------------------------------------
# 1. Arm Resolution, Base Checkpoint Loading & Strict Core-Only Freezing
# -----------------------------------------------------------------------------

def resolve_arm_name(arm: str) -> str:
    if arm in ARM_ALIASES:
        return ARM_ALIASES[arm]
    if arm in SPECS:
        return arm
    cand = P0_PREFIX + arm
    if cand in SPECS:
        return cand
    raise ValueError(f"Unknown arm {arm!r} (not in ARM_ALIASES or SPECS)")


def short_arm_tag(full_arm: str) -> str:
    if full_arm.startswith(P0_PREFIX):
        return full_arm[len(P0_PREFIX):]
    return full_arm


def resolve_terminal_ckpt_path(run_or_ckpt: Optional[Path], full_arm: str, seed: int) -> Path:
    if run_or_ckpt is None:
        raise ValueError("Must pass --run / --base-ckpt unless --random-init is set!")
    p = Path(run_or_ckpt)
    if p.is_file():
        return p
    cands = [
        p / "terminal.pt",
        p / f"s{seed}" / full_arm / "terminal.pt",
        p / "run" / f"s{seed}" / full_arm / "terminal.pt",
    ]
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Could not find terminal.pt under {p} (checked {[str(c) for c in cands]})")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def core_block_list(model: nn.Module) -> List[nn.Module]:
    """Return the 6 core blocks `[blocks[1], blocks[2], *core_extra]` of a `(1, 6, 1)` `DotPair` model."""
    blocks = [model.blocks[1], model.blocks[2], *list(getattr(model, "core_extra", ()))]
    if len(blocks) != 6:
        raise ValueError(f"Expected 6 core blocks for (1,6,1) DotPair, got {len(blocks)}")
    return blocks


def extract_core_state_dict(model_or_blocks) -> Dict[str, torch.Tensor]:
    if isinstance(model_or_blocks, (list, tuple, nn.ModuleList)):
        ml = nn.ModuleList(list(model_or_blocks))
    else:
        ml = nn.ModuleList(core_block_list(model_or_blocks))
    return {k: v.detach().cpu().clone() for k, v in ml.state_dict().items()}


def load_core_state_into_blocks(blocks: Sequence[nn.Module], core_sd: Dict[str, torch.Tensor], device: torch.device) -> None:
    ml = nn.ModuleList(list(blocks))
    ref_sd = ml.state_dict()
    ml.load_state_dict(
        {k: v.to(device=device, dtype=ref_sd[k].dtype) for k, v in core_sd.items()},
        strict=True,
    )


def extract_core_sd_from_full_model_sd(full_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Support loading core weights either from a compact `core_state_dict` (`0.*..5.*`) or a full `terminal.pt` dict."""
    out: Dict[str, torch.Tensor] = {}
    mapping = [
        ("blocks.1.", "0."),
        ("blocks.2.", "1."),
        ("core_extra.0.", "2."),
        ("core_extra.1.", "3."),
        ("core_extra.2.", "4."),
        ("core_extra.3.", "5."),
    ]
    for k, v in full_sd.items():
        for src_p, dst_p in mapping:
            if k.startswith(src_p):
                out[dst_p + k[len(src_p):]] = v.detach().cpu().clone()
                break
    if not out:
        raise ValueError("Could not find blocks.1/2 or core_extra.* in full model state_dict")
    return out


def read_core_bundle(
    path: Path,
    expected_arm: str,
    expected_base_sha: Optional[str] = None,
    expected_domain: Optional[str] = None,
    expected_domain_prefix: Optional[str] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and raw.get("kind") == "lm_core_v1":
        if raw.get("arm") != expected_arm:
            raise ValueError(f"Core bundle {path} arm={raw.get('arm')!r} != expected {expected_arm!r}")
        if expected_base_sha and raw.get("base_sha256") and raw.get("base_sha256") != expected_base_sha:
            raise ValueError(f"Core bundle {path} base_sha256 mismatch with base checkpoint!")
        got_dom = str(raw.get("domain", ""))
        if expected_domain is not None and got_dom != expected_domain:
            raise ValueError(f"Core bundle {path} domain={got_dom!r} != expected {expected_domain!r}")
        if expected_domain_prefix is not None and not got_dom.startswith(expected_domain_prefix):
            raise ValueError(f"Core bundle {path} domain={got_dom!r} does not start with {expected_domain_prefix!r}")
        return raw["core_state_dict"], raw
    if isinstance(raw, dict) and "model" in raw:
        if expected_domain is not None or expected_domain_prefix is not None:
            raise ValueError(f"Full checkpoint {path} cannot satisfy domain check ({expected_domain or expected_domain_prefix})!")
        if raw.get("arm") not in (None, expected_arm):
            raise ValueError(f"Checkpoint {path} arm={raw.get('arm')!r} != expected {expected_arm!r}")
        return extract_core_sd_from_full_model_sd(raw["model"]), raw
    raise ValueError(f"Unrecognized core checkpoint format in {path}")


def build_base_model(
    full_arm: str,
    device: str,
    seed: int = 4,
    run_or_ckpt: Optional[Path] = None,
    random_init: bool = False,
    cfg_override: Optional[Config] = None,
) -> Tuple[nn.Module, str, str]:
    """Instantiate `make_model(config_for(full_arm), full_arm)` and load `terminal.pt` (or deterministic random init)."""
    cfg = cfg_override if cfg_override is not None else config_for(full_arm)
    torch.manual_seed(1000 + int(seed))
    model = make_model(cfg, full_arm)
    if random_init:
        base_sha = f"random_init_s{seed}_d{cfg.d}_v{cfg.vocab}"
        base_src = "random_init"
    else:
        ckpt_p = resolve_terminal_ckpt_path(run_or_ckpt, full_arm, seed)
        state = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        if state.get("arm") != full_arm:
            raise ValueError(f"Checkpoint {ckpt_p} has arm={state.get('arm')!r}, expected {full_arm!r}")
        if state.get("seed") not in (None, int(seed)):
            raise ValueError(f"Checkpoint {ckpt_p} has seed={state.get('seed')!r}, expected {seed}")
        model.load_state_dict(state["model"], strict=True)
        base_sha = sha256_file(ckpt_p)
        base_src = str(ckpt_p)
        del state
    model = model.to(device)
    model.passes = SPECS[full_arm].get("passes", 3)
    return model, base_sha, base_src


def freeze_shell_open_only_cores(model: nn.Module, open_block_groups: Sequence[Sequence[nn.Module]]) -> List[nn.Parameter]:
    """Freeze 100% of `model` (`embed`, `prelude`, `coda`, `head_output_norm`, `translators`, `bo_alpha`, ...),
    then set `requires_grad = True` ONLY on the parameters inside `open_block_groups`."""
    for p in model.parameters():
        p.requires_grad_(False)

    trainable: List[nn.Parameter] = []
    seen_ids = set()
    for grp in open_block_groups:
        for blk in grp:
            for p in blk.parameters():
                p.requires_grad_(True)
                if id(p) not in seen_ids:
                    seen_ids.add(id(p))
                    trainable.append(p)

    # Strict safety assertions on frozen shell & boundary modules
    assert not model.embed.weight.requires_grad, "embed must stay frozen!"
    assert not any(p.requires_grad for p in model.blocks[0].parameters()), "prelude blocks[0] must stay frozen!"
    assert not any(p.requires_grad for p in model.blocks[3].parameters()), "coda blocks[3] must stay frozen!"
    assert not any(p.requires_grad for p in model.head_output_norm.parameters()), "head_output_norm must stay frozen!"
    assert not any(p.requires_grad for p in model.translators.parameters()), "translators must stay frozen!"
    if getattr(model, "bo_alpha", None) is not None:
        assert not model.bo_alpha.requires_grad, "bo_alpha must stay frozen!"
    return trainable


def attach_dual_core_stack(
    model: nn.Module,
    core1_sd: Dict[str, torch.Tensor],
    core2_sd: Dict[str, torch.Tensor],
    device: torch.device,
) -> Tuple[nn.ModuleList, nn.ModuleList]:
    """Attach two independent untied 6-block core sets `[Core_1 -> Core_2]` onto `DotPair` via its native
    `loop_layers = {'sets': 2, 'wrap': 'clamp'}` + `_layer_sets = ModuleList([core1, core2])` mechanism."""
    base_core = core_block_list(model)
    core1 = nn.ModuleList([copy.deepcopy(b) for b in base_core]).to(device)
    core2 = nn.ModuleList([copy.deepcopy(b) for b in base_core]).to(device)
    load_core_state_into_blocks(core1, core1_sd, device)
    load_core_state_into_blocks(core2, core2_sd, device)
    # Also sync `blocks[1], blocks[2], core_extra` to `core1` and clear any unused grad there
    load_core_state_into_blocks(base_core, core1_sd, device)
    model.loop_layers = {"sets": 2, "wrap": "clamp"}
    model._layer_sets = nn.ModuleList([core1, core2])
    return core1, core2


def detach_dual_core_stack(model: nn.Module) -> None:
    model.loop_layers = None
    if hasattr(model, "_layer_sets"):
        delattr(model, "_layer_sets")


# -----------------------------------------------------------------------------
# 2. R41 Disjoint Data Partitioning & `r37_eval.py`-Exact Masked Token CE
# -----------------------------------------------------------------------------

def resolve_data_root(data_arg: Optional[Path]) -> Path:
    if data_arg is not None:
        return Path(data_arg)
    env_p = os.environ.get("DOT_R41") or os.environ.get("DOT_R37_DATA")
    if env_p:
        return Path(env_p)
    raise ValueError("Pass --data PATH (or set DOT_R41 / DOT_R37_DATA environment variable)!")


def _domain_perm(n_total: int, seed: int, source: str) -> np.ndarray:
    """Master permutation per `(seed, source)` — independent of `--arm`, `--stack`, and `--lr`!"""
    tag = sum(ord(ch) for ch in source)
    return np.random.default_rng((41, int(seed), int(tag))).permutation(int(n_total))


class SingleDomainBatcher:
    """First `steps * batch_size` rows of `perm(41, seed, domain)` for `--finetune-core` (zero row repeats)."""

    def __init__(self, data_root: Path, domain: str, seed: int, steps: int, batch_size: int, seq_len: int = ROW):
        self.domain = domain
        self.pr = PackedRows(Path(data_root) / f"{domain}_train")
        self.need = int(steps) * int(batch_size)
        if len(self.pr) < self.need:
            raise ValueError(
                f"{domain}_train has {len(self.pr)} rows < {self.need} needed ({steps} x {batch_size}); "
                f"use R41 data (650k OPC / 470k FineMath) instead of R37!"
            )
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.indices = _domain_perm(len(self.pr), seed, domain)[: self.need]

    def batch(self, step: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        sl = self.indices[step * self.batch_size : (step + 1) * self.batch_size]
        x = np.array(self.pr.ids[sl, : self.seq_len], dtype=np.int64)
        s = np.array(self.pr.starts[sl, : self.seq_len], dtype=np.int64)
        return torch.as_tensor(x, device=device), torch.as_tensor(s, device=device)


def parse_heal_mix(mix_str: str) -> List[Tuple[str, int]]:
    parts: List[Tuple[str, int]] = []
    for item in mix_str.split(","):
        item = item.strip()
        if not item:
            continue
        name, cnt_s = item.split(":")
        parts.append((name.strip(), int(cnt_s)))
    if not parts:
        raise ValueError(f"Empty --heal-mix: {mix_str!r}")
    return parts


class DisjointHealMixBatcher:
    """Draws healing batches from the UNUSED tail of `perm(41, seed, source)` after skipping the `ft_reserve_rows`
    used by specialist fine-tuning (`default 8,192 * 32 = 262,144` for `opc` & `finemath`, `0` for `codeio`).
    Produces 100% identical batches step-by-step across all architectures, stacks, and LRs!"""

    def __init__(
        self,
        data_root: Path,
        mix: Sequence[Tuple[str, int]],
        seed: int,
        max_steps: int,
        ft_reserve_rows: int = 8192 * 32,
        seq_len: int = ROW,
    ):
        self.parts: List[Tuple[str, int, PackedRows, np.ndarray]] = []
        self.seq_len = int(seq_len)
        for src, n_per_step in mix:
            pr = PackedRows(Path(data_root) / f"{src}_train")
            offset = int(ft_reserve_rows) if src in ("opc", "finemath") else 0
            need = int(n_per_step) * int(max_steps)
            if len(pr) < offset + need:
                raise ValueError(
                    f"Healing requires offset({offset}) + need({need}) = {offset + need} rows in {src}_train, "
                    f"but only {len(pr)} exist (pass R41 data or lower --ft-reserve-rows for smoke tests)!"
                )
            perm = _domain_perm(len(pr), seed, src)
            sub_idx = perm[offset : offset + need]
            self.parts.append((src, int(n_per_step), pr, sub_idx))
        self.batch_size = sum(n for _, n, _, _ in self.parts)

    def batch(self, step: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ss = [], []
        for _, n, pr, sub_idx in self.parts:
            sl = sub_idx[step * n : (step + 1) * n]
            xs.append(np.array(pr.ids[sl, : self.seq_len], dtype=np.int64))
            ss.append(np.array(pr.starts[sl, : self.seq_len], dtype=np.int64))
        x_cat = np.concatenate(xs, axis=0)
        s_cat = np.concatenate(ss, axis=0)
        return torch.as_tensor(x_cat, device=device), torch.as_tensor(s_cat, device=device)


def masked_lm_loss(model: nn.Module, path: Tuple[int, ...], x: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
    """Exact `r37_eval.py`-aligned token cross-entropy over positions `t >= prefix` where `starts[:, t] == 0`
    (excludes document-start tokens `starts == 1` and CodeI/O EOS padding `starts == 2`), chunked to save VRAM."""
    pre = int(model.c.prefix)
    if x.shape[1] <= pre:
        raise ValueError(f"Sequence length {x.shape[1]} <= model prefix {pre}")
    h = model.readout_hidden(model.hidden(x, path))[:, pre - 1 : -1]  # predicts x[:, pre:]
    y = x[:, pre:]
    ok = starts[:, pre:] == 0
    h_sel = h[ok]
    y_sel = y[ok]
    if y_sel.numel() == 0:
        # Fallback if a synthetic tiny row marked everything non-zero: score suffix
        h_sel = h.reshape(-1, model.c.d)
        y_sel = y.reshape(-1)
    w_emb = model.embed.weight
    total_ce = torch.zeros((), dtype=torch.float32, device=x.device)
    n_tok = int(y_sel.numel())
    for st in range(0, n_tok, 2048):
        ed = min(n_tok, st + 2048)
        lg = F.linear(h_sel[st:ed], w_emb).float()
        total_ce = total_ce + F.cross_entropy(lg, y_sel[st:ed], reduction="sum")
    return total_ce / float(max(n_tok, 1))


@torch.no_grad()
def eval_split_nll(
    model: nn.Module,
    path: Tuple[int, ...],
    data_root: Path,
    split: str,
    sources: Sequence[str],
    depth_r: int,
    max_rows: int = 256,
    eval_batch_size: int = 16,
    seq_len: int = ROW,
    keep_row_nlls: bool = False,
) -> Dict:
    """Evaluate exact token-level NLL (as in `scripts/r37_eval.py`) at loop depth `depth_r` on `<src>_<split>`,
    plus per-row mean NLL vectors for paired bootstrap confidence intervals (`62_codex.md` item 4)."""
    was_training = model.training
    prev_eval_mode = dict(getattr(model, "eval_mode", {}))
    model.eval()
    model.eval_mode = {"steps": int(depth_r)}
    dev = next(model.parameters()).device
    pre = int(model.c.prefix)
    w_emb = model.embed.weight

    per_source: Dict[str, float] = {}
    n_rows_by_source: Dict[str, int] = {}
    row_ids_sha256: Dict[str, str] = {}
    row_nlls_out: Dict[str, List[float]] = {}
    row_ce_sums_out: Dict[str, List[float]] = {}
    row_tok_counts_out: Dict[str, List[int]] = {}

    try:
        with measurement_runtime(dev.type), anchor_runtime(dev.type):
            for src in sources:
                stem = Path(data_root) / f"{src}_{split}"
                bin_p = Path(str(stem) + ".bin")
                if not bin_p.exists() or bin_p.stat().st_size == 0:
                    if src in MACRO_DOMAINS:
                        raise FileNotFoundError(
                            f"Required MACRO_DOMAINS split missing or empty: {bin_p} (S6 safety check)"
                        )
                    continue
                pr = PackedRows(stem)
                n = min(int(max_rows), len(pr))
                if n == 0:
                    if src in MACRO_DOMAINS:
                        raise ValueError(f"Required MACRO_DOMAINS split has 0 rows: {stem}")
                    continue
                x_all = np.array(pr.ids[:n, :seq_len], dtype=np.int64)
                s_all = np.array(pr.starts[:n, :seq_len], dtype=np.int64)
                n_rows_by_source[src] = int(n)
                row_ids_sha256[src] = hashlib.sha256(x_all.tobytes() + s_all.tobytes()).hexdigest()[:16]

                tok_nll_sum = 0.0
                tok_cnt_sum = 0
                per_row_means: List[float] = []
                per_row_ce_sums: List[float] = []
                per_row_tok_cnts: List[int] = []

                for i in range(0, n, eval_batch_size):
                    xb = torch.as_tensor(x_all[i : i + eval_batch_size], device=dev)
                    sb = torch.as_tensor(s_all[i : i + eval_batch_size], device=dev)
                    hb = model.readout_hidden(model.hidden(xb, path))[:, pre - 1 : -1]
                    yb = xb[:, pre:]
                    okb = sb[:, pre:] == 0

                    # Vectorized 4-row subchunks keep peak fp32 logit memory < 400 MB while avoiding per-row kernel loops
                    for sub in range(0, xb.shape[0], 4):
                        h_sub = hb[sub : sub + 4]
                        y_sub = yb[sub : sub + 4]
                        m_sub = okb[sub : sub + 4]
                        b_sz, l_sz, d_sz = h_sub.shape
                        lg_sub = F.linear(h_sub.reshape(b_sz * l_sz, d_sz), w_emb).float()
                        ce_sub = F.cross_entropy(
                            lg_sub, y_sub.reshape(b_sz * l_sz), reduction="none"
                        ).reshape(b_sz, l_sz)
                        row_cnts = m_sub.sum(dim=1)
                        row_sums = (ce_sub * m_sub.to(ce_sub.dtype)).sum(dim=1)
                        for r_j in range(b_sz):
                            cnt_r = int(row_cnts[r_j].item())
                            if cnt_r == 0:
                                continue
                            ce_sum_r = float(row_sums[r_j].item())
                            tok_nll_sum += ce_sum_r
                            tok_cnt_sum += cnt_r
                            per_row_means.append(ce_sum_r / float(cnt_r))
                            per_row_ce_sums.append(ce_sum_r)
                            per_row_tok_cnts.append(cnt_r)

                if tok_cnt_sum == 0 and src in MACRO_DOMAINS:
                    raise ValueError(f"Required MACRO_DOMAINS split {stem} had 0 valid scored tokens!")
                if tok_cnt_sum > 0:
                    per_source[src] = round(tok_nll_sum / float(tok_cnt_sum), 6)
                    if keep_row_nlls:
                        row_nlls_out[src] = [round(v, 6) for v in per_row_means]
                        row_ce_sums_out[src] = [round(v, 6) for v in per_row_ce_sums]
                        row_tok_counts_out[src] = per_row_tok_cnts
    finally:
        model.eval_mode = prev_eval_mode
        if was_training:
            model.train()

    for req_dom in MACRO_DOMAINS:
        if req_dom in sources and req_dom not in per_source:
            raise ValueError(f"Missing MACRO_DOMAINS score for {req_dom!r} on split={split!r}")
    macro_vals = [per_source[s] for s in MACRO_DOMAINS if s in per_source]
    macro_3 = round(float(np.mean(macro_vals)), 6) if len(macro_vals) == len(MACRO_DOMAINS) else (
        round(float(np.mean(macro_vals)), 6) if macro_vals else None
    )
    res: Dict = {
        "depth_r": int(depth_r),
        "split": split,
        "max_rows": int(max_rows),
        "n_rows_by_source": n_rows_by_source,
        "row_ids_sha256": row_ids_sha256,
        "nll": per_source,
        "macro_3domain_nll": macro_3,
    }
    if keep_row_nlls:
        res["row_nlls"] = row_nlls_out
        res["row_ce_sums"] = row_ce_sums_out
        res["row_tok_counts"] = row_tok_counts_out
    return res


# -----------------------------------------------------------------------------
# 3. Schedules & Modes (`--finetune-core`, `--soup`, `--compose`, `--drop-core`, `--compare`)
# -----------------------------------------------------------------------------

def wsd_lr(step: int, total: int, peak: float, warmup: int = 256, decay_frac: float = 0.5) -> float:
    """Linear warm-up -> constant plateau -> linear decay over the final `decay_frac` of steps."""
    if step < warmup:
        return peak * float(step + 1) / float(max(1, warmup))
    decay_start = int(total * (1.0 - decay_frac))
    if step < decay_start:
        return peak
    return peak * float(total - step) / float(max(1, total - decay_start))


def heal_step_lr(step: int, peak: float, warmup: int = 20) -> float:
    """Short warm-up then constant LR so checkpoints `50, 100, 200, 500, 1000` along one trajectory have no horizon bias."""
    if step < warmup:
        return peak * float(step + 1) / float(max(1, warmup))
    return peak


def run_finetune_core(
    full_arm: str,
    domain: str,
    data_root: Path,
    out_dir: Path,
    seed: int = 4,
    run_or_ckpt: Optional[Path] = None,
    random_init: bool = False,
    steps: int = 8192,
    batch_size: int = 32,
    peak_lr: float = 4.2e-4,
    warmup: int = 256,
    eval_rows: int = 256,
    test_rows: Optional[int] = None,
    device_str: str = "cuda",
    cfg_override: Optional[Config] = None,
    seq_len: int = ROW,
) -> Dict:
    """Mode (1): Fine-tune ONLY the 6 core blocks on `opc` or `finemath` (`R ~ U{1, 2}` full backprop, fresh AdamW)."""
    if domain not in ("opc", "finemath"):
        raise ValueError(f"--finetune-core domain must be 'opc' or 'finemath', got {domain!r}")
    t_rows = int(eval_rows if test_rows is None else test_rows)
    dev = torch.device(device_str)
    model, base_sha, base_src = build_base_model(
        full_arm, device_str, seed=seed, run_or_ckpt=run_or_ckpt, random_init=random_init, cfg_override=cfg_override
    )
    path = native_path(full_arm)
    core_blocks = core_block_list(model)
    trainable = freeze_shell_open_only_cores(model, [core_blocks])
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())

    batcher = SingleDomainBatcher(data_root, domain, seed=seed, steps=steps, batch_size=batch_size, seq_len=seq_len)

    base_cal_r2 = eval_split_nll(model, path, data_root, "cal", EVAL_SOURCES_CAL, depth_r=2, max_rows=eval_rows, seq_len=seq_len)
    base_test_r2 = eval_split_nll(model, path, data_root, "test", EVAL_SOURCES_TEST, depth_r=2, max_rows=t_rows, seq_len=seq_len)

    opt = torch.optim.AdamW(trainable, lr=peak_lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    depth_rng = np.random.default_rng((62, int(seed), 0))  # identical R ~ U{1, 2} draw across all arms & domains!
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    fast_attn = bool(SPECS[full_arm].get("fast_attn"))

    log_every = max(1, min(256, steps // 4))
    train_log: List[Dict] = []
    t0 = time.time()

    try:
        with training_runtime(dev.type, fast_attention=fast_attn), anchor_runtime(dev.type):
            for step in range(steps):
                cur_lr = wsd_lr(step, steps, peak=peak_lr, warmup=min(warmup, max(1, steps // 4)), decay_frac=0.5)
                for g in opt.param_groups:
                    g["lr"] = cur_lr

                r_step = int(depth_rng.integers(1, 3))  # U{1, 2} 50/50
                model.train_steps = (0, r_step)         # 0 no-grad passes, r_step full-backprop passes
                model.train()

                xb, sb = batcher.batch(step, dev)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    loss = masked_lm_loss(model, path, xb, sb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()

                if (step + 1) % log_every == 0 or step == 0 or (step + 1) == steps:
                    train_log.append(
                        {
                            "step": step + 1,
                            "r": r_step,
                            "lr": round(cur_lr, 8),
                            "loss": round(float(loss.detach().item()), 5),
                            "elapsed_sec": round(time.time() - t0, 2),
                        }
                    )
    finally:
        model.train_steps = None

    train_sec = round(time.time() - t0, 2)
    spec_cal_r1 = eval_split_nll(model, path, data_root, "cal", EVAL_SOURCES_CAL, depth_r=1, max_rows=eval_rows, seq_len=seq_len)
    spec_cal_r2 = eval_split_nll(model, path, data_root, "cal", EVAL_SOURCES_CAL, depth_r=2, max_rows=eval_rows, seq_len=seq_len)
    spec_test_r2 = eval_split_nll(
        model, path, data_root, "test", EVAL_SOURCES_TEST, depth_r=2, max_rows=t_rows, seq_len=seq_len, keep_row_nlls=True
    )

    own_cal_gain = None
    if domain in base_cal_r2["nll"] and domain in spec_cal_r2["nll"]:
        own_cal_gain = round(float(base_cal_r2["nll"][domain] - spec_cal_r2["nll"][domain]), 6)

    ft_cfg = {
        "steps": int(steps),
        "batch_size": int(batch_size),
        "peak_lr": float(peak_lr),
        "warmup": int(warmup),
        "seq_len": int(seq_len),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    core_ckpt_path = out_dir / f"core_{domain}.pt"
    torch.save(
        {
            "kind": "lm_core_v1",
            "arm": full_arm,
            "short_arm": short_arm_tag(full_arm),
            "domain": domain,
            "seed": int(seed),
            "base_source": base_src,
            "base_sha256": base_sha,
            "steps": int(steps),
            "batch_size": int(batch_size),
            "peak_lr": float(peak_lr),
            "warmup": int(warmup),
            "ft_config": ft_cfg,
            "core_state_dict": extract_core_state_dict(core_blocks),
        },
        core_ckpt_path,
    )

    rep = {
        "mode": "finetune_core",
        "arm": full_arm,
        "short_arm": short_arm_tag(full_arm),
        "domain": domain,
        "seed": int(seed),
        "data_root": str(Path(data_root).resolve()),
        "eval_rows": int(eval_rows),
        "test_rows": int(t_rows),
        "ft_config": ft_cfg,
        "base_source": base_src,
        "base_sha256": base_sha,
        "n_total_params": n_total,
        "n_trainable_core_params": n_trainable,
        "steps": int(steps),
        "batch_size": int(batch_size),
        "rows_consumed": int(steps * batch_size),
        "peak_lr": float(peak_lr),
        "train_seconds": train_sec,
        "saved_core_ckpt": str(core_ckpt_path),
        "base_cal_r2": base_cal_r2,
        "base_test_r2": base_test_r2,
        "specialist_cal_r1": spec_cal_r1,
        "specialist_cal_r2": spec_cal_r2,
        "specialist_test_r2": spec_test_r2,
        "own_domain_cal_nll_gain_over_base": own_cal_gain,
        "passes_0p15_own_domain_gain": bool(own_cal_gain is not None and own_cal_gain >= 0.15),
        "train_log": train_log,
    }
    (out_dir / f"finetune_{domain}.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def interpolate_core_sds(
    core_c_sd: Dict[str, torch.Tensor],
    core_m_sd: Dict[str, torch.Tensor],
    lam: float,
) -> Dict[str, torch.Tensor]:
    """`Core_soup(lam) = (1 - lam) * Core_C + lam * Core_M`."""
    w_c = 1.0 - float(lam)
    w_m = float(lam)
    return {
        k: (w_c * core_c_sd[k].float() + w_m * core_m_sd[k].float()).to(core_c_sd[k].dtype)
        for k in core_c_sd
    }


def run_soup_sweep(
    full_arm: str,
    core_c_path: Path,
    core_m_path: Path,
    data_root: Path,
    out_dir: Path,
    seed: int = 4,
    run_or_ckpt: Optional[Path] = None,
    random_init: bool = False,
    lambdas: Sequence[float] = DEFAULT_SOUP_LAMBDAS,
    eval_rows: int = 256,
    test_rows: Optional[int] = None,
    device_str: str = "cuda",
    cfg_override: Optional[Config] = None,
    seq_len: int = ROW,
) -> Dict:
    """Mode (3): Verify specialist differentiation on `cal`, sweep 0-step `Core_soup(lam)` at `R = 2` on `cal`,
    select `lam*`, evaluate `base / Core_C / Core_M / Core_soup(lam*)` on `test`, and save `core_soup_star.pt`."""
    t_rows = int(eval_rows if test_rows is None else test_rows)
    dev = torch.device(device_str)
    model, base_sha, base_src = build_base_model(
        full_arm, device_str, seed=seed, run_or_ckpt=run_or_ckpt, random_init=random_init, cfg_override=cfg_override
    )
    path = native_path(full_arm)
    core_blocks = core_block_list(model)
    base_core_sd = extract_core_state_dict(core_blocks)
    exp_sha = None if random_init else base_sha
    core_c_sd, c_meta = read_core_bundle(core_c_path, full_arm, exp_sha, expected_domain="opc")
    core_m_sd, m_meta = read_core_bundle(core_m_path, full_arm, exp_sha, expected_domain="finemath")

    # Evaluate Base, Core_C, and Core_M at R=2 on cal and test (`t_rows = 1024` by default per S3)
    base_cal = eval_split_nll(model, path, data_root, "cal", EVAL_SOURCES_CAL, depth_r=2, max_rows=eval_rows, seq_len=seq_len)
    base_test = eval_split_nll(
        model, path, data_root, "test", EVAL_SOURCES_TEST, depth_r=2, max_rows=t_rows, seq_len=seq_len, keep_row_nlls=True
    )

    load_core_state_into_blocks(core_blocks, core_c_sd, dev)
    c_cal = eval_split_nll(model, path, data_root, "cal", EVAL_SOURCES_CAL, depth_r=2, max_rows=eval_rows, seq_len=seq_len)
    c_test = eval_split_nll(
        model, path, data_root, "test", EVAL_SOURCES_TEST, depth_r=2, max_rows=t_rows, seq_len=seq_len, keep_row_nlls=True
    )

    load_core_state_into_blocks(core_blocks, core_m_sd, dev)
    m_cal = eval_split_nll(model, path, data_root, "cal", EVAL_SOURCES_CAL, depth_r=2, max_rows=eval_rows, seq_len=seq_len)
    m_test = eval_split_nll(
        model, path, data_root, "test", EVAL_SOURCES_TEST, depth_r=2, max_rows=t_rows, seq_len=seq_len, keep_row_nlls=True
    )

    # Pre-composition specialist differentiation check (`62_gemini.md` §3.1 + `62_codex.md` §1 + `64` M11)
    c_gain_opc = float(base_cal["nll"]["opc"] - c_cal["nll"]["opc"]) if "opc" in c_cal["nll"] else 0.0
    m_gain_fm = float(base_cal["nll"]["finemath"] - m_cal["nll"]["finemath"]) if "finemath" in m_cal["nll"] else 0.0
    c_beats_m_on_opc = bool(c_cal["nll"].get("opc", 1e9) < m_cal["nll"].get("opc", -1e9))
    m_beats_c_on_fm = bool(m_cal["nll"].get("finemath", 1e9) < c_cal["nll"].get("finemath", -1e9))
    specs_diff = bool(c_beats_m_on_opc and m_beats_c_on_fm and c_gain_opc > 0.0 and m_gain_fm > 0.0)
    spec_check = {
        "c_opc_cal_gain_over_base": round(c_gain_opc, 6),
        "m_finemath_cal_gain_over_base": round(m_gain_fm, 6),
        "c_beats_m_on_opc_cal": c_beats_m_on_opc,
        "m_beats_c_on_finemath_cal": m_beats_c_on_fm,
        "each_wins_own_domain_on_cal": specs_diff,
        "both_gain_ge_0p15_on_cal": bool(c_gain_opc >= 0.15 and m_gain_fm >= 0.15 and c_beats_m_on_opc and m_beats_c_on_fm),
    }

    sweep_cal: List[Dict] = []
    best_lam = float(lambdas[0])
    best_macro = 1e18
    for lam in lambdas:
        soup_sd = interpolate_core_sds(core_c_sd, core_m_sd, lam)
        load_core_state_into_blocks(core_blocks, soup_sd, dev)
        ev_c = eval_split_nll(model, path, data_root, "cal", EVAL_SOURCES_CAL, depth_r=2, max_rows=eval_rows, seq_len=seq_len)
        sweep_cal.append({"lambda": float(lam), **ev_c})
        if ev_c["macro_3domain_nll"] is not None and float(ev_c["macro_3domain_nll"]) < best_macro:
            best_macro = float(ev_c["macro_3domain_nll"])
            best_lam = float(lam)

    best_soup_sd = interpolate_core_sds(core_c_sd, core_m_sd, best_lam)
    load_core_state_into_blocks(core_blocks, best_soup_sd, dev)
    soup_star_cal = eval_split_nll(model, path, data_root, "cal", EVAL_SOURCES_CAL, depth_r=2, max_rows=eval_rows, seq_len=seq_len)
    soup_star_test = eval_split_nll(
        model, path, data_root, "test", EVAL_SOURCES_TEST, depth_r=2, max_rows=t_rows, seq_len=seq_len, keep_row_nlls=True
    )
    load_core_state_into_blocks(core_blocks, base_core_sd, dev)

    out_dir.mkdir(parents=True, exist_ok=True)
    soup_ckpt_path = out_dir / "core_soup_star.pt"
    torch.save(
        {
            "kind": "lm_core_v1",
            "arm": full_arm,
            "short_arm": short_arm_tag(full_arm),
            "domain": f"soup_lam{best_lam:.2f}",
            "lambda_star": best_lam,
            "seed": int(seed),
            "base_source": base_src,
            "base_sha256": base_sha,
            "core_state_dict": best_soup_sd,
        },
        soup_ckpt_path,
    )

    rep = {
        "mode": "soup",
        "arm": full_arm,
        "short_arm": short_arm_tag(full_arm),
        "seed": int(seed),
        "data_root": str(Path(data_root).resolve()),
        "eval_rows": int(eval_rows),
        "test_rows": int(t_rows),
        "ft_config_opc": c_meta.get("ft_config"),
        "ft_config_finemath": m_meta.get("ft_config"),
        "base_sha256": base_sha,
        "specialists_differentiated": specs_diff,
        "specialist_differentiation_check": spec_check,
        "lambda_grid": [float(x) for x in lambdas],
        "best_lambda_cal": best_lam,
        "saved_soup_star_ckpt": str(soup_ckpt_path),
        "base_r2": {"cal": base_cal, "test": base_test},
        "core_c_r2": {"cal": c_cal, "test": c_test},
        "core_m_r2": {"cal": m_cal, "test": m_test},
        "soup_sweep_cal_r2": sweep_cal,
        "soup_star_0step_r2": {"lambda": best_lam, "cal": soup_star_cal, "test": soup_star_test},
    }
    (out_dir / "soup.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


@torch.no_grad()
def evaluate_drop_and_replace_probes(
    model: nn.Module,
    path: Tuple[int, ...],
    base_core_sd: Dict[str, torch.Tensor],
    core1_healed_sd: Dict[str, torch.Tensor],
    core2_healed_sd: Dict[str, torch.Tensor],
    data_root: Path,
    split: str,
    sources: Sequence[str],
    eval_rows: int = 256,
    seq_len: int = ROW,
) -> Dict:
    """Mode (5) (`62_gemini.md` §3.4 + `62_codex.md` §3):
    Evaluate on identical sentences of `split`:
      - `healed_1_to_2_r2`        : `[Core_1_healed -> Core_2_healed]` at `R = 2`
      - `repeat_core1_r2`         : `[Core_1_healed -> Core_1_healed]` at `R = 2` (C->C on healed weights)
      - `repeat_core2_r2`         : `[Core_2_healed -> Core_2_healed]` at `R = 2` (M->M on healed weights)
      - `replace_loop1_with_pre_r2`: `[Core_pre -> Core_2_healed]` at `R = 2` (Codex direct loop-1 test keeping `e` & `Core_2`!)
      - `replace_loop2_with_pre_r2`: `[Core_1_healed -> Core_pre]` at `R = 2` (symmetric direct loop-2 test!)
      - `drop_core2_only_core1_r1`: `[Core_1_healed]` at `R = 1` (skip loop 2)
      - `drop_core1_only_core2_r1`: `[Core_2_healed]` at `R = 1` (skip loop 1)"""
    dev = next(model.parameters()).device
    configs = [
        ("healed_1_to_2_r2", core1_healed_sd, core2_healed_sd, 2),
        ("repeat_core1_r2", core1_healed_sd, core1_healed_sd, 2),
        ("repeat_core2_r2", core2_healed_sd, core2_healed_sd, 2),
        ("replace_loop1_with_pre_r2", base_core_sd, core2_healed_sd, 2),
        ("replace_loop2_with_pre_r2", core1_healed_sd, base_core_sd, 2),
        ("drop_core2_only_core1_r1", core1_healed_sd, core1_healed_sd, 1),
        ("drop_core1_only_core2_r1", core2_healed_sd, core2_healed_sd, 1),
    ]
    evals: Dict[str, Dict] = {}
    try:
        for name, sd1, sd2, r_depth in configs:
            attach_dual_core_stack(model, sd1, sd2, dev)
            evals[name] = eval_split_nll(model, path, data_root, split, sources, depth_r=r_depth, max_rows=eval_rows, seq_len=seq_len)
    finally:
        detach_dual_core_stack(model)
        load_core_state_into_blocks(core_block_list(model), base_core_sd, dev)

    ref_nll = evals["healed_1_to_2_r2"]["nll"]
    ref_macro = evals["healed_1_to_2_r2"]["macro_3domain_nll"]
    deltas: Dict[str, Dict] = {}
    for name, ev in evals.items():
        if name == "healed_1_to_2_r2":
            continue
        d_dom = {
            dom: round(float(ev["nll"][dom] - ref_nll[dom]), 6)
            for dom in ev["nll"]
            if dom in ref_nll
        }
        d_mac = (
            round(float(ev["macro_3domain_nll"] - ref_macro), 6)
            if (ev["macro_3domain_nll"] is not None and ref_macro is not None)
            else None
        )
        deltas[name] = {"delta_nll_vs_healed_1_to_2_r2": d_dom, "delta_macro_3domain_nll": d_mac}

    return {"split": split, "probes": evals, "degradation_when_ablated": deltas}


def run_compose_healing(
    full_arm: str,
    stack_kind: str,
    data_root: Path,
    out_dir: Path,
    core_c_path: Optional[Path] = None,
    core_m_path: Optional[Path] = None,
    soup_path: Optional[Path] = None,
    soup_lambda: Optional[float] = None,
    seed: int = 4,
    run_or_ckpt: Optional[Path] = None,
    random_init: bool = False,
    lrs: Sequence[float] = DEFAULT_HEAL_LRS,
    checkpoints: Sequence[int] = DEFAULT_HEAL_CHECKPOINTS,
    heal_mix_str: str = "opc:12,finemath:12,codeio:8",
    ft_reserve_rows: int = 8192 * 32,
    eval_rows: int = 256,
    test_rows: Optional[int] = None,
    device_str: str = "cuda",
    cfg_override: Optional[Config] = None,
    seq_len: int = ROW,
) -> Dict:
    """Mode (2) & (4) + Codex §2 Decisive Control:
    Heal a 2-core untied stack (`c_to_m`, `m_to_c`, `soup_to_soup`, or `pre_to_pre`) at `R = 2` full backprop
    across `lrs`, recording `cal` & `test` curves at `checkpoints`, locking `(t*, lr*)` on `cal`, saving the
    winning healed 2-core bundles (`healed_{stack}_t{t}.pt` in bf16 + `healed_{stack}_best.pt`), and running
    `--drop-core` + `replace_loop1_with_pre` probes."""
    if stack_kind not in ALL_STACK_KINDS:
        raise ValueError(f"Unknown --stack {stack_kind!r}; choose from {ALL_STACK_KINDS}")
    t_rows = int(eval_rows if test_rows is None else test_rows)
    dev = torch.device(device_str)
    model, base_sha, base_src = build_base_model(
        full_arm, device_str, seed=seed, run_or_ckpt=run_or_ckpt, random_init=random_init, cfg_override=cfg_override
    )
    path = native_path(full_arm)
    base_core_sd = extract_core_state_dict(core_block_list(model))
    exp_sha = None if random_init else base_sha

    if stack_kind in ("c_to_m", "m_to_c"):
        if core_c_path is None or core_m_path is None:
            raise ValueError(f"--stack {stack_kind} requires both --core-c and --core-m!")
        c_sd, c_meta = read_core_bundle(core_c_path, full_arm, exp_sha, expected_domain="opc")
        m_sd, m_meta = read_core_bundle(core_m_path, full_arm, exp_sha, expected_domain="finemath")
        for meta_obj, d_tag in ((c_meta, "opc"), (m_meta, "finemath")):
            used_ft = int(meta_obj.get("steps", 0)) * int(meta_obj.get("batch_size", 0))
            if used_ft > int(ft_reserve_rows):
                raise ValueError(
                    f"Disjointness violation on {d_tag}: specialist used {used_ft} rows > --ft-reserve-rows={ft_reserve_rows}!"
                )
        init_sd1, init_sd2 = (c_sd, m_sd) if stack_kind == "c_to_m" else (m_sd, c_sd)
    elif stack_kind == "soup_to_soup":
        if soup_path is not None and Path(soup_path).exists():
            s_sd, s_meta = read_core_bundle(soup_path, full_arm, exp_sha, expected_domain_prefix="soup_")
            soup_lambda = float(s_meta["lambda_star"]) if "lambda_star" in s_meta else soup_lambda
            if soup_lambda is None:
                raise ValueError(f"Soup bundle {soup_path} missing lambda_star!")
        elif soup_lambda is not None:
            if core_c_path is None or core_m_path is None:
                raise ValueError("--stack soup_to_soup with --soup-lambda requires both --core-c and --core-m!")
            c_sd, _ = read_core_bundle(core_c_path, full_arm, exp_sha, expected_domain="opc")
            m_sd, _ = read_core_bundle(core_m_path, full_arm, exp_sha, expected_domain="finemath")
            lam_use = float(soup_lambda)
            s_sd = interpolate_core_sds(c_sd, m_sd, lam_use)
            soup_lambda = lam_use
        else:
            raise FileNotFoundError(
                f"Missing core_soup_star.pt ({soup_path}) for soup_to_soup! Run --soup first or pass explicit --soup-lambda (S5)."
            )
        init_sd1, init_sd2 = copy.deepcopy(s_sd), copy.deepcopy(s_sd)
    else:  # pre_to_pre
        init_sd1, init_sd2 = copy.deepcopy(base_core_sd), copy.deepcopy(base_core_sd)

    cps = sorted(set(int(x) for x in checkpoints))
    max_step = max(cps)
    mix = parse_heal_mix(heal_mix_str)
    batcher = DisjointHealMixBatcher(
        data_root, mix=mix, seed=seed, max_steps=max(max_step, 1), ft_reserve_rows=ft_reserve_rows, seq_len=seq_len
    )

    # Step 0 evaluation is independent of LR -> evaluate once!
    core1, core2 = attach_dual_core_stack(model, init_sd1, init_sd2, dev)
    trainable_tmp = freeze_shell_open_only_cores(model, [core1, core2])
    n_trainable_2core = sum(p.numel() for p in trainable_tmp)
    zero_cal = eval_split_nll(model, path, data_root, "cal", EVAL_SOURCES_CAL, depth_r=2, max_rows=eval_rows, seq_len=seq_len)
    zero_test = eval_split_nll(
        model, path, data_root, "test", EVAL_SOURCES_TEST, depth_r=2, max_rows=t_rows, seq_len=seq_len, keep_row_nlls=True
    )

    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    fast_attn = bool(SPECS[full_arm].get("fast_attn"))
    lr_curves: Dict[str, Dict] = {}
    best_cal_macro = 1e18
    best_cal_lr = float(lrs[0])
    best_cal_step = 0
    best_pair_sd: Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]] = (
        copy.deepcopy(init_sd1),
        copy.deepcopy(init_sd2),
    )

    milestone_set = {t for t in cps if t in CANDIDATE_MILESTONES} or {t for t in cps if t > 0} or {0}
    per_milestone_best_cal: Dict[int, Tuple[float, float, Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]]] = {}

    for lr_val in lrs:
        lr_key = f"{float(lr_val):.6g}"
        core1, core2 = attach_dual_core_stack(model, init_sd1, init_sd2, dev)
        trainable = freeze_shell_open_only_cores(model, [core1, core2])
        opt = torch.optim.AdamW(trainable, lr=float(lr_val), betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)

        step_records: Dict[str, Dict] = {}
        if 0 in cps:
            step_records["0"] = {"step": 0, "cal": zero_cal, "test": zero_test}
            if 0 in milestone_set and zero_cal["macro_3domain_nll"] is not None:
                m0 = float(zero_cal["macro_3domain_nll"])
                if m0 < best_cal_macro:
                    best_cal_macro = m0
                    best_cal_lr = float(lr_val)
                    best_cal_step = 0
                if 0 not in per_milestone_best_cal or m0 < per_milestone_best_cal[0][0]:
                    per_milestone_best_cal[0] = (m0, float(lr_val), (copy.deepcopy(init_sd1), copy.deepcopy(init_sd2)))

        t_lr0 = time.time()
        try:
            with training_runtime(dev.type, fast_attention=fast_attn), anchor_runtime(dev.type):
                for step in range(1, max_step + 1):
                    cur_lr = heal_step_lr(step - 1, peak=float(lr_val), warmup=min(20, max(1, max_step // 5)))
                    for g in opt.param_groups:
                        g["lr"] = cur_lr

                    model.train_steps = (0, 2)  # R = 2 full backprop through Core_1 and Core_2
                    model.train()
                    xb, sb = batcher.batch(step - 1, dev)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                        loss = masked_lm_loss(model, path, xb, sb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()

                    if step in cps:
                        model.train_steps = None
                        ev_cal = eval_split_nll(
                            model, path, data_root, "cal", EVAL_SOURCES_CAL, depth_r=2, max_rows=eval_rows, seq_len=seq_len
                        )
                        cur_test_rows = t_rows if step in milestone_set else eval_rows
                        ev_test = eval_split_nll(
                            model,
                            path,
                            data_root,
                            "test",
                            EVAL_SOURCES_TEST,
                            depth_r=2,
                            max_rows=cur_test_rows,
                            seq_len=seq_len,
                            keep_row_nlls=True,
                        )
                        step_records[str(step)] = {
                            "step": int(step),
                            "train_loss": round(float(loss.detach().item()), 5),
                            "cal": ev_cal,
                            "test": ev_test,
                        }
                        if step in milestone_set and ev_cal["macro_3domain_nll"] is not None:
                            mc_val = float(ev_cal["macro_3domain_nll"])
                            snap_pair = None
                            if mc_val < best_cal_macro:
                                best_cal_macro = mc_val
                                best_cal_lr = float(lr_val)
                                best_cal_step = int(step)
                                snap_pair = (extract_core_state_dict(core1), extract_core_state_dict(core2))
                                best_pair_sd = snap_pair
                            if step not in per_milestone_best_cal or mc_val < per_milestone_best_cal[step][0]:
                                if snap_pair is None:
                                    snap_pair = (extract_core_state_dict(core1), extract_core_state_dict(core2))
                                per_milestone_best_cal[step] = (mc_val, float(lr_val), snap_pair)
        finally:
            model.train_steps = None

        lr_curves[lr_key] = {
            "lr": float(lr_val),
            "heal_seconds": round(time.time() - t_lr0, 2),
            "checkpoints": step_records,
        }

    detach_dual_core_stack(model)
    load_core_state_into_blocks(core_block_list(model), base_core_sd, dev)

    # Save cal-best healed 2-core bundle + per-milestone bf16 bundles (S4) and run drop/replace probes (S3)
    out_dir.mkdir(parents=True, exist_ok=True)
    healed_ckpt_path = out_dir / f"healed_{stack_kind}_best.pt"
    torch.save(
        {
            "kind": "lm_dual_core_v1",
            "arm": full_arm,
            "short_arm": short_arm_tag(full_arm),
            "stack_kind": stack_kind,
            "seed": int(seed),
            "base_source": base_src,
            "base_sha256": base_sha,
            "soup_lambda": soup_lambda,
            "best_cal_lr": best_cal_lr,
            "best_cal_step": best_cal_step,
            "best_cal_macro_nll": round(best_cal_macro, 6),
            "core1_state_dict": {k: v.to(torch.bfloat16) for k, v in best_pair_sd[0].items()},
            "core2_state_dict": {k: v.to(torch.bfloat16) for k, v in best_pair_sd[1].items()},
        },
        healed_ckpt_path,
    )

    saved_milestone_ckpts: Dict[str, str] = {}
    probes_by_milestone: Dict[str, Dict] = {}
    for m_step, (m_cal_val, m_lr_val, m_pair) in sorted(per_milestone_best_cal.items()):
        m_ckpt_p = out_dir / f"healed_{stack_kind}_t{m_step}.pt"
        torch.save(
            {
                "kind": "lm_dual_core_v1",
                "arm": full_arm,
                "short_arm": short_arm_tag(full_arm),
                "stack_kind": stack_kind,
                "seed": int(seed),
                "base_source": base_src,
                "base_sha256": base_sha,
                "soup_lambda": soup_lambda,
                "milestone_step": int(m_step),
                "best_cal_lr": m_lr_val,
                "best_cal_step": int(m_step),
                "best_cal_macro_nll": round(m_cal_val, 6),
                "core1_state_dict": {k: v.to(torch.bfloat16) for k, v in m_pair[0].items()},
                "core2_state_dict": {k: v.to(torch.bfloat16) for k, v in m_pair[1].items()},
            },
            m_ckpt_p,
        )
        saved_milestone_ckpts[str(m_step)] = str(m_ckpt_p)

        p_cal = evaluate_drop_and_replace_probes(
            model, path, base_core_sd, m_pair[0], m_pair[1], data_root, "cal", EVAL_SOURCES_CAL, eval_rows, seq_len
        )
        p_test = evaluate_drop_and_replace_probes(
            model, path, base_core_sd, m_pair[0], m_pair[1], data_root, "test", EVAL_SOURCES_TEST, t_rows, seq_len
        )
        probes_by_milestone[str(m_step)] = {
            "step": int(m_step),
            "cal_selected_lr": m_lr_val,
            "cal_macro_nll": round(m_cal_val, 6),
            "saved_ckpt": str(m_ckpt_p),
            "cal": p_cal,
            "test": p_test,
        }

    drop_best = probes_by_milestone.get(str(best_cal_step))
    if drop_best is None:
        drop_cal = evaluate_drop_and_replace_probes(
            model, path, base_core_sd, best_pair_sd[0], best_pair_sd[1], data_root, "cal", EVAL_SOURCES_CAL, eval_rows, seq_len
        )
        drop_test = evaluate_drop_and_replace_probes(
            model, path, base_core_sd, best_pair_sd[0], best_pair_sd[1], data_root, "test", EVAL_SOURCES_TEST, t_rows, seq_len
        )
    else:
        drop_cal, drop_test = drop_best["cal"], drop_best["test"]

    rep = {
        "mode": "compose",
        "arm": full_arm,
        "short_arm": short_arm_tag(full_arm),
        "stack_kind": stack_kind,
        "seed": int(seed),
        "data_root": str(Path(data_root).resolve()),
        "eval_rows": int(eval_rows),
        "test_rows": int(t_rows),
        "base_sha256": base_sha,
        "soup_lambda": soup_lambda,
        "n_trainable_2core_params": n_trainable_2core,
        "heal_mix": mix,
        "ft_reserve_rows": int(ft_reserve_rows),
        "lr_grid": [float(x) for x in lrs],
        "checkpoints": cps,
        "best_on_cal": {
            "lr": best_cal_lr,
            "step": best_cal_step,
            "macro_cal_nll": round(best_cal_macro, 6),
        },
        "saved_healed_ckpt": str(healed_ckpt_path),
        "saved_milestone_ckpts": saved_milestone_ckpts,
        "lr_curves": lr_curves,
        "drop_and_replace_probes_by_milestone": probes_by_milestone,
        "drop_and_replace_probes_at_cal_best": {
            "cal": drop_cal,
            "test": drop_test,
        },
    }
    (out_dir / f"compose_{stack_kind}.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def run_drop_core_standalone(
    full_arm: str,
    healed_ckpt_path: Path,
    data_root: Path,
    out_path: Path,
    seed: int = 4,
    run_or_ckpt: Optional[Path] = None,
    random_init: bool = False,
    eval_rows: int = 256,
    test_rows: Optional[int] = None,
    device_str: str = "cuda",
    cfg_override: Optional[Config] = None,
    seq_len: int = ROW,
) -> Dict:
    """Mode (5): Standalone `--drop-core` evaluation on a saved `lm_dual_core_v1` bundle."""
    t_rows = int(eval_rows if test_rows is None else test_rows)
    model, base_sha, _ = build_base_model(
        full_arm, device_str, seed=seed, run_or_ckpt=run_or_ckpt, random_init=random_init, cfg_override=cfg_override
    )
    path = native_path(full_arm)
    base_core_sd = extract_core_state_dict(core_block_list(model))
    bundle = torch.load(healed_ckpt_path, map_location="cpu", weights_only=False)
    if bundle.get("kind") != "lm_dual_core_v1" or bundle.get("arm") != full_arm:
        raise ValueError(f"Invalid dual-core bundle {healed_ckpt_path} for arm {full_arm}")
    if not random_init and bundle.get("base_sha256") != base_sha:
        raise ValueError("Base checkpoint SHA-256 mismatch in --drop-core!")

    cal_res = evaluate_drop_and_replace_probes(
        model, path, base_core_sd, bundle["core1_state_dict"], bundle["core2_state_dict"],
        data_root, "cal", EVAL_SOURCES_CAL, eval_rows, seq_len,
    )
    test_res = evaluate_drop_and_replace_probes(
        model, path, base_core_sd, bundle["core1_state_dict"], bundle["core2_state_dict"],
        data_root, "test", EVAL_SOURCES_TEST, t_rows, seq_len,
    )
    rep = {
        "mode": "drop_core",
        "arm": full_arm,
        "short_arm": short_arm_tag(full_arm),
        "seed": int(seed),
        "healed_ckpt": str(healed_ckpt_path),
        "stack_kind": bundle.get("stack_kind"),
        "best_cal_lr": bundle.get("best_cal_lr"),
        "best_cal_step": bundle.get("best_cal_step"),
        "cal": cal_res,
        "test": test_res,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


# -----------------------------------------------------------------------------
# 4. Token-Weighted Ratio Bootstrap CI (M1) & Graded / Legacy Evaluators (`--compare`)
# -----------------------------------------------------------------------------

def _extract_row_ce_and_tok_counts(test_ev: Dict, dom: str) -> Tuple[np.ndarray, np.ndarray]:
    rn = np.asarray(test_ev["row_nlls"][dom], dtype=np.float64)
    if "row_ce_sums" in test_ev and "row_tok_counts" in test_ev:
        ce = np.asarray(test_ev["row_ce_sums"][dom], dtype=np.float64)
        cnt = np.asarray(test_ev["row_tok_counts"][dom], dtype=np.float64)
        if ce.shape != rn.shape or cnt.shape != rn.shape:
            raise ValueError(f"Mismatched row_ce_sums/row_tok_counts length on {dom}: {ce.shape}, {cnt.shape}, {rn.shape}")
        return ce, cnt
    return rn, np.ones_like(rn)


def _assert_same_test_rows(ev_a: Dict, ev_b: Dict, dom: str) -> None:
    sha_a = ev_a.get("row_ids_sha256", {}).get(dom)
    sha_b = ev_b.get("row_ids_sha256", {}).get(dom)
    if sha_a is not None and sha_b is not None and sha_a != sha_b:
        raise ValueError(f"Evaluated test row SHA-256 mismatch on {dom}: {sha_a} != {sha_b} (M2)")


def paired_macro_row_bootstrap_ci(
    test_a: Dict,
    test_b: Dict,
    domains: Sequence[str] = MACRO_DOMAINS,
    n_boot: int = 4000,
    seed: int = 2027,
    note: Optional[str] = None,
) -> Dict:
    """Token-weighted ratio bootstrap 95% CI (`sum(CE_A - CE_B) / sum(tokens)`, `64_review` M1) with shared
    per-domain resample indices across all arms and milestones (`68_codex.md`)."""
    macro_boots = np.zeros(n_boot, dtype=np.float64)
    per_dom_row_means: List[float] = []
    dom_out: Dict[str, Dict] = {}

    for dom_idx, dom in enumerate(domains):
        _assert_same_test_rows(test_a, test_b, dom)
        ce_a, cnt_a = _extract_row_ce_and_tok_counts(test_a, dom)
        ce_b, cnt_b = _extract_row_ce_and_tok_counts(test_b, dom)
        if ce_a.shape != ce_b.shape or not np.array_equal(cnt_a, cnt_b):
            raise ValueError(f"Row count / token-mask mismatch on {dom}: {ce_a.shape} vs {ce_b.shape} (M2)")
        ra = np.asarray(test_a["row_nlls"][dom], dtype=np.float64)
        rb = np.asarray(test_b["row_nlls"][dom], dtype=np.float64)
        d_row = ra - rb
        per_dom_row_means.append(float(d_row.mean()))

        d_ce = ce_a - ce_b
        n = len(d_ce)
        rng_dom = np.random.default_rng((int(seed), int(dom_idx)))
        idx_mat = rng_dom.integers(0, n, size=(n_boot, n))
        boots = d_ce[idx_mat].sum(axis=1) / np.maximum(cnt_a[idx_mat].sum(axis=1), 1.0)
        macro_boots += boots / float(len(domains))

        dom_out[dom] = {
            "token_weighted_diff_nll": round(float(test_a["nll"][dom] - test_b["nll"][dom]), 6),
            "row_mean_diff_nll": round(float(d_row.mean()), 6),
            "ci95_ratio_bootstrap": [
                round(float(np.percentile(boots, 2.5)), 6),
                round(float(np.percentile(boots, 97.5)), 6),
            ],
            "n_rows": int(n),
            "n_scored_tokens": int(cnt_a.sum()),
        }

    tok_macro_diff = float(test_a["macro_3domain_nll"] - test_b["macro_3domain_nll"])
    out: Dict = {
        "macro_3domain_diff_nll": round(tok_macro_diff, 6),
        "macro_3domain_row_mean_diff_nll": round(float(np.mean(per_dom_row_means)), 6),
        "macro_3domain_ci95": [
            round(float(np.percentile(macro_boots, 2.5)), 6),
            round(float(np.percentile(macro_boots, 97.5)), 6),
        ],
        "per_domain": dom_out,
    }
    if "edu" in test_a.get("nll", {}) and "edu" in test_b.get("nll", {}):
        out["edu_test_diff_nll"] = round(float(test_a["nll"]["edu"] - test_b["nll"]["edu"]), 6)
    if note is not None:
        out["note"] = note
    return out


def paired_did_row_bootstrap_ci(
    ss_a: Dict,
    comp_a: Dict,
    ss_b: Dict,
    comp_b: Dict,
    domains: Sequence[str] = MACRO_DOMAINS,
    n_boot: int = 4000,
    seed: int = 2027,
    note: Optional[str] = None,
) -> Dict:
    """Token-weighted ratio bootstrap 95% CI for `(NLL(ss_a) - NLL(comp_a)) - (NLL(ss_b) - NLL(comp_b))`
    with strict row-length & token-count parity checks (M1, M2) and shared per-domain resample indices."""
    macro_boots = np.zeros(n_boot, dtype=np.float64)
    dom_out: Dict[str, Dict] = {}
    for dom_idx, dom in enumerate(domains):
        _assert_same_test_rows(ss_a, comp_a, dom)
        _assert_same_test_rows(ss_a, ss_b, dom)
        _assert_same_test_rows(ss_b, comp_b, dom)
        ce_sa, cnt_sa = _extract_row_ce_and_tok_counts(ss_a, dom)
        ce_ca, cnt_ca = _extract_row_ce_and_tok_counts(comp_a, dom)
        ce_sb, cnt_sb = _extract_row_ce_and_tok_counts(ss_b, dom)
        ce_cb, cnt_cb = _extract_row_ce_and_tok_counts(comp_b, dom)
        if not (
            ce_sa.shape == ce_ca.shape == ce_sb.shape == ce_cb.shape
            and np.array_equal(cnt_sa, cnt_ca)
            and np.array_equal(cnt_sa, cnt_sb)
            and np.array_equal(cnt_sa, cnt_cb)
        ):
            raise ValueError(
                f"DiD row/token mismatch on {dom}: shapes {ce_sa.shape}, {ce_ca.shape}, {ce_sb.shape}, {ce_cb.shape} (M2)"
            )
        ga_row = np.asarray(ss_a["row_nlls"][dom], dtype=np.float64) - np.asarray(comp_a["row_nlls"][dom], dtype=np.float64)
        gb_row = np.asarray(ss_b["row_nlls"][dom], dtype=np.float64) - np.asarray(comp_b["row_nlls"][dom], dtype=np.float64)
        d_row = ga_row - gb_row

        d_ce = (ce_sa - ce_ca) - (ce_sb - ce_cb)
        n = len(d_ce)
        rng_dom = np.random.default_rng((int(seed), int(dom_idx)))
        idx_mat = rng_dom.integers(0, n, size=(n_boot, n))
        boots = d_ce[idx_mat].sum(axis=1) / np.maximum(cnt_sa[idx_mat].sum(axis=1), 1.0)
        macro_boots += boots / float(len(domains))

        tok_diff = (float(ss_a["nll"][dom] - comp_a["nll"][dom])) - (float(ss_b["nll"][dom] - comp_b["nll"][dom]))
        dom_out[dom] = {
            "token_weighted_G_diff": round(tok_diff, 6),
            "row_mean_G_diff": round(float(d_row.mean()), 6),
            "ci95_ratio_bootstrap": [
                round(float(np.percentile(boots, 2.5)), 6),
                round(float(np.percentile(boots, 97.5)), 6),
            ],
            "n_rows": int(n),
            "n_scored_tokens": int(cnt_sa.sum()),
        }
    tok_macro = (float(ss_a["macro_3domain_nll"] - comp_a["macro_3domain_nll"])) - (
        float(ss_b["macro_3domain_nll"] - comp_b["macro_3domain_nll"])
    )
    out = {
        "macro_3domain_G_diff_nll": round(tok_macro, 6),
        "macro_3domain_ci95": [
            round(float(np.percentile(macro_boots, 2.5)), 6),
            round(float(np.percentile(macro_boots, 97.5)), 6),
        ],
        "per_domain": dom_out,
    }
    if note is not None:
        out["note"] = note
    return out


def _select_best_lr_at_step_on_cal(compose_rep: Dict, step_t: int) -> Tuple[str, Dict]:
    best_lr_k = None
    best_rec = None
    best_cal_m = 1e18
    t_key = str(int(step_t))
    for lr_k, lr_obj in compose_rep["lr_curves"].items():
        cks = lr_obj["checkpoints"]
        if t_key not in cks:
            continue
        rec = cks[t_key]
        m_val = rec["cal"]["macro_3domain_nll"]
        if m_val is not None and float(m_val) < best_cal_m:
            best_cal_m = float(m_val)
            best_lr_k = lr_k
            best_rec = rec
    if best_lr_k is None or best_rec is None:
        raise ValueError(f"Milestone step {step_t} missing in compose report for {compose_rep.get('stack_kind')}")
    return best_lr_k, best_rec


def _extract_order_retention_summary(compose_rep: Dict, order_name: str, milestone_step: int) -> Dict:
    by_m = compose_rep.get("drop_and_replace_probes_by_milestone", {})
    if str(milestone_step) not in by_m:
        raise ValueError(
            f"Milestone step {milestone_step} missing in drop_and_replace_probes_by_milestone for "
            f"{compose_rep.get('short_arm')}/{order_name} (M4: refusing silent fallback to cal-best)!"
        )
    probes_t = by_m[str(milestone_step)]["test"]["degradation_when_ablated"]
    rep_c1_deg = probes_t["repeat_core1_r2"]["delta_nll_vs_healed_1_to_2_r2"]
    rep_c2_deg = probes_t["repeat_core2_r2"]["delta_nll_vs_healed_1_to_2_r2"]
    pre_l1_deg = probes_t["replace_loop1_with_pre_r2"]["delta_nll_vs_healed_1_to_2_r2"]
    pre_l2_deg = probes_t["replace_loop2_with_pre_r2"]["delta_nll_vs_healed_1_to_2_r2"]
    drop_l2_r1 = probes_t["drop_core2_only_core1_r1"]["delta_nll_vs_healed_1_to_2_r2"]
    drop_l1_r1 = probes_t["drop_core1_only_core2_r1"]["delta_nll_vs_healed_1_to_2_r2"]

    dom1 = "opc" if order_name == "c_to_m" else "finemath"
    dom2 = "finemath" if order_name == "c_to_m" else "opc"
    pre_l1_dom1 = float(pre_l1_deg.get(dom1, 0.0))
    retention_ok = bool(
        float(rep_c1_deg.get(dom2, 0.0)) >= 0.015
        and float(rep_c2_deg.get(dom1, 0.0)) >= 0.015
        and pre_l1_dom1 >= 0.015
    )
    return {
        "order": order_name,
        "loop1_domain": dom1,
        "loop2_domain": dom2,
        "repeat_core1_r2_delta_nll": rep_c1_deg,
        "repeat_core2_r2_delta_nll": rep_c2_deg,
        "replace_loop1_with_pre_r2_delta_nll": pre_l1_deg,
        "replace_loop2_with_pre_r2_delta_nll": pre_l2_deg,
        "drop_core2_only_core1_r1_delta_nll": drop_l2_r1,
        "drop_core1_only_core2_r1_delta_nll": drop_l1_r1,
        "repeat_core1_degrades_loop2_domain_nll": rep_c1_deg.get(dom2),
        "repeat_core2_degrades_loop1_domain_nll": rep_c2_deg.get(dom1),
        "replace_loop1_with_pre_degrades_loop1_domain_nll": pre_l1_deg.get(dom1),
        "replace_loop1_with_pre_gt_0": bool(pre_l1_dom1 > 0.0),
        "replace_loop1_with_pre_ge_0p015": bool(pre_l1_dom1 >= 0.015),
        "passes_retention_gate": retention_ok,
    }


def _evaluate_milestone_slice(
    loaded: Dict[str, Dict],
    step_t: int,
    min_own_domain_gain: float = 0.0,
    legacy_min_own_domain_gain: float = 0.15,
    legacy_min_g_effect: float = 0.005,
) -> Dict:
    per_arm_summary: Dict[str, Dict] = {}
    all_specs_differentiated = True
    all_specs_legacy_0p15 = True

    for tag, bundle in loaded.items():
        sp_chk = bundle["soup"]["specialist_differentiation_check"]
        base_diff = bool(bundle["soup"].get("specialists_differentiated", sp_chk["each_wins_own_domain_on_cal"]))
        diff_ok = bool(
            base_diff
            and sp_chk["c_opc_cal_gain_over_base"] >= min_own_domain_gain
            and sp_chk["m_finemath_cal_gain_over_base"] >= min_own_domain_gain
        )
        legacy_diff_ok = bool(
            base_diff
            and sp_chk["c_opc_cal_gain_over_base"] >= legacy_min_own_domain_gain
            and sp_chk["m_finemath_cal_gain_over_base"] >= legacy_min_own_domain_gain
        )
        if not diff_ok:
            all_specs_differentiated = False
        if not legacy_diff_ok:
            all_specs_legacy_0p15 = False

        lr_cm, rec_cm = _select_best_lr_at_step_on_cal(bundle["c_to_m"], step_t)
        lr_mc, rec_mc = _select_best_lr_at_step_on_cal(bundle["m_to_c"], step_t)
        lr_ss, rec_ss = _select_best_lr_at_step_on_cal(bundle["soup_to_soup"], step_t)
        lr_pp, rec_pp = _select_best_lr_at_step_on_cal(bundle["pre_to_pre"], step_t)

        if float(rec_cm["cal"]["macro_3domain_nll"]) <= float(rec_mc["cal"]["macro_3domain_nll"]):
            win_order, win_lr, win_rec = "c_to_m", lr_cm, rec_cm
        else:
            win_order, win_lr, win_rec = "m_to_c", lr_mc, rec_mc

        g_x_ci = paired_macro_row_bootstrap_ci(rec_ss["test"], win_rec["test"])
        g_x_cm_ci = paired_macro_row_bootstrap_ci(rec_ss["test"], rec_cm["test"])
        g_x_mc_ci = paired_macro_row_bootstrap_ci(rec_ss["test"], rec_mc["test"])
        vs_soup0_ci = paired_macro_row_bootstrap_ci(bundle["soup"]["soup_star_0step_r2"]["test"], win_rec["test"])
        vs_pre_ci = paired_macro_row_bootstrap_ci(rec_pp["test"], win_rec["test"])

        ret_win = _extract_order_retention_summary(bundle[win_order], win_order, step_t)
        ret_cm = _extract_order_retention_summary(bundle["c_to_m"], "c_to_m", step_t)
        ret_mc = _extract_order_retention_summary(bundle["m_to_c"], "m_to_c", step_t)

        per_arm_summary[tag] = {
            "specialist_check": {
                **sp_chk,
                "specialists_differentiated": diff_ok,
                "passes_legacy_0p15_gain": legacy_diff_ok,
            },
            "milestone_step": int(step_t),
            "cal_selected_order": win_order,
            "cal_selected_lr": float(win_lr),
            "base_r2_test": {
                "test_nll": bundle["soup"]["base_r2"]["test"]["nll"],
                "test_macro_nll": bundle["soup"]["base_r2"]["test"]["macro_3domain_nll"],
            },
            "c_to_m_at_milestone": {
                "lr_cal": float(lr_cm),
                "cal_macro_nll": rec_cm["cal"]["macro_3domain_nll"],
                "test_nll": rec_cm["test"]["nll"],
                "test_macro_nll": rec_cm["test"]["macro_3domain_nll"],
            },
            "m_to_c_at_milestone": {
                "lr_cal": float(lr_mc),
                "cal_macro_nll": rec_mc["cal"]["macro_3domain_nll"],
                "test_nll": rec_mc["test"]["nll"],
                "test_macro_nll": rec_mc["test"]["macro_3domain_nll"],
            },
            "soup_0step_r2_test": {
                "lambda_star": bundle["soup"]["best_lambda_cal"],
                "test_nll": bundle["soup"]["soup_star_0step_r2"]["test"]["nll"],
                "test_macro_nll": bundle["soup"]["soup_star_0step_r2"]["test"]["macro_3domain_nll"],
            },
            "soup_to_soup_healed_at_milestone": {
                "lr_cal": float(lr_ss),
                "cal_macro_nll": rec_ss["cal"]["macro_3domain_nll"],
                "test_nll": rec_ss["test"]["nll"],
                "test_macro_nll": rec_ss["test"]["macro_3domain_nll"],
            },
            "pre_to_pre_healed_at_milestone": {
                "lr_cal": float(lr_pp),
                "cal_macro_nll": rec_pp["cal"]["macro_3domain_nll"],
                "test_nll": rec_pp["test"]["nll"],
                "test_macro_nll": rec_pp["test"]["macro_3domain_nll"],
            },
            "G_X_soup_healed_minus_composed_healed": g_x_ci,
            "G_X_c_to_m": g_x_cm_ci,
            "G_X_m_to_c": g_x_mc_ci,
            "soup_0step_minus_composed_healed": vs_soup0_ci,
            "pre_healed_minus_composed_healed": vs_pre_ci,
            "retention_and_loop1_replacement_test": ret_win,
            "retention_by_order": {"c_to_m": ret_cm, "m_to_c": ret_mc},
            "_win_test_raw": win_rec["test"],
            "_cm_test_raw": rec_cm["test"],
            "_mc_test_raw": rec_mc["test"],
            "_ss_test_raw": rec_ss["test"],
            "_pp_test_raw": rec_pp["test"],
        }

    dot_win = per_arm_summary["eqw2"]["_win_test_raw"]
    bo_win = per_arm_summary["bo_all_eqw2"]["_win_test_raw"]
    xa_win = per_arm_summary["xA_eqw2"]["_win_test_raw"]
    dot_ss = per_arm_summary["eqw2"]["_ss_test_raw"]
    bo_ss = per_arm_summary["bo_all_eqw2"]["_ss_test_raw"]
    xa_ss = per_arm_summary["xA_eqw2"]["_ss_test_raw"]
    dot_pp = per_arm_summary["eqw2"]["_pp_test_raw"]
    bo_pp = per_arm_summary["bo_all_eqw2"]["_pp_test_raw"]
    xa_pp = per_arm_summary["xA_eqw2"]["_pp_test_raw"]

    # Raw absolute differences (explicitly labeled base-confounded per 64_review S2!)
    dot_minus_bo = paired_macro_row_bootstrap_ci(dot_win, bo_win, note="absolute, base-confounded")
    dot_minus_xa = paired_macro_row_bootstrap_ci(dot_win, xa_win, note="absolute, base-confounded")
    dot_minus_bo_cm = paired_macro_row_bootstrap_ci(
        per_arm_summary["eqw2"]["_cm_test_raw"], per_arm_summary["bo_all_eqw2"]["_cm_test_raw"], note="absolute, base-confounded"
    )
    dot_minus_bo_mc = paired_macro_row_bootstrap_ci(
        per_arm_summary["eqw2"]["_mc_test_raw"], per_arm_summary["bo_all_eqw2"]["_mc_test_raw"], note="absolute, base-confounded"
    )
    dot_minus_xa_cm = paired_macro_row_bootstrap_ci(
        per_arm_summary["eqw2"]["_cm_test_raw"], per_arm_summary["xA_eqw2"]["_cm_test_raw"], note="absolute, base-confounded"
    )
    dot_minus_xa_mc = paired_macro_row_bootstrap_ci(
        per_arm_summary["eqw2"]["_mc_test_raw"], per_arm_summary["xA_eqw2"]["_mc_test_raw"], note="absolute, base-confounded"
    )

    # S2 Base gaps (`base_r2` before fine-tuning and `pre->pre` healed at step_t) + Base-Adjusted Gate 1' DiD
    base_r2_dot_minus_bo = paired_macro_row_bootstrap_ci(
        loaded["eqw2"]["soup"]["base_r2"]["test"], loaded["bo_all_eqw2"]["soup"]["base_r2"]["test"], note="base_r2_gap_before_finetune"
    )
    base_r2_dot_minus_xa = paired_macro_row_bootstrap_ci(
        loaded["eqw2"]["soup"]["base_r2"]["test"], loaded["xA_eqw2"]["soup"]["base_r2"]["test"], note="base_r2_gap_before_finetune"
    )
    pre_healed_dot_minus_bo = paired_macro_row_bootstrap_ci(dot_pp, bo_pp, note="pre_to_pre_healed_gap_at_milestone")
    pre_healed_dot_minus_xa = paired_macro_row_bootstrap_ci(dot_pp, xa_pp, note="pre_to_pre_healed_gap_at_milestone")

    # (DOT comp - DOT pre->pre) - (ctrl comp - ctrl pre->pre): negative NLL = DOT gained more over pre->pre than ctrl (S2)
    base_adj_comp_minus_pre_bo = paired_did_row_bootstrap_ci(
        dot_win, dot_pp, bo_win, bo_pp, note="(DOT_comp - DOT_pre) - (bo_all_comp - bo_all_pre); negative = DOT better"
    )
    base_adj_comp_minus_pre_xa = paired_did_row_bootstrap_ci(
        dot_win, dot_pp, xa_win, xa_pp, note="(DOT_comp - DOT_pre) - (xA_comp - xA_pre); negative = DOT better"
    )
    # Positive-is-DOT-better convention (`gain_over_pre(DOT) - gain_over_pre(ctrl)`):
    base_adj_gain_over_pre_bo = paired_did_row_bootstrap_ci(
        dot_pp, dot_win, bo_pp, bo_win, note="(DOT_pre - DOT_comp) - (bo_all_pre - bo_all_comp); positive = DOT better"
    )
    base_adj_gain_over_pre_xa = paired_did_row_bootstrap_ci(
        dot_pp, dot_win, xa_pp, xa_win, note="(DOT_pre - DOT_comp) - (xA_pre - xA_comp); positive = DOT better"
    )

    # Decisive Codex interface DiD: G_DOT - G_ctrl = (DOT soup->soup - DOT comp) - (ctrl soup->soup - ctrl comp)
    g_dot_minus_g_bo = paired_did_row_bootstrap_ci(dot_ss, dot_win, bo_ss, bo_win)
    g_dot_minus_g_xa = paired_did_row_bootstrap_ci(dot_ss, dot_win, xa_ss, xa_win)

    g_dot_ci = per_arm_summary["eqw2"]["G_X_soup_healed_minus_composed_healed"]
    g_bo_ci = per_arm_summary["bo_all_eqw2"]["G_X_soup_healed_minus_composed_healed"]
    g_xa_ci = per_arm_summary["xA_eqw2"]["G_X_soup_healed_minus_composed_healed"]
    g_dot = float(g_dot_ci["macro_3domain_diff_nll"])
    g_bo = float(g_bo_ci["macro_3domain_diff_nll"])
    g_xa = float(g_xa_ci["macro_3domain_diff_nll"])

    # --- NEW RE-GRADED SEPARATED TWO-CONCLUSION RUBRIC (`67_brief_regrade.md` + `68_codex.md` §4) ---
    # (a) Keep task validity (`all_specs_differentiated`);
    # (b) Separate Conclusion 1 (Specialist Composition: G_DOT > 0 with CI > 0) from Conclusion 2 (DOT Interface
    #     Advantage: G_DOT - G_ctrl > 0 with paired DiD CI > 0 against strongest control, plus base-adjusted gain check),
    #     with NO stacked arbitrary thresholds!
    g_dot_lo, g_dot_hi = float(g_dot_ci["macro_3domain_ci95"][0]), float(g_dot_ci["macro_3domain_ci95"][1])
    dbo_lo, dbo_hi = float(g_dot_minus_g_bo["macro_3domain_ci95"][0]), float(g_dot_minus_g_bo["macro_3domain_ci95"][1])
    dxa_lo, dxa_hi = float(g_dot_minus_g_xa["macro_3domain_ci95"][0]), float(g_dot_minus_g_xa["macro_3domain_ci95"][1])
    bgo_bo_lo, bgo_bo_hi = (
        float(base_adj_gain_over_pre_bo["macro_3domain_ci95"][0]),
        float(base_adj_gain_over_pre_bo["macro_3domain_ci95"][1]),
    )
    bgo_xa_lo, bgo_xa_hi = (
        float(base_adj_gain_over_pre_xa["macro_3domain_ci95"][0]),
        float(base_adj_gain_over_pre_xa["macro_3domain_ci95"][1]),
    )

    if not all_specs_differentiated:
        c1_comp = "INVALID_TASK_SPECIALISTS_NOT_DIFFERENTIATED"
        c2_iface = "INVALID_TASK_SPECIALISTS_NOT_DIFFERENTIATED"
        c2_base_adj = "INVALID_TASK_SPECIALISTS_NOT_DIFFERENTIATED"
        graded_verdict = "INVALID_TASK_SPECIALISTS_NOT_DIFFERENTIATED"
    else:
        if g_dot_lo > 0.0:
            c1_comp = "PROMISING"
        elif g_dot_hi < 0.0:
            c1_comp = "NEGATIVE"
        else:
            c1_comp = "INCONCLUSIVE_WITHIN_NOISE"

        if dbo_lo > 0.0 and dxa_lo > 0.0:
            c2_iface = "PROMISING"
        elif dbo_hi < 0.0 or dxa_hi < 0.0:
            c2_iface = "NEGATIVE"
        else:
            c2_iface = "INCONCLUSIVE_WITHIN_NOISE"

        if bgo_bo_lo > 0.0 and bgo_xa_lo > 0.0:
            c2_base_adj = "PROMISING"
        elif bgo_bo_hi < 0.0 or bgo_xa_hi < 0.0:
            c2_base_adj = "NEGATIVE"
        else:
            c2_base_adj = "INCONCLUSIVE_WITHIN_NOISE"

        if c1_comp == "PROMISING" and c2_iface == "PROMISING":
            graded_verdict = "PROMISING_COMPOSITION_AND_DOT_INTERFACE"
        elif c2_iface == "PROMISING":
            graded_verdict = "PROMISING_DOT_INTERFACE_ADVANTAGE"
        elif c1_comp == "PROMISING" and c2_iface == "INCONCLUSIVE_WITHIN_NOISE":
            graded_verdict = "PROMISING_COMPOSITION_INTERFACE_WITHIN_NOISE"
        elif c2_iface == "NEGATIVE":
            graded_verdict = "NEGATIVE_DOT_INTERFACE"
        elif c1_comp == "NEGATIVE":
            graded_verdict = "NEGATIVE_COMPOSITION"
        else:
            graded_verdict = "INCONCLUSIVE_WITHIN_NOISE"

    # --- PRESERVED LEGACY STACKED GATES (`62_gemini` + `62_codex` + `64_review` S1/S2, kept per `68_codex.md`) ---
    gate1_abs_confounded = bool(
        dot_minus_bo["macro_3domain_diff_nll"] <= -0.015 and dot_minus_xa["macro_3domain_diff_nll"] <= -0.015
    )
    gate1_prime_base_adj = bool(
        base_adj_comp_minus_pre_bo["macro_3domain_G_diff_nll"] <= -0.015
        and base_adj_comp_minus_pre_xa["macro_3domain_G_diff_nll"] <= -0.015
        and base_adj_comp_minus_pre_bo["macro_3domain_ci95"][1] < 0.0
        and base_adj_comp_minus_pre_xa["macro_3domain_ci95"][1] < 0.0
    )
    dot_soup = loaded["eqw2"]["soup"]
    dot_macro = float(dot_win["macro_3domain_nll"])
    beats_soup0 = dot_macro < float(dot_soup["soup_star_0step_r2"]["test"]["macro_3domain_nll"])
    beats_single_c = dot_macro < float(dot_soup["core_c_r2"]["test"]["macro_3domain_nll"])
    beats_single_m = dot_macro < float(dot_soup["core_m_r2"]["test"]["macro_3domain_nll"])
    beats_pre_0p01 = float(per_arm_summary["eqw2"]["pre_healed_minus_composed_healed"]["macro_3domain_diff_nll"]) >= 0.010
    gate2_baselines = bool(beats_soup0 and beats_single_c and beats_single_m and beats_pre_0p01)
    gate3_retention = bool(per_arm_summary["eqw2"]["retention_and_loop1_replacement_test"]["passes_retention_gate"])
    s1_ci_and_min_effect = bool(
        g_dot_lo > 0.0
        and dbo_lo > 0.0
        and dxa_lo > 0.0
        and (g_dot - g_bo) >= legacy_min_g_effect
        and (g_dot - g_xa) >= legacy_min_g_effect
    )
    any_within_noise = bool(
        (g_dot_lo <= 0.0 <= g_dot_hi) or (dbo_lo <= 0.0 <= dbo_hi) or (dxa_lo <= 0.0 <= dxa_hi)
    )
    if not all_specs_legacy_0p15:
        legacy_verdict = "INCONCLUSIVE_SPECIALISTS_NOT_DIFFERENTIATED"
    elif gate1_prime_base_adj and gate2_baselines and gate3_retention and s1_ci_and_min_effect:
        legacy_verdict = "GO_OPEN_S5_S6_INTERFACE_COMPOSITION_CONFIRMED"
    elif any_within_noise and dbo_hi >= 0.0 and dxa_hi >= 0.0 and g_dot_hi >= 0.0:
        legacy_verdict = "INCONCLUSIVE_WITHIN_NOISE"
    elif beats_soup0 and not s1_ci_and_min_effect:
        legacy_verdict = "STOP_AFTER_S4_ADAPTATION_ONLY_SOUP_HEALED_MATCHES_COMPOSED"
    else:
        legacy_verdict = "STOP_AFTER_S4_NO_GO"

    for v in per_arm_summary.values():
        v.pop("_win_test_raw", None)
        v.pop("_cm_test_raw", None)
        v.pop("_mc_test_raw", None)
        v.pop("_ss_test_raw", None)
        v.pop("_pp_test_raw", None)

    return {
        "milestone_step": int(step_t),
        "verdict": graded_verdict,
        "graded_conclusions": {
            "task_valid_specialists_differentiated": all_specs_differentiated,
            "conclusion_1_specialist_composition_G_DOT": c1_comp,
            "conclusion_2_dot_interface_advantage_G_DOT_minus_controls": c2_iface,
            "base_adjusted_gain_over_pre_vs_controls": c2_base_adj,
            "G_DOT": round(g_dot, 6),
            "G_DOT_ci95": g_dot_ci["macro_3domain_ci95"],
            "G_bo_all": round(g_bo, 6),
            "G_bo_all_ci95": g_bo_ci["macro_3domain_ci95"],
            "G_xA": round(g_xa, 6),
            "G_xA_ci95": g_xa_ci["macro_3domain_ci95"],
            "G_DOT_minus_G_bo_all": round(g_dot - g_bo, 6),
            "G_DOT_minus_G_bo_all_ci95": g_dot_minus_g_bo["macro_3domain_ci95"],
            "G_DOT_minus_G_xA": round(g_dot - g_xa, 6),
            "G_DOT_minus_G_xA_ci95": g_dot_minus_g_xa["macro_3domain_ci95"],
            "exceeds_0p005_min_effect_note": bool((g_dot - g_bo) >= legacy_min_g_effect and (g_dot - g_xa) >= legacy_min_g_effect),
        },
        "gates": {
            "all_specialists_differentiated_on_cal": all_specs_differentiated,
            "legacy_all_specialists_gain_ge_0p15_on_cal": all_specs_legacy_0p15,
            "gate1_absolute_base_confounded_le_minus_0p015": gate1_abs_confounded,
            "gate1_prime_base_adjusted_pre_did_le_minus_0p015_ci_lt_0": gate1_prime_base_adj,
            "gate2_beats_0step_soup_singles_and_pre_healed_0p010": gate2_baselines,
            "gate3_retention_and_loop1_non_erasure": gate3_retention,
            "codex_decisive_G_DOT_ci_gt_0_and_did_ci_gt_0_min_0p005": s1_ci_and_min_effect,
            "legacy_stacked_verdict": legacy_verdict,
            "G_DOT": round(g_dot, 6),
            "G_bo_all": round(g_bo, 6),
            "G_xA": round(g_xa, 6),
            "G_DOT_minus_G_bo_all": round(g_dot - g_bo, 6),
            "G_DOT_minus_G_xA": round(g_dot - g_xa, 6),
        },
        "base_and_pre_gaps_s2": {
            "base_r2_dot_minus_bo_all": base_r2_dot_minus_bo,
            "base_r2_dot_minus_xA": base_r2_dot_minus_xa,
            "pre_to_pre_healed_dot_minus_bo_all": pre_healed_dot_minus_bo,
            "pre_to_pre_healed_dot_minus_xA": pre_healed_dot_minus_xa,
            "base_adjusted_comp_minus_pre_did_vs_bo_all": base_adj_comp_minus_pre_bo,
            "base_adjusted_comp_minus_pre_did_vs_xA": base_adj_comp_minus_pre_xa,
            "base_adjusted_gain_over_pre_did_vs_bo_all": base_adj_gain_over_pre_bo,
            "base_adjusted_gain_over_pre_did_vs_xA": base_adj_gain_over_pre_xa,
        },
        "dot_minus_bo_all_at_milestone": dot_minus_bo,
        "dot_minus_xA_at_milestone": dot_minus_xa,
        "dot_minus_bo_all_by_order": {"c_to_m": dot_minus_bo_cm, "m_to_c": dot_minus_bo_mc},
        "dot_minus_xA_by_order": {"c_to_m": dot_minus_xa_cm, "m_to_c": dot_minus_xa_mc},
        "G_DOT_minus_G_bo_all_bootstrap": g_dot_minus_g_bo,
        "G_DOT_minus_G_xA_bootstrap": g_dot_minus_g_xa,
        "arms": per_arm_summary,
    }


def compare_lm_compose_arms(
    arm_dirs: Dict[str, Path],
    milestones: Sequence[int] = CANDIDATE_MILESTONES,
    forced_milestone: Optional[int] = None,
    min_own_domain_gain: float = 0.0,
    dot_arm: str = "eqw2",
) -> Dict:
    """Evaluate LM composition across `eqw2`, `bo_all_eqw2`, `xA_eqw2` with full `64_review` fixes (S1-S6, M1-M5)
    and the new separated 2-conclusion graded rubric (`67_brief_regrade.md` & `68_codex.md` §4), while also
    preserving the legacy stacked gates for reference."""
    # council R57/81-82: the DOT-side arm can be another DOT variant (e.g. `xB_eqw2`, T_in only); every internal
    # "eqw2" key below then refers to that arm, and the report records `dot_arm`.
    if dot_arm in ("bo_all_eqw2", "xA_eqw2"):
        raise ValueError(f"dot_arm must be a DOT variant, not a control: {dot_arm!r}")
    req_arms = (dot_arm, "bo_all_eqw2", "xA_eqw2")
    for req in req_arms:
        if req not in arm_dirs:
            raise ValueError(f"--compare requires directory for {req!r}; got {sorted(arm_dirs.keys())}")

    loaded: Dict[str, Dict] = {}
    ref_cfg = None
    ref_ft_cfg = None
    ref_data_meta = None
    ref_test_row_shas = None

    for tag, dpath in arm_dirs.items():
        dp = Path(dpath)
        for req_file in ("finetune_opc.json", "finetune_finemath.json", "soup.json"):
            if not (dp / req_file).is_file():
                raise FileNotFoundError(f"Missing required {req_file} in {dp} (M2)")
        b = {
            "ft_opc": json.loads((dp / "finetune_opc.json").read_text(encoding="utf-8")),
            "ft_finemath": json.loads((dp / "finetune_finemath.json").read_text(encoding="utf-8")),
            "soup": json.loads((dp / "soup.json").read_text(encoding="utf-8")),
            "c_to_m": json.loads((dp / "compose_c_to_m.json").read_text(encoding="utf-8")),
            "m_to_c": json.loads((dp / "compose_m_to_c.json").read_text(encoding="utf-8")),
            "soup_to_soup": json.loads((dp / "compose_soup_to_soup.json").read_text(encoding="utf-8")),
            "pre_to_pre": json.loads((dp / "compose_pre_to_pre.json").read_text(encoding="utf-8")),
        }
        if b["soup"].get("short_arm") != tag:
            raise ValueError(f"Directory {dp} soup.json has short_arm={b['soup'].get('short_arm')!r} != {tag!r}")
        if b["ft_opc"].get("domain") != "opc" or b["ft_finemath"].get("domain") != "finemath":
            raise ValueError(f"Mismatched finetune domain metadata inside {dp} (M2/M3)")
        arm_sha = b["soup"].get("base_sha256")
        arm_seed = int(b["soup"]["seed"])
        if b["ft_opc"].get("base_sha256") != arm_sha or b["ft_finemath"].get("base_sha256") != arm_sha:
            raise ValueError(f"Base checkpoint SHA-256 mismatch between finetune and soup in {dp} (M2)")

        cur_ft = (b["ft_opc"].get("ft_config"), b["ft_finemath"].get("ft_config"))
        if ref_ft_cfg is None:
            ref_ft_cfg = cur_ft
        elif cur_ft != ref_ft_cfg:
            raise ValueError(f"Cross-arm finetune config mismatch in {dp}: {cur_ft} != {ref_ft_cfg} (M2)")

        cur_data_meta = (
            b["soup"].get("data_root"),
            b["soup"].get("eval_rows"),
            b["soup"].get("test_rows"),
        )
        if ref_data_meta is None:
            ref_data_meta = cur_data_meta
        elif cur_data_meta != ref_data_meta:
            raise ValueError(f"Cross-arm data_root/eval_rows/test_rows mismatch in {dp}: {cur_data_meta} != {ref_data_meta} (M2)")

        cur_test_shas = b["soup"]["soup_star_0step_r2"]["test"].get("row_ids_sha256")
        if ref_test_row_shas is None:
            ref_test_row_shas = cur_test_shas
        elif cur_test_shas != ref_test_row_shas:
            raise ValueError(f"Cross-arm test row_ids_sha256 mismatch in {dp}: {cur_test_shas} != {ref_test_row_shas} (M2)")

        # S5: assert soup_to_soup used exact best_lambda_cal from soup.json!
        lam_soup = float(b["soup"]["best_lambda_cal"])
        lam_ss = b["soup_to_soup"].get("soup_lambda")
        if lam_ss is None or abs(float(lam_ss) - lam_soup) > 1e-9:
            raise ValueError(
                f"S5 violation in {dp}: compose_soup_to_soup soup_lambda={lam_ss} != soup.json best_lambda_cal={lam_soup}!"
            )

        for sk in ALL_STACK_KINDS:
            c_obj = b[sk]
            if c_obj.get("short_arm") != tag or c_obj.get("stack_kind") != sk:
                raise ValueError(f"Mismatched arm/stack metadata in {dp}/compose_{sk}.json")
            if int(c_obj["seed"]) != arm_seed:
                raise ValueError(f"Seed mismatch in {dp}/compose_{sk}.json: {c_obj['seed']} vs {arm_seed}")
            if c_obj.get("base_sha256") != arm_sha:
                raise ValueError(f"Base checkpoint SHA-256 mismatch inside {dp} ({sk})!")
            if (c_obj.get("data_root"), c_obj.get("eval_rows"), c_obj.get("test_rows")) != ref_data_meta:
                raise ValueError(f"Data/eval_rows/test_rows mismatch in {dp}/compose_{sk}.json (M2)")
            cur_cfg = (
                arm_seed,
                tuple(tuple(x) for x in c_obj["heal_mix"]),
                int(c_obj["ft_reserve_rows"]),
                tuple(float(x) for x in c_obj["lr_grid"]),
                tuple(int(x) for x in c_obj["checkpoints"]),
            )
            if ref_cfg is None:
                ref_cfg = cur_cfg
            elif cur_cfg != ref_cfg:
                raise ValueError(f"Cross-arm healing config mismatch in {dp}/compose_{sk}.json: {cur_cfg} != {ref_cfg}")
        loaded[tag] = b

    if dot_arm != "eqw2":
        if "eqw2" in loaded:
            raise ValueError("pass either eqw2 or another dot_arm, not both")
        loaded["eqw2"] = loaded.pop(dot_arm)
    req_arms = ("eqw2", "bo_all_eqw2", "xA_eqw2")  # internal keys from here on
    avail = set(int(x) for x in loaded["eqw2"]["c_to_m"]["checkpoints"] if int(x) > 0)
    if forced_milestone is not None:
        if int(forced_milestone) not in avail:
            raise ValueError(f"--milestone {forced_milestone} not in available checkpoints {sorted(avail)}")
        cand_t = [int(forced_milestone)]
    else:
        cand_t = [int(t) for t in milestones if int(t) in avail]
        if not cand_t:
            raise ValueError(f"None of candidate milestones {list(milestones)} found in checkpoints {sorted(avail)} (M4)")

    # Pick common milestone t* strictly on `cal` using symmetric 3-arm mean cal-best composed macro-NLL (zero test peek!)
    best_t_star = cand_t[0]
    best_mean3_cal = 1e18
    per_milestone_cal_summary: Dict[str, Dict] = {}
    for t in cand_t:
        arm_cals: Dict[str, float] = {}
        for tag in req_arms:
            _, rec_cm_t = _select_best_lr_at_step_on_cal(loaded[tag]["c_to_m"], t)
            _, rec_mc_t = _select_best_lr_at_step_on_cal(loaded[tag]["m_to_c"], t)
            arm_cals[tag] = min(
                float(rec_cm_t["cal"]["macro_3domain_nll"]),
                float(rec_mc_t["cal"]["macro_3domain_nll"]),
            )
        mean3_t = float(np.mean(list(arm_cals.values())))
        per_milestone_cal_summary[str(t)] = {
            "step": int(t),
            "mean3_arm_cal_macro_nll": round(mean3_t, 6),
            "per_arm_best_order_cal_macro_nll": {k: round(v, 6) for k, v in arm_cals.items()},
        }
        if mean3_t < best_mean3_cal:
            best_mean3_cal = mean3_t
            best_t_star = t

    # M5: evaluate and report full G_X, DiD CIs, base-adjusted gaps, and graded conclusions at ALL candidate milestones!
    by_milestone: Dict[str, Dict] = {}
    for t in cand_t:
        by_milestone[str(t)] = _evaluate_milestone_slice(loaded, t, min_own_domain_gain=min_own_domain_gain)

    primary = by_milestone[str(best_t_star)]
    for tag, arm_obj in primary["arms"].items():
        arm_obj["locked_milestone_step"] = best_t_star

    return {
        "mode": "compare",
        "dot_arm": dot_arm,
        "grading_protocol": "R57_67_68_separated_graded_ci_plus_legacy_r57_62_64_reference",
        "locked_common_milestone_step": best_t_star,
        "per_milestone_cal_summary": per_milestone_cal_summary,
        "verdict": primary["verdict"],
        "graded_conclusions": primary["graded_conclusions"],
        "gates": primary["gates"],
        "base_and_pre_gaps_s2": primary["base_and_pre_gaps_s2"],
        "dot_minus_bo_all_at_milestone": primary["dot_minus_bo_all_at_milestone"],
        "dot_minus_xA_at_milestone": primary["dot_minus_xA_at_milestone"],
        "dot_minus_bo_all_by_order": primary["dot_minus_bo_all_by_order"],
        "dot_minus_xA_by_order": primary["dot_minus_xA_by_order"],
        "G_DOT_minus_G_bo_all_bootstrap": primary["G_DOT_minus_G_bo_all_bootstrap"],
        "G_DOT_minus_G_xA_bootstrap": primary["G_DOT_minus_G_xA_bootstrap"],
        "arms": primary["arms"],
        "by_milestone": by_milestone,
    }


# -----------------------------------------------------------------------------
# 5. Synthetic R41 Helper, CPU Unit Tests (`--random-init`) & CPU Smoke Runner
# -----------------------------------------------------------------------------

def write_synthetic_r41_dir(root: Path, n_train: int = 32, n_eval: int = 8, vocab: int = 256, seed: int = 123) -> None:
    """Create valid `.bin` (`<u4`) + `.starts` (`u1`) `PackedRows` files for `opc, finemath, codeio, edu` on CPU."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for src in ("opc", "finemath", "codeio", "edu"):
        tr_rows = 0 if src == "edu" else n_train
        for split, n_r in (("train", tr_rows), ("cal", n_eval), ("test", n_eval)):
            stem = root / f"{src}_{split}"
            if n_r == 0:
                Path(str(stem) + ".bin").write_bytes(b"")
                Path(str(stem) + ".starts").write_bytes(b"")
                continue
            # Give each domain a distinct token skew so fine-tuning differentiates quickly even in tiny tests!
            lo = 4 if src == "opc" else (vocab // 3 if src == "finemath" else 2)
            hi = (vocab // 2) if src == "opc" else (vocab - 1)
            ids = rng.integers(lo, max(lo + 8, hi), size=(n_r, ROW), dtype=np.uint32)
            starts = np.zeros((n_r, ROW), dtype=np.uint8)
            starts[:, 0] = 1
            starts[:, 256] = 1  # mid-row document boundary (`starts == 1`)
            if src == "codeio":
                starts[:, 480:] = 2  # EOS padding (`starts == 2`)
            ids.astype("<u4").tofile(str(stem) + ".bin")
            starts.astype("u1").tofile(str(stem) + ".starts")


class LMComposeCPUTests(unittest.TestCase):
    def _tiny_cfg(self) -> Config:
        return Config(d=64, heads=2, kv_heads=2, head_dim=32, ff=128, vocab=256, prefix=8, length=64)

    def test_freeze_boundary_and_dual_core_equivalence_across_3_arms(self):
        cfg = self._tiny_cfg()
        x = torch.randint(1, cfg.vocab, (2, 64), dtype=torch.long)
        s = torch.zeros((2, 64), dtype=torch.long)
        s[:, 0] = 1
        s[:, 32] = 1

        for short in ("eqw2", "bo_all_eqw2", "xA_eqw2", "xB_eqw2"):
            full_arm = resolve_arm_name(short)
            model, _, _ = build_base_model(full_arm, "cpu", seed=4, random_init=True, cfg_override=cfg)
            path = native_path(full_arm)
            base_sd = extract_core_state_dict(core_block_list(model))

            # 1) Single-core R=2 vs Dual-core [base -> base] R=2 MUST match to 0.0!
            model.eval()
            with torch.no_grad(), measurement_runtime("cpu"), anchor_runtime("cpu"):
                model.eval_mode = {"steps": 2}
                h_single = model.readout_hidden(model.hidden(x, path)).clone()
                attach_dual_core_stack(model, base_sd, base_sd, torch.device("cpu"))
                h_dual_same = model.readout_hidden(model.hidden(x, path)).clone()
                self.assertLess(float((h_single - h_dual_same).abs().max()), 1e-6)

            # 2) Perturb core2 -> at R=1 output matches core1 alone; at R=2 [core1->core2] != [core2->core1]!
            alt_sd = {k: (v + 0.05 * torch.randn_like(v)) for k, v in base_sd.items()}
            with torch.no_grad(), measurement_runtime("cpu"), anchor_runtime("cpu"):
                detach_dual_core_stack(model)
                load_core_state_into_blocks(core_block_list(model), base_sd, torch.device("cpu"))
                model.eval_mode = {"steps": 1}
                h_r1_single = model.readout_hidden(model.hidden(x, path)).clone()

                c1, c2 = attach_dual_core_stack(model, base_sd, alt_sd, torch.device("cpu"))
                h_r1_dual = model.readout_hidden(model.hidden(x, path)).clone()
                self.assertLess(float((h_r1_single - h_r1_dual).abs().max()), 1e-6)

                model.eval_mode = {"steps": 2}
                h_12 = model.readout_hidden(model.hidden(x, path)).clone()
                attach_dual_core_stack(model, alt_sd, base_sd, torch.device("cpu"))
                h_21 = model.readout_hidden(model.hidden(x, path)).clone()
                self.assertGreater(float((h_12 - h_21).abs().max()), 1e-4)
                model.eval_mode = {}

            # 3) Gradient isolation at R=2 full backprop: ONLY core1 & core2 get grad; shell & translators/bo_alpha None!
            c1, c2 = attach_dual_core_stack(model, base_sd, alt_sd, torch.device("cpu"))
            trainable = freeze_shell_open_only_cores(model, [c1, c2])
            model.train()
            model.train_steps = (0, 2)
            with training_runtime("cpu", fast_attention=False), anchor_runtime("cpu"):
                loss = masked_lm_loss(model, path, x, s)
                loss.backward()
            model.train_steps = None
            self.assertGreater(sum(float(p.grad.norm().item()) for p in c1.parameters() if p.grad is not None), 0.0)
            self.assertGreater(sum(float(p.grad.norm().item()) for p in c2.parameters() if p.grad is not None), 0.0)
            self.assertIsNone(model.embed.weight.grad)
            for p in model.blocks[0].parameters():
                self.assertIsNone(p.grad)
            for p in model.blocks[3].parameters():
                self.assertIsNone(p.grad)
            for p in model.translators.parameters():
                self.assertIsNone(p.grad)
            if getattr(model, "bo_alpha", None) is not None:
                self.assertIsNone(model.bo_alpha.grad)
            self.assertEqual(len(trainable), len(list(c1.parameters())) + len(list(c2.parameters())))

    def test_disjoint_r41_partition_and_end_to_end_pipeline_with_compare(self):
        cfg = self._tiny_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "r41_synth"
            write_synthetic_r41_dir(data_dir, n_train=40, n_eval=6, vocab=cfg.vocab, seed=77)

            # Verify strict disjointness between specialist fine-tune indices and healing indices + cross-arm parity!
            ft_opc = SingleDomainBatcher(data_dir, "opc", seed=4, steps=3, batch_size=4, seq_len=64)
            heal_b1 = DisjointHealMixBatcher(
                data_dir, mix=[("opc", 2), ("finemath", 2), ("codeio", 2)], seed=4, max_steps=4, ft_reserve_rows=12, seq_len=64
            )
            heal_b2 = DisjointHealMixBatcher(
                data_dir, mix=[("opc", 2), ("finemath", 2), ("codeio", 2)], seed=4, max_steps=4, ft_reserve_rows=12, seq_len=64
            )
            opc_heal_idx = heal_b1.parts[0][3]
            self.assertEqual(len(set(ft_opc.indices.tolist()) & set(opc_heal_idx.tolist())), 0)
            x1, s1 = heal_b1.batch(2, torch.device("cpu"))
            x2, s2 = heal_b2.batch(2, torch.device("cpu"))
            self.assertTrue(torch.equal(x1, x2) and torch.equal(s1, s2))

            # End-to-end execution across all 3 arms (`eqw2`, `bo_all_eqw2`, `xA_eqw2`) and all modes -> `--compare`!
            # Use eval_rows=4 (cal) and test_rows=6 (test) to verify S3 separation!
            write_synthetic_r41_dir(data_dir, n_train=40, n_eval=8, vocab=cfg.vocab, seed=77)
            arm_dirs: Dict[str, Path] = {}
            for short in ("eqw2", "bo_all_eqw2", "xA_eqw2"):
                full_arm = resolve_arm_name(short)
                adir = root / short
                arm_dirs[short] = adir
                for dom in ("opc", "finemath"):
                    run_finetune_core(
                        full_arm, dom, data_dir, adir, seed=4, random_init=True,
                        steps=3, batch_size=4, peak_lr=2e-3, warmup=1, eval_rows=4, test_rows=6,
                        device_str="cpu", cfg_override=cfg, seq_len=64,
                    )

                # M3: swapped --core-c / --core-m MUST raise ValueError!
                with self.assertRaises(ValueError):
                    run_soup_sweep(
                        full_arm, adir / "core_finemath.pt", adir / "core_opc.pt", data_dir, adir,
                        seed=4, random_init=True, lambdas=(0.25, 0.50), eval_rows=4, test_rows=6,
                        device_str="cpu", cfg_override=cfg, seq_len=64,
                    )

                # S5: running soup_to_soup before core_soup_star.pt exists without --soup-lambda MUST raise FileNotFoundError!
                if short == "eqw2":
                    with self.assertRaises(FileNotFoundError):
                        run_compose_healing(
                            full_arm, "soup_to_soup", data_dir, adir,
                            core_c_path=adir / "core_opc.pt", core_m_path=adir / "core_finemath.pt",
                            soup_path=adir / "core_soup_star.pt", soup_lambda=None,
                            seed=4, random_init=True, lrs=(1e-3,), checkpoints=(0, 2),
                            heal_mix_str="opc:2,finemath:2,codeio:2", ft_reserve_rows=12,
                            eval_rows=4, test_rows=6, device_str="cpu", cfg_override=cfg, seq_len=64,
                        )

                soup_rep = run_soup_sweep(
                    full_arm, adir / "core_opc.pt", adir / "core_finemath.pt", data_dir, adir,
                    seed=4, random_init=True, lambdas=(0.25, 0.50, 0.75), eval_rows=4, test_rows=6,
                    device_str="cpu", cfg_override=cfg, seq_len=64,
                )
                self.assertIn("best_lambda_cal", soup_rep)
                self.assertIn("specialists_differentiated", soup_rep)
                self.assertEqual(len(soup_rep["soup_star_0step_r2"]["test"]["row_nlls"]["opc"]), 6)
                self.assertEqual(soup_rep["soup_star_0step_r2"]["cal"]["n_rows_by_source"]["opc"], 4)

                for sk in ALL_STACK_KINDS:
                    c_rep = run_compose_healing(
                        full_arm, sk, data_dir, adir,
                        core_c_path=adir / "core_opc.pt",
                        core_m_path=adir / "core_finemath.pt",
                        soup_path=adir / "core_soup_star.pt",
                        seed=4, random_init=True,
                        lrs=(1e-3, 3e-3), checkpoints=(0, 2, 4),
                        heal_mix_str="opc:2,finemath:2,codeio:2",
                        ft_reserve_rows=12, eval_rows=4, test_rows=6,
                        device_str="cpu", cfg_override=cfg, seq_len=64,
                    )
                    self.assertIn("replace_loop1_with_pre_r2", c_rep["drop_and_replace_probes_at_cal_best"]["test"]["probes"])
                    # S4: verify bf16 per-milestone checkpoints healed_{sk}_t2.pt & t4.pt exist on disk!
                    self.assertTrue((adir / f"healed_{sk}_t2.pt").is_file())
                    self.assertTrue((adir / f"healed_{sk}_t4.pt").is_file())

                # Standalone --drop-core check loading a bf16 milestone checkpoint (S4)
                dc_rep = run_drop_core_standalone(
                    full_arm, adir / "healed_c_to_m_t2.pt", data_dir, adir / "drop_core_c_to_m_t2.json",
                    seed=4, random_init=True, eval_rows=4, test_rows=6, device_str="cpu", cfg_override=cfg, seq_len=64,
                )
                self.assertIn("replace_loop1_with_pre_r2", dc_rep["test"]["degradation_when_ablated"])

            cmp_rep = compare_lm_compose_arms(arm_dirs, milestones=(2, 4), min_own_domain_gain=-10.0)
            self.assertIn("verdict", cmp_rep)
            self.assertIn("graded_conclusions", cmp_rep)
            self.assertIn("base_and_pre_gaps_s2", cmp_rep)
            self.assertIn("2", cmp_rep["by_milestone"])
            self.assertIn("4", cmp_rep["by_milestone"])
            self.assertEqual(cmp_rep["dot_minus_bo_all_at_milestone"]["note"], "absolute, base-confounded")
            self.assertIn("G_DOT", cmp_rep["gates"])
            self.assertIn("c_to_m", cmp_rep["dot_minus_bo_all_by_order"])
            self.assertIn("m_to_c", cmp_rep["dot_minus_bo_all_by_order"])
            self.assertIn("G_X_c_to_m", cmp_rep["arms"]["eqw2"])
            self.assertIn("G_X_m_to_c", cmp_rep["arms"]["eqw2"])
            self.assertEqual(cmp_rep["locked_common_milestone_step"], cmp_rep["arms"]["eqw2"]["locked_milestone_step"])
            self.assertEqual(cmp_rep["dot_arm"], "eqw2")

            # council R57/81-82: the DOT side can be another DOT variant (xB_eqw2). A relabelled copy of the eqw2
            # directory graded with dot_arm="xB_eqw2" must give identical numbers.
            import shutil as _sh
            xb_dir = Path(str(arm_dirs["eqw2"]) + "_as_xB")
            _sh.copytree(arm_dirs["eqw2"], xb_dir)
            for jf in xb_dir.glob("*.json"):
                obj = json.loads(jf.read_text(encoding="utf-8"))
                if obj.get("short_arm") == "eqw2":
                    obj["short_arm"] = "xB_eqw2"
                    jf.write_text(json.dumps(obj), encoding="utf-8")
            xb_dirs = {"xB_eqw2": xb_dir, "bo_all_eqw2": arm_dirs["bo_all_eqw2"], "xA_eqw2": arm_dirs["xA_eqw2"]}
            cmp_xb = compare_lm_compose_arms(xb_dirs, milestones=(2, 4), min_own_domain_gain=-10.0, dot_arm="xB_eqw2")
            self.assertEqual(cmp_xb["dot_arm"], "xB_eqw2")
            self.assertEqual(cmp_xb["verdict"], cmp_rep["verdict"])
            self.assertAlmostEqual(float(cmp_xb["gates"]["G_DOT"]), float(cmp_rep["gates"]["G_DOT"]), places=9)
            with self.assertRaises(ValueError):
                compare_lm_compose_arms(xb_dirs, milestones=(2, 4), min_own_domain_gain=-10.0)  # eqw2 missing
            with self.assertRaises(ValueError):
                compare_lm_compose_arms(dict(xb_dirs, eqw2=arm_dirs["eqw2"]), milestones=(2, 4), min_own_domain_gain=-10.0, dot_arm="xB_eqw2")

            # Verify --compare rejects cross-arm seed mismatch (M2) and soup_lambda mismatch (S5) and missing milestone probe (M4)
            bad_p = arm_dirs["xA_eqw2"] / "compose_c_to_m.json"
            orig_txt = bad_p.read_text(encoding="utf-8")
            bad_obj = json.loads(orig_txt)
            bad_obj["seed"] = 999
            bad_p.write_text(json.dumps(bad_obj), encoding="utf-8")
            with self.assertRaises(ValueError):
                compare_lm_compose_arms(arm_dirs, milestones=(2, 4), min_own_domain_gain=-10.0)
            bad_p.write_text(orig_txt, encoding="utf-8")

            bad_ss = arm_dirs["eqw2"] / "compose_soup_to_soup.json"
            orig_ss = bad_ss.read_text(encoding="utf-8")
            ss_obj = json.loads(orig_ss)
            ss_obj["soup_lambda"] = 0.12345
            bad_ss.write_text(json.dumps(ss_obj), encoding="utf-8")
            with self.assertRaises(ValueError):
                compare_lm_compose_arms(arm_dirs, milestones=(2, 4), min_own_domain_gain=-10.0)
            bad_ss.write_text(orig_ss, encoding="utf-8")

            with self.assertRaises(ValueError):
                _extract_order_retention_summary(json.loads(orig_txt), "c_to_m", milestone_step=999)

            # S6: missing MACRO_DOMAINS split MUST raise FileNotFoundError!
            (data_dir / "codeio_cal.bin").unlink()
            m_tmp, _, _ = build_base_model(resolve_arm_name("eqw2"), "cpu", seed=4, random_init=True, cfg_override=cfg)
            with self.assertRaises(FileNotFoundError):
                eval_split_nll(m_tmp, native_path(resolve_arm_name("eqw2")), data_dir, "cal", EVAL_SOURCES_CAL, depth_r=2, max_rows=4, seq_len=64)


def run_d768_random_init_cpu_smoke() -> Dict:
    """Real `d = 768` (`57.8M` non-emb / `96.46M` total) `--random-init` CPU smoke across `eqw2`, `bo_all_eqw2`, and
    `xA_eqw2` verifying exact parameter counts (`42,478,080` 1x core, `84,956,160` 2x untied core), finetune, soup,
    compose (`c_to_m` + `soup_to_soup`), and `replace_loop1_with_pre` probes without needing GPU or real checkpoints."""
    t0 = time.time()
    summary: Dict[str, Dict] = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data_dir = root / "r41_d768_smoke"
        write_synthetic_r41_dir(data_dir, n_train=16, n_eval=4, vocab=50304, seed=2027)

        for short in ("eqw2", "bo_all_eqw2", "xA_eqw2"):
            full_arm = resolve_arm_name(short)
            adir = root / short
            ft_c = run_finetune_core(
                full_arm, "opc", data_dir, adir, seed=4, random_init=True,
                steps=2, batch_size=2, peak_lr=4.2e-4, warmup=1, eval_rows=2, test_rows=4,
                device_str="cpu", seq_len=64,
            )
            ft_m = run_finetune_core(
                full_arm, "finemath", data_dir, adir, seed=4, random_init=True,
                steps=2, batch_size=2, peak_lr=4.2e-4, warmup=1, eval_rows=2, test_rows=4,
                device_str="cpu", seq_len=64,
            )
            sp = run_soup_sweep(
                full_arm, adir / "core_opc.pt", adir / "core_finemath.pt", data_dir, adir,
                seed=4, random_init=True, lambdas=(0.25, 0.50, 0.75), eval_rows=2, test_rows=4,
                device_str="cpu", seq_len=64,
            )
            cm = run_compose_healing(
                full_arm, "c_to_m", data_dir, adir,
                core_c_path=adir / "core_opc.pt", core_m_path=adir / "core_finemath.pt",
                seed=4, random_init=True, lrs=(3e-4,), checkpoints=(0, 2),
                heal_mix_str="opc:1,finemath:1,codeio:1", ft_reserve_rows=4, eval_rows=2, test_rows=4,
                device_str="cpu", seq_len=64,
            )
            assert (adir / "healed_c_to_m_t2.pt").is_file()
            summary[short] = {
                "full_arm": full_arm,
                "n_total_params": ft_c["n_total_params"],
                "n_trainable_1core_params": ft_c["n_trainable_core_params"],
                "n_trainable_2core_params": cm["n_trainable_2core_params"],
                "specialists_differentiated": sp["specialists_differentiated"],
                "saved_milestone_ckpts": list(cm["saved_milestone_ckpts"].keys()),
                "opc_ft_loss_step2": ft_c["train_log"][-1]["loss"],
                "finemath_ft_loss_step2": ft_m["train_log"][-1]["loss"],
                "best_soup_lambda": sp["best_lambda_cal"],
                "compose_step0_cal_macro_nll": cm["lr_curves"]["0.0003"]["checkpoints"]["0"]["cal"]["macro_3domain_nll"],
                "compose_step2_cal_macro_nll": cm["lr_curves"]["0.0003"]["checkpoints"]["2"]["cal"]["macro_3domain_nll"],
            }

    return {
        "status": "D768_RANDOM_INIT_CPU_SMOKE_OK",
        "elapsed_sec": round(time.time() - t0, 2),
        "arms": summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="LM Specialist Core Composition & Healing Pilot (R57/61-62)")
    ap.add_argument("--test", action="store_true", help="Run CPU unit tests (--random-init)")
    ap.add_argument("--smoke-cpu", action="store_true", help="Run real d=768 3-arm --random-init CPU smoke check")
    ap.add_argument("--arm", type=str, default="eqw2", help="eqw2 | bo_all_eqw2 | xA_eqw2 (or full SPECS arm)")
    ap.add_argument("--run", type=Path, default=None, help="Directory with terminal.pt (or batch root with s{seed}/{arm}/terminal.pt)")
    ap.add_argument("--random-init", action="store_true", help="Initialize base model without loading terminal.pt (CPU test/smoke)")
    ap.add_argument("--data", type=Path, default=None, help="R41 PackedRows directory (or DOT_R41 / DOT_R37_DATA env)")
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--eval-rows", type=int, default=256, help="Rows per source on cal (and non-milestone diagnostic steps)")
    ap.add_argument("--test-rows", type=int, default=1024, help="Rows per source on test at milestones {100,200,500}, soup, specialists, and probes (S3)")
    ap.add_argument("--out", type=Path, default=None, help="Output directory (or JSON file for --drop-core / --compare)")

    # Mode flags
    ap.add_argument("--finetune-core", choices=("opc", "finemath"), default=None, help="Mode 1: fine-tune 6 core blocks on domain")
    ap.add_argument("--ft-steps", type=int, default=8192)
    ap.add_argument("--ft-batch", type=int, default=32)
    ap.add_argument("--ft-lr", type=float, default=4.2e-4, help="Peak AdamW LR (4.2e-4)")
    ap.add_argument("--ft-warmup", type=int, default=256)

    ap.add_argument("--soup", action="store_true", help="Mode 3: 0-step WeightSoup lambda sweep at R=2")
    ap.add_argument("--lambdas", type=str, default="0.25,0.35,0.50,0.65,0.75")

    ap.add_argument("--compose", action="store_true", help="Mode 2 & 4 + Codex control: 2-core stack healing at R=2")
    ap.add_argument("--stack", choices=(*ALL_STACK_KINDS, "all"), default="all")
    ap.add_argument("--core-c", type=Path, default=None, help="Path to core_opc.pt")
    ap.add_argument("--core-m", type=Path, default=None, help="Path to core_finemath.pt")
    ap.add_argument("--soup-ckpt", type=Path, default=None, help="Path to core_soup_star.pt")
    ap.add_argument("--soup-lambda", type=float, default=None, help="Explicit soup lambda override only when --soup-ckpt is omitted (S5)")
    ap.add_argument("--lrs", type=str, default="1e-4,3e-4,1e-3,3e-3")
    ap.add_argument("--checkpoints", type=str, default="0,50,100,200,500,1000")
    ap.add_argument("--heal-mix", type=str, default="opc:12,finemath:12,codeio:8")
    ap.add_argument("--ft-reserve-rows", type=int, default=8192 * 32)

    ap.add_argument("--drop-core", action="store_true", help="Mode 5: standalone drop/repeat/replace-with-pre probe")
    ap.add_argument("--healed-ckpt", type=Path, default=None, help="Path to healed_{stack}_t{t}.pt or healed_{stack}_best.pt for --drop-core")

    ap.add_argument("--compare", nargs="+", default=None, help="Compare arm directories: eqw2=DIR1 bo_all_eqw2=DIR2 xA_eqw2=DIR3")
    ap.add_argument("--dot-arm", type=str, default="eqw2", help="DOT-side arm for --compare (short tag, e.g. xB_eqw2); council R57/81-82")
    ap.add_argument("--milestone", type=int, default=None, help="Optional fixed milestone step for --compare (default: lock on cal in {100,200,500})")
    args = ap.parse_args()

    if args.test or args.smoke_cpu or not (
        args.finetune_core or args.soup or args.compose or args.drop_core or args.compare
    ):
        run_default_test = not (args.test or args.smoke_cpu)
        if args.test or run_default_test:
            suite = unittest.defaultTestLoader.loadTestsFromTestCase(LMComposeCPUTests)
            res = unittest.TextTestRunner(verbosity=2).run(suite)
            if not res.wasSuccessful():
                raise SystemExit(1)
        if args.smoke_cpu:
            sm = run_d768_random_init_cpu_smoke()
            txt = json.dumps(sm, indent=2)
            print(txt)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(txt + "\n", encoding="utf-8")
        return

    if args.compare:
        arm_map: Dict[str, Path] = {}
        for item in args.compare:
            k, v = item.split("=", 1)
            tag = short_arm_tag(resolve_arm_name(k.strip()))
            if tag in arm_map:
                raise ValueError(f"Duplicate arm {tag!r} in --compare!")
            arm_map[tag] = Path(v.strip())
        rep = compare_lm_compose_arms(arm_map, forced_milestone=args.milestone, dot_arm=args.dot_arm)
        txt = json.dumps(rep, indent=2)
        print(txt)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(txt + "\n", encoding="utf-8")
        return

    full_arm = resolve_arm_name(args.arm)
    data_root = resolve_data_root(args.data)
    if args.out is None:
        raise ValueError("--out is required for training / evaluation modes!")

    if args.finetune_core:
        rep = run_finetune_core(
            full_arm=full_arm,
            domain=args.finetune_core,
            data_root=data_root,
            out_dir=args.out,
            seed=args.seed,
            run_or_ckpt=args.run,
            random_init=args.random_init,
            steps=args.ft_steps,
            batch_size=args.ft_batch,
            peak_lr=args.ft_lr,
            warmup=args.ft_warmup,
            eval_rows=args.eval_rows,
            test_rows=args.test_rows,
            device_str=args.device,
        )
        print(json.dumps({k: v for k, v in rep.items() if k != "train_log"}, indent=2))
        return

    if args.soup:
        c_p = args.core_c or (args.out / "core_opc.pt")
        m_p = args.core_m or (args.out / "core_finemath.pt")
        lams = tuple(float(x) for x in args.lambdas.split(",") if x.strip())
        rep = run_soup_sweep(
            full_arm=full_arm,
            core_c_path=c_p,
            core_m_path=m_p,
            data_root=data_root,
            out_dir=args.out,
            seed=args.seed,
            run_or_ckpt=args.run,
            random_init=args.random_init,
            lambdas=lams,
            eval_rows=args.eval_rows,
            test_rows=args.test_rows,
            device_str=args.device,
        )
        print(
            json.dumps(
                {
                    "arm": rep["short_arm"],
                    "best_lambda_cal": rep["best_lambda_cal"],
                    "specialists_differentiated": rep["specialists_differentiated"],
                    "specialist_check": rep["specialist_differentiation_check"],
                },
                indent=2,
            )
        )
        return

    if args.compose:
        c_p = args.core_c or (args.out / "core_opc.pt")
        m_p = args.core_m or (args.out / "core_finemath.pt")
        s_p = args.soup_ckpt or (args.out / "core_soup_star.pt")
        lrs = tuple(float(x) for x in args.lrs.split(",") if x.strip())
        cps = tuple(int(x) for x in args.checkpoints.split(",") if x.strip())
        stacks = ALL_STACK_KINDS if args.stack == "all" else (args.stack,)
        for sk in stacks:
            rep = run_compose_healing(
                full_arm=full_arm,
                stack_kind=sk,
                data_root=data_root,
                out_dir=args.out,
                core_c_path=c_p if sk != "pre_to_pre" else None,
                core_m_path=m_p if sk != "pre_to_pre" else None,
                soup_path=s_p if sk == "soup_to_soup" else None,
                soup_lambda=args.soup_lambda if sk == "soup_to_soup" else None,
                seed=args.seed,
                run_or_ckpt=args.run,
                random_init=args.random_init,
                lrs=lrs,
                checkpoints=cps,
                heal_mix_str=args.heal_mix,
                ft_reserve_rows=args.ft_reserve_rows,
                eval_rows=args.eval_rows,
                test_rows=args.test_rows,
                device_str=args.device,
            )
            print(json.dumps({"arm": rep["short_arm"], "stack": sk, "best_on_cal": rep["best_on_cal"]}, indent=2), flush=True)
        return

    if args.drop_core:
        if args.healed_ckpt is None:
            raise ValueError("--drop-core requires --healed-ckpt PATH!")
        rep = run_drop_core_standalone(
            full_arm=full_arm,
            healed_ckpt_path=args.healed_ckpt,
            data_root=data_root,
            out_path=args.out,
            seed=args.seed,
            run_or_ckpt=args.run,
            random_init=args.random_init,
            eval_rows=args.eval_rows,
            test_rows=args.test_rows,
            device_str=args.device,
        )
        print(json.dumps(rep, indent=2))
        return


if __name__ == "__main__":
    main()
