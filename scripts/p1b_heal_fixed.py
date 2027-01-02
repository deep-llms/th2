"""P1′ healing with a FIXED block path for every arm (Codex R57/41).

The original healing (scripts/p1b_reg16.py run_healing_curve) used each arm's own cal-selected path, and only DOT's
was exactly three A blocks then three B blocks. Here every arm heals the same path A0 A1 A2 -> B1 B2 B3 taken from its
specialists ('spec'), or the same indices taken from the pretrained model before fine-tuning ('pre'; control that
removes the specialists). Shell frozen, same batches, same loss and LR as the original healing. Reports the composed
test metrics at 0/100/200/500/1000 steps, the first checkpoint reaching 50% paired EM, and wall time.
"""
import argparse
import copy
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1b_reg16 as P  # noqa: E402

PATH = [("A", 0), ("A", 1), ("A", 2), ("B", 1), ("B", 2), ("B", 3)]


def _detect_seam_after_idx(path, explicit_idx: int) -> int:
    if explicit_idx >= 0:
        if explicit_idx >= len(path) - 1:
            raise ValueError(f"--seam-after-idx={explicit_idx} out of range for path of length {len(path)}")
        return explicit_idx
    transitions = [i for i in range(len(path) - 1) if path[i][0] != path[i + 1][0]]
    if len(transitions) == 1:
        return transitions[0]
    if len(transitions) == 0:
        return max(0, len(path) // 2 - 1)
    raise ValueError(
        f"Path {path} has multiple specialist transitions {transitions}; pass explicit --seam-after-idx!"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--source", choices=("spec", "pre"), default="spec")
    ap.add_argument("--steps", default="100,200,500,1000")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--path", default="A0,A1,A2,B1,B2,B3", help="block path, e.g. A0,A1,A2,B0,B1,B2")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--eval-split", choices=("test", "cal"), default="test", help="cal (seed data_seed+7) for LR selection")
    ap.add_argument("--final-loss-only", action="store_true", help="heal with the final-board CE only (no intermediate step targets; agy R57/45)")
    ap.add_argument("--seam-only", action="store_true", help="freeze all 6 blocks and train only identity-init d x d W_seam at A2 -> B1 boundary (agy R57/56)")
    ap.add_argument("--seam-after-idx", type=int, default=-1, help="block index after which W_seam is inserted (-1 = auto-detect A->B boundary, index 2 for A0,A1,A2,B1,B2,B3)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device(a.device)
    P.summarize_metrics = lambda ev: ev  # keep per_pair_both_correct (1,024 pairs) for paired bootstrap (agy R57/43)
    if a.final_loss_only:
        import torch.nn.functional as F
        P.compute_dense_and_intermediate_loss = lambda fl, il, fin, stp: F.cross_entropy(fl.reshape(-1, P.MOD_P), fin.reshape(-1))
    b = torch.load(a.ckpt, map_location=dev, weights_only=False)
    cfg = P.Reg16Config(**b["cfg"])
    seed, data_seed = int(b["seed"]), int(b["data_seed"])
    pre = P.Reg16ElasticBackbone(cfg).to(dev)
    pre.load_state_dict(b["pre_state_dict"])
    if a.source == "spec":
        ma = copy.deepcopy(pre); ma.macros.load_state_dict(b["a_macros_state_dict"])
        mb = copy.deepcopy(pre); mb.macros.load_state_dict(b["b_macros_state_dict"])
        bm = {"A": list(ma.macros), "B": list(mb.macros)}
    else:
        bm = {"A": list(pre.macros), "B": list(pre.macros)}
    path = [(x[0], int(x[1:])) for x in a.path.split(",")]
    blocks = [bm[t][i] for t, i in path]
    seam_idx = _detect_seam_after_idx(path, a.seam_after_idx) if a.seam_only else -1
    n_trainable = (cfg.d * cfg.d) if a.seam_only else sum(p.numel() for blk in blocks for p in blk.parameters())
    if a.eval_split == "test":
        comp_test = P.generate_p1b_dataset("composed", "test", 1024, seed=data_seed + 8, paired_perturbation=True)
    else:
        comp_test = P.generate_p1b_dataset("composed", "cal", 1024, seed=data_seed + 7, paired_perturbation=True)
    zero = P.evaluate_block_sequence(pre, blocks, comp_test, dev)
    cps = tuple(int(x) for x in a.steps.split(","))
    t0 = time.time()
    curve = P.run_healing_curve(
        pre,
        blocks,
        comp_test,
        dev,
        checkpoints=cps,
        lr=a.lr,
        seed=seed,
        data_seed=data_seed,
        seam_only=bool(a.seam_only),
        seam_after_idx=max(0, seam_idx),
    )
    sec = time.time() - t0
    curve = {"heal_0": zero, **curve}
    order = sorted(curve, key=lambda s: int(s.split("_")[1]))
    first50 = next((int(k.split("_")[1]) for k in order if curve[k].get("paired_em", 0) >= 50.0), None)
    first80 = next((int(k.split("_")[1]) for k in order if curve[k].get("paired_em", 0) >= 80.0), None)
    res = dict(
        arm=cfg.arm,
        seed=seed,
        source=a.source,
        seam_only=bool(a.seam_only),
        seam_after_block_idx=seam_idx if a.seam_only else None,
        n_trainable_params=int(n_trainable),
        lr=a.lr,
        eval_split=a.eval_split,
        final_loss_only=bool(a.final_loss_only),
        path=[f"{t}{i}" for t, i in path],
        curve=curve,
        first_step_paired_em_ge_50=first50,
        first_step_paired_em_ge_80=first80,
        heal_seconds=round(sec, 1),
    )
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: (v if k != "curve" else {kk: {q: vv.get(q) for q in ("nll", "per_reg_acc_pct", "single_em", "paired_em")} for kk, vv in v.items()}) for k, v in res.items()}), flush=True)


if __name__ == "__main__":
    main()
