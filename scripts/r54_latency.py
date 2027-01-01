"""R54: real inference latency of the R52 WCA arms at block budgets M = 6 / 9 / 12 on one GPU, for the R52 gate's lambda
(temp/council/R52/decision.md: L_X(9) <= L_0(6) - lambda d - 0.005, lambda from the true latency; council R54 Codex).

Forward only (token_losses, the same call the evaluation uses), bf16 autocast inside the measurement runtimes, a batch of
4 real measurement rows, warm-up then timed iterations; budgets alternate inside every round to cancel drift.
lambda = (t9 - t6) / (t12 - t6). The architecture (not the weights) sets the latency, so each arm is built from its spec.

  CUDA_VISIBLE_DEVICES=0 python -u scripts/r54_latency.py --rows ROWS --arms ARM ... --out OUT.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--arms', nargs='+', required=True)
    p.add_argument('--iters', type=int, default=60)
    p.add_argument('--warm', type=int, default=10)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    from efficient_llm.warm_order.adaptation_runtime import measurement_runtime
    from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
    from efficient_llm.warm_order.loop_screen import SPECS, config_for, make_model, native_path
    from scripts.local_screen import load as load_rows
    from scripts.wca_links import install_wca
    rows, ids, _ = load_rows(a.rows)
    tokens = rows.batch(ids['measurement'][:4], 'cuda')
    res = {}
    for arm in a.arms:
        torch.manual_seed(0)
        model = make_model(config_for(arm), arm).to('cuda').eval()
        model.passes = SPECS[arm].get('passes', 3)
        if getattr(model, 'wca_kind', None) is None:
            install_wca(model, dict(kind='eval'))
        path = native_path(arm)
        budgets = (('6', 1, None), ('9', 2, '135'), ('12', 2, None))

        def run(R, pth):
            model.eval_mode = dict(steps=R)
            model._wca_eval_path = pth
            try:
                return model.token_losses(tokens, path, skip=None)
            finally:
                model.eval_mode = {}
                model._wca_eval_path = None
        times = {b[0]: [] for b in budgets}
        with torch.inference_mode(), measurement_runtime('cuda'), anchor_runtime('cuda'):
            for rnd in range(a.rounds):
                order = budgets if rnd % 2 == 0 else tuple(reversed(budgets))
                for M, R, pth in order:
                    for _ in range(a.warm):
                        run(R, pth)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(a.iters):
                        run(R, pth)
                    torch.cuda.synchronize()
                    times[M].append((time.perf_counter() - t0) / a.iters)
        t = {M: sorted(v)[len(v) // 2] for M, v in times.items()}  # median over rounds
        lam = (t['9'] - t['6']) / (t['12'] - t['6'])
        res[arm] = dict(ms={M: round(1000 * v, 3) for M, v in t.items()}, per_round_ms={M: [round(1000 * x, 3) for x in v]
                        for M, v in times.items()}, lam=lam)
        print(arm[-24:], res[arm]['ms'], 'lambda', round(lam, 4), flush=True)
        del model
        torch.cuda.empty_cache()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(batch=list(tokens.shape), iters=a.iters, rounds=a.rounds, arms=res), indent=1) + '\n')


if __name__ == '__main__':
    main()
