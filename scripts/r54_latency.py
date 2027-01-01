"""R54: real inference latency of the R52 WCA arms for the R52 gate's lambda (temp/council/R52/decision.md:
L_X(9) <= L_0(6) - lambda_X d - 0.005, lambda from the true latency; council R54 Codex 03 / agy 04 fixes).

lambda_X = (t_X(9) - t_A0(6)) / (t_A0(12) - t_A0(6)): the gate interpolates A0's NLL, so the denominator is A0's cost
(Codec overhead of A2 / A3' stays in the numerator). M = 9 uses path 135 for A1 / A2 and 315 for A3'. Valid only when
t_A0(6) < t_X(9) < t_A0(12).
Inference regime (agy 04): bf16 autocast with fused SDPA (training_runtime(fast_attention=True), as scripts/r33_timing.py),
torch.inference_mode, eval(); forward = token_losses on a batch of 4 real measurement rows. All arms are built first and
timed interleaved inside every round (arm order and budget order reversed on odd rounds); the median over rounds is kept.
A0 is always timed (added if not listed).

  CUDA_VISIBLE_DEVICES=0 python -u scripts/r54_latency.py --rows ROWS --arms ARM ... --out OUT.json
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def a0_of(arm):
    return re.sub(r'wca_a[0-9p]+_', 'wca_a0_', arm)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--arms', nargs='+', required=True)
    p.add_argument('--iters', type=int, default=60)
    p.add_argument('--warm', type=int, default=10)
    p.add_argument('--rounds', type=int, default=4)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    from efficient_llm.warm_order.adaptation_runtime import training_runtime
    from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
    from efficient_llm.warm_order.loop_screen import SPECS, config_for, make_model, native_path
    from scripts.local_screen import load as load_rows
    from scripts.wca_links import install_wca
    a0 = a0_of(a.arms[0])
    arms = [a0] + [x for x in a.arms if x != a0]
    rows, ids, _ = load_rows(a.rows)
    tokens = rows.batch(ids['measurement'][:4], 'cuda')
    models = {}
    for arm in arms:
        torch.manual_seed(0)
        m = make_model(config_for(arm), arm).to('cuda').eval()
        m.passes = SPECS[arm].get('passes', 3)
        if getattr(m, 'wca_kind', None) is None:
            install_wca(m, dict(kind='eval'))
        models[arm] = m

    def m9_path(arm):
        return '315' if '_wca_a3p_' in arm else '135'

    def run(arm, R, pth):
        m = models[arm]
        m.eval_mode = dict(steps=R)
        m._wca_eval_path = pth
        try:
            return m.token_losses(tokens, native_path(arm), skip=None)
        finally:
            m.eval_mode = {}
            m._wca_eval_path = None
    times = {arm: {'6': [], '9': [], '12': []} for arm in arms}
    with torch.inference_mode(), training_runtime('cuda', fast_attention=True), anchor_runtime('cuda'), \
            torch.autocast('cuda', dtype=torch.bfloat16):
        for rnd in range(a.rounds):
            order = arms if rnd % 2 == 0 else list(reversed(arms))
            for arm in order:
                budgets = (('6', 1, None), ('9', 2, m9_path(arm)), ('12', 2, None))
                for M, R, pth in (budgets if rnd % 2 == 0 else tuple(reversed(budgets))):
                    for _ in range(a.warm):
                        run(arm, R, pth)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(a.iters):
                        run(arm, R, pth)
                    torch.cuda.synchronize()
                    times[arm][M].append((time.perf_counter() - t0) / a.iters)
    med = {arm: {M: sorted(v)[len(v) // 2] for M, v in t.items()} for arm, t in times.items()}
    t6, t12 = med[a0]['6'], med[a0]['12']
    res = {}
    for arm in arms:
        lam = (med[arm]['9'] - t6) / (t12 - t6)
        res[arm] = dict(ms={M: round(1000 * v, 3) for M, v in med[arm].items()}, m9_path=m9_path(arm),
                        per_round_ms={M: [round(1000 * x, 3) for x in v] for M, v in times[arm].items()},
                        lam=lam, lam_valid=bool(t6 < med[arm]['9'] < t12),
                        lam_own=(med[arm]['9'] - med[arm]['6']) / (med[arm]['12'] - med[arm]['6']))
        print(arm[-24:], res[arm]['ms'], 'lambda vs A0', round(lam, 4), 'valid', res[arm]['lam_valid'], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(batch=list(tokens.shape), iters=a.iters, rounds=a.rounds, a0=a0,
                                     regime='bf16 autocast, fused sdpa, inference_mode', arms=res), indent=1) + '\n')


if __name__ == '__main__':
    main()
