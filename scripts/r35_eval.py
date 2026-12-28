"""R35 lookup-table evaluation (temp/council/R35/08_claude_final.md) of one checkpoint at R in --depths.

Sets (efficient_llm/warm_order/r35_tables.py):
  cal_quad    calibration quads (set 878), k = 1..16      -> picks R* (Q_M mean of s4 / s5) in {8, 12, 16}
  cal_single  train-form tables (set 878), k = 1..8, one query per row -> gate (a): >= 80% at every k 1-6 at R6
  test_quad   locked test quads (set 883), k = 1..16
  test_t2     the same graphs written as sentences (set 883, 'natural'), k = 1..16 (transfer, reported only)
For each (set, R, k): top-1 over the vocabulary at the ' :' token, per row; a quad is right when all four rows are.
Rows are cut after the answer (causal model: the prediction at the ' :' token does not see later tokens).
Outputs: OUT/r35_eval.json (accuracies) and OUT/r35_eval.npz (per-row correctness, for paired bootstraps).

  python -u scripts/r35_eval.py --run RUN_DIR --arm ARM --out OUT [--depths 1 2 4 6 8 12 16]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SETS = dict(cal_quad=(878, 'quad', 'arrow', range(1, 17), 64), cal_single=(878, 'single', 'arrow', range(1, 9), 128),
            test_quad=(883, 'quad', 'arrow', range(1, 17), 128), test_t2=(883, 'quad', 'natural', range(1, 17), 64))


@torch.no_grad()
def predict(model, path, X, pos, device, bs=64):
    out = []
    for i in range(0, len(X), bs):
        x, p = X[i:i + bs], pos[i:i + bs]
        L = int(p.max()) + 1
        xt = torch.as_tensor(x[:, :L], device=device)
        h = model.readout_hidden(model.hidden(xt, path))
        hp = h[torch.arange(len(x), device=device), torch.as_tensor(p, device=device)]
        out.append(F.linear(hp, model.embed.weight).float().argmax(-1).cpu().numpy())
    return np.concatenate(out)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--run', type=Path, required=True)
    a.add_argument('--arm', required=True)
    a.add_argument('--out', type=Path, required=True)
    a.add_argument('--depths', type=int, nargs='+', default=[1, 2, 4, 6, 8, 12, 16])
    a.add_argument('--device', default='cuda')
    a.add_argument('--scale', type=float, default=1., help='smoke only: scale the number of tables per k')
    args = a.parse_args()
    from efficient_llm.warm_order import r35_tables as rt
    from efficient_llm.warm_order.adaptation_runtime import measurement_runtime
    from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
    from efficient_llm.warm_order.loop_screen import SPECS, config_for, make_model, native_path
    state = torch.load(args.run/'terminal.pt', map_location='cpu', weights_only=False)
    if state.get('arm') != args.arm:
        raise ValueError(f"checkpoint arm {state.get('arm')} != {args.arm}")
    model = make_model(config_for(args.arm), args.arm)
    model.load_state_dict(state['model'])
    model = model.to(args.device).eval()
    model.passes = SPECS[args.arm].get('passes', 3)
    path = native_path(args.arm)
    voc = rt.vocab()
    data = {}
    for name, (seed, kind, fmt, ks, n) in SETS.items():
        n = max(2, int(round(n * args.scale)))
        for k in ks:
            if kind == 'quad':
                X, pos, ans = rt.quad_rows(seed, k, n, voc, fmt=fmt)
                data[name, k] = (X.reshape(-1, rt.ROW), pos.reshape(-1), ans.reshape(-1), 4)
            else:
                X, pos, ans = rt.single_rows(seed, k, n, voc)
                data[name, k] = (X, pos, ans, 1)
    res, bits = {}, {}
    try:
        with measurement_runtime(args.device), anchor_runtime(args.device):
            for R in args.depths:
                model.eval_mode = dict(steps=int(R))
                for (name, k), (X, pos, ans, w) in data.items():
                    ok = predict(model, path, X, pos, args.device) == ans
                    bits[f'{name}_r{R}_k{k}'] = ok.reshape(-1, w)
                    rec = res.setdefault(name, {}).setdefault(str(R), {})
                    rec[str(k)] = dict(acc=float(ok.mean()), quad=float(ok.reshape(-1, w).all(1).mean()) if w == 4 else None)
                q = {nm: np.mean([res[nm][str(R)][str(k)]['quad'] for k in range(9, 17)]) for nm in res if nm.endswith('quad') or nm == 'test_t2'}
                print(f'R{R}: ' + ' '.join(f'{nm} Q9-16 {100 * v:.1f}' for nm, v in q.items()) + ' | cal_single k1-6 min '
                      f'{100 * min(res["cal_single"][str(R)][str(k)]["acc"] for k in range(1, 7)):.1f}', flush=True)
    finally:
        model.eval_mode = {}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'r35_eval.json').write_text(json.dumps(dict(arm=args.arm, run=str(args.run), depths=args.depths, res=res), indent=1) + '\n')
    np.savez_compressed(args.out/'r35_eval.npz', **bits)


if __name__ == '__main__':
    main()
