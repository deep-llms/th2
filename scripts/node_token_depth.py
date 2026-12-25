"""Per-token depth effect on DCLM rows (council R09, Codex's cheap check before changing the test bed; evaluation only).

For a finished fit, on the measurement rows: per-token NLL and top-1 prediction at R in --steps. For d = L_8 - L_32 per
token it reports E[d+] (tokens that gain from more loops), E[(-d)+] (tokens that lose), the top-1 change rate between R8
and R32, and the same split by a context group fixed BEFORE the answer: whether the 4-gram ending at the current input
token already occurred earlier in the row (a copy-able context) or not. Saves the compact arrays for later analysis.

  python scripts/node_token_depth.py --rows DIR --run RUN --arm ARM --seed 4 --output DIR [--steps 4 8 16 32] --device cuda
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def repeat_flags(x):
    """x (B, L) int: flag[b, t] = the 4-gram x[b, t-3..t] occurred ending at some earlier position (< t)."""
    import numpy as np
    B, L = x.shape
    out = np.zeros((B, L), dtype=bool)
    for b in range(B):
        seen = set()
        row = x[b].tolist()
        for t in range(3, L):
            g = tuple(row[t - 3:t + 1])
            out[b, t] = g in seen
            seen.add(g)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--arm', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--steps', type=int, nargs='+', default=[4, 8, 16, 32])
    p.add_argument('--set', default='measurement', choices=('calibration', 'measurement'))
    p.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    import numpy as np
    import torch
    from torch.nn import functional as F
    import scripts.loop_screen_study as loop
    from efficient_llm.warm_order.loop_screen import config_for, native_path
    from scripts.anchor_long_study import anchor_runtime, measurement_runtime
    from scripts.local_screen import load
    rows, ids, _ = load(Path(a.rows))
    model = loop.build(config_for(a.arm), a.arm, a.device, a.seed)
    state = torch.load(Path(a.run) / 'terminal.pt', map_location=a.device, weights_only=False)
    if state.get('arm') not in (None, a.arm) or state.get('seed') not in (None, a.seed):
        raise SystemExit(f"checkpoint is {state.get('arm')} seed {state.get('seed')}")
    model.load_state_dict(state['model'])
    del state
    model.eval()
    path = native_path(a.arm)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    sel = ids[a.set][:a.limit] if a.limit else ids[a.set]
    prefix = model.c.prefix
    nll, top1, tokens = {}, {}, []
    for R in a.steps:
        t0 = time.time()
        model.eval_mode = dict(steps=int(R))
        ls, ps = [], []
        with torch.inference_mode(), measurement_runtime(a.device), anchor_runtime(a.device):
            for start in range(0, len(sel), a.batch):
                x = rows.batch(sel[start:start + a.batch], a.device)
                h = model.readout_hidden(model.hidden(x, path))[:, prefix - 1:-1]
                logits = F.linear(h, model.embed.weight).float()
                y = x[:, prefix:]
                ls.append(F.cross_entropy(logits.transpose(1, 2), y, reduction='none').cpu().numpy())
                ps.append(logits.argmax(-1).to(torch.int32).cpu().numpy())
                if R == a.steps[0]:
                    tokens.append(x.to(torch.int32).cpu().numpy())
        model.eval_mode = {}
        nll[R], top1[R] = np.concatenate(ls), np.concatenate(ps)
        if not np.isfinite(nll[R]).all():
            raise ValueError('nonfinite token losses')
        print('R%d mean NLL %.4f (%.0fs)' % (R, nll[R].astype(np.float64).mean(), time.time() - t0), flush=True)
    x = np.concatenate(tokens)
    rep = repeat_flags(x)[:, prefix - 1:-1]  # the flag of the INPUT token at each scored position (known before y)
    y = x[:, prefix:]
    np.savez_compressed(out / 'token_depth.npz', tokens=x, repeat=rep,
                        **{f'nll_r{R}': nll[R].astype(np.float16) for R in a.steps},
                        **{f'top1_r{R}': top1[R] for R in a.steps})
    summary = dict(arm=a.arm, seed=a.seed, set=a.set, rows=int(x.shape[0]), scored_tokens=int(y.size),
                   repeat_share=float(rep.mean()), mean_nll={str(R): float(nll[R].astype(np.float64).mean()) for R in a.steps})
    pairs = [(lo, hi) for lo, hi in ((8, 32), (4, 8), (8, 16), (16, 32)) if lo in nll and hi in nll]
    for lo, hi in pairs:
        d = nll[lo].astype(np.float64) - nll[hi].astype(np.float64)  # > 0: more loops help this token
        flip = top1[lo] != top1[hi]
        corr_lo, corr_hi = top1[lo] == y, top1[hi] == y
        block = {}
        for name, m in (('all', np.ones_like(rep)), ('repeat', rep), ('no_repeat', ~rep)):
            dm = d[m]
            # per-row means for a row-paired spread (rows are the independent units)
            row_mean = np.array([d[b][m[b]].mean() if m[b].any() else np.nan for b in range(d.shape[0])])
            row_mean = row_mean[np.isfinite(row_mean)]
            block[name] = dict(share=float(m.mean()), mean_d=float(dm.mean()), gain=float(np.clip(dm, 0, None).mean()),
                               loss=float(np.clip(-dm, 0, None).mean()), share_gain_gt_0p1=float((dm > .1).mean()),
                               share_loss_gt_0p1=float((dm < -.1).mean()), top1_change=float(flip[m].mean()),
                               fixed=float((~corr_lo[m] & corr_hi[m]).mean()), broken=float((corr_lo[m] & ~corr_hi[m]).mean()),
                               row_mean_se=float(row_mean.std(ddof=1) / np.sqrt(len(row_mean))) if len(row_mean) > 1 else None)
        summary[f'r{lo}_vs_r{hi}'] = block
    (out / 'token_depth.json').write_text(json.dumps(summary, indent=1) + '\n')
    print('TOKEN_DEPTH', json.dumps({k: (v if not isinstance(v, dict) or 'all' not in v else
                                         {g: {kk: round(vv, 5) for kk, vv in v[g].items() if vv is not None}
                                          for g in v}) for k, v in summary.items()}), flush=True)
    print('TOKEN_DEPTH_DONE', flush=True)


if __name__ == '__main__':
    main()
