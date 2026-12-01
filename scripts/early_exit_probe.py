"""Per-token early exit, post hoc (user, 30 Nov: idea 1). For a trained recurrent model (DOT or Huginn), score the
calibration rows at every depth r = 1..R, keeping per scored token the NLL at r and the KL between the predictions at
r and r - 1 (Huginn's own exit criterion: stop once the prediction stops changing). Then simulate exits: a token
stops at the first r >= 2 with KL < tau (else at R) and is scored there. Prints NLL against the mean depth for the
fixed-depth curve and for each tau. Eval only; the same code path for DOT and Huginn (hidden at eval_mode steps=r).
L102 (user, 30 Nov: the gain must come at inference): the KL check runs the coda and the head at every recurrence,
about 6 blocks at d768. For DOT models the probe also records the cheap criterion that needs no head: the relative
change of the recurrent state entering the ending, ||s_r - s_{r-1}|| / ||s_r|| < tau_s ('state_exit').

  python scripts/early_exit_probe.py --run <run dir with terminal.pt> --max_depth 16
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--rows', type=Path, default=Path('/disk/thuat/dot_data_20261126/local_rows'))
    p.add_argument('--n_rows', type=int, default=64, help='calibration rows scored (of 256)')
    p.add_argument('--max_depth', type=int, default=16)
    p.add_argument('--taus', nargs='+', type=float, default=[1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4])
    p.add_argument('--state_taus', nargs='+', type=float, default=[.3, .2, .15, .1, .07, .05, .03, .02, .01])
    a = p.parse_args()
    from scripts.anchor_long_study import measurement_runtime, anchor_runtime
    from scripts.local_screen import load
    from efficient_llm.warm_order.loop_screen import config_for, make_model, native_path
    arm = a.run.name
    rows, ids, _ = load(a.rows)
    model = make_model(config_for(arm), arm)
    model.load_state_dict(torch.load(a.run/'terminal.pt', map_location='cpu', weights_only=False)['model'])
    model = model.cuda().eval()
    path, pre = native_path(arm), model.c.prefix
    weight = model.output_weight() if hasattr(model, 'output_weight') else model.embed.weight
    cal = ids['calibration'][:a.n_rows]
    R = a.max_depth
    captured = {}
    if hasattr(model, '_out'):  # DOT: record the state entering the ending (no effect on the output)
        original_out = model._out

        def _out(s, *args, **kwargs):
            captured['s'] = s
            return original_out(s, *args, **kwargs)
        model._out = _out
    nll, kl, dst = [], [], []  # per batch: (R, tokens)
    with torch.no_grad(), measurement_runtime('cuda'), anchor_runtime('cuda'):
        for start in range(0, len(cal), 4):
            x = rows.batch(cal[start:start + 4], 'cuda')
            y = x[:, pre:].reshape(-1)
            prev, prev_s, n_b, k_b, d_b = None, None, [], [], []
            for r in range(1, R + 1):
                model.eval_mode = dict(steps=r)
                captured.clear()
                h = model.readout_hidden(model.hidden(x, path))[:, pre - 1:-1].reshape(-1, weight.shape[1])
                if 's' in captured:
                    st = captured['s'][:, pre - 1:-1].reshape(-1, captured['s'].shape[-1]).float()
                    d_b.append(torch.full((len(st),), float('nan'), device=st.device) if prev_s is None
                               else (st - prev_s).norm(dim=-1) / st.norm(dim=-1).clamp_min(1e-6))
                    prev_s = st
                logp = F.log_softmax(F.linear(h, weight).float(), -1)
                n_b.append(-logp.gather(1, y[:, None])[:, 0])
                if start == 0 and r in (1, R):  # this path must reproduce the model's own token losses
                    ref = model.token_losses(x, path).float().reshape(-1)
                    if not torch.allclose(ref, n_b[-1], atol=2e-3, rtol=1e-3):
                        raise ValueError(f'probe NLL differs from token_losses at r={r}')
                k_b.append(torch.full_like(n_b[-1], float('nan')) if prev is None
                           else (logp.exp() * (logp - prev)).sum(-1))
                prev = logp
            model.eval_mode = {}
            nll.append(torch.stack(n_b).cpu().numpy())
            kl.append(torch.stack(k_b).cpu().numpy())
            if d_b:
                dst.append(torch.stack(d_b).cpu().numpy())
    nll, kl = np.concatenate(nll, 1), np.concatenate(kl, 1)  # (R, N)
    out = dict(arm=arm, run=str(a.run), tokens=int(nll.shape[1]), max_depth=R,
               fixed={f'r{r}': round(float(nll[r - 1].mean()), 4) for r in range(1, R + 1)})
    exits = {}
    for tau in a.taus:
        stop = np.full(nll.shape[1], R)
        for r in range(R, 1, -1):  # the first r >= 2 with KL < tau
            stop = np.where(kl[r - 1] < tau, r, stop)
        exits[str(tau)] = dict(mean_depth=round(float(stop.mean()), 3),
                               nll=round(float(nll[stop - 1, np.arange(nll.shape[1])].mean()), 4),
                               p90_depth=float(np.percentile(stop, 90)))
    out['exit'] = exits
    if dst:
        dst = np.concatenate(dst, 1)
        state_exits = {}
        for tau in a.state_taus:
            stop = np.full(nll.shape[1], R)
            for r in range(R, 1, -1):
                stop = np.where(dst[r - 1] < tau, r, stop)
            state_exits[str(tau)] = dict(mean_depth=round(float(stop.mean()), 3),
                                         nll=round(float(nll[stop - 1, np.arange(nll.shape[1])].mean()), 4),
                                         p90_depth=float(np.percentile(stop, 90)))
        out['state_exit'] = state_exits
        out['state_change_median'] = {f'r{r}': round(float(np.median(dst[r - 1])), 4) for r in range(2, R + 1)}
    print(json.dumps(out))
    (a.run/'early_exit_probe.json').write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
