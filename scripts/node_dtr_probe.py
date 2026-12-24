"""DTR check (25 Dec; agreed check (c), Codex's Directional Trust Region): at beta = 0, the gradient of the 32-loop loss
with respect to a per-token beta_i in  x_t = s_t - beta_i [<q_i, s_t - s_8>]_+ q_i  (t >= 9, q = (s_8 - s_4) / ||.||),
and whether a gate beta_i = relu(w . [n(s_8); n(e)]) fitted on some rows predicts a loss DECREASE on held-out rows.

The forward is the plain fit unchanged (beta = 0); only beta carries a gradient (weights frozen). Saves per scored token
g_i = dL/dbeta_i (L = the summed 32-loop token loss of the batch) and the features [n(s_8); n(e)] (float16), then fits a
ridge regression of -g on the features (fit rows), and reports on the held-out rows: corr(pred, -g), the first-order
loss change of the fitted gate sum_i relu(pred_i) * g_i (scaled to a mean |beta| of 0.1), against uniform beta = 0.1.
  python scripts/node_dtr_probe.py --rows ROWS --run RUN --arm ARM --seed S --fit 64 --hold 64 --device cuda --output OUT
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rows', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--arm', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--depth', type=int, default=32)
    p.add_argument('--fit', type=int, default=64)
    p.add_argument('--hold', type=int, default=64)
    p.add_argument('--ridge', type=float, default=10.)
    p.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    p.add_argument('--output', required=True)
    a = p.parse_args()
    import numpy as np
    import torch
    import torch.nn.functional as F
    import scripts.loop_screen_study as loop
    from efficient_llm.warm_order.loop_screen import config_for, native_path
    from scripts.anchor_long_study import anchor_runtime, measurement_runtime
    from scripts.local_screen import load
    rows, ids, _ = load(Path(a.rows))
    meas = ids['measurement'][:a.fit + a.hold]
    model = loop.build(config_for(a.arm), a.arm, a.device, a.seed)
    state = torch.load(Path(a.run) / 'terminal.pt', map_location=a.device, weights_only=False)
    if state.get('arm') not in (None, a.arm) or state.get('seed') not in (None, a.seed):
        raise SystemExit(f"checkpoint is {state.get('arm')} seed {state.get('seed')}")
    model.load_state_dict(state['model'])
    del state
    for q_ in model.parameters():
        q_.requires_grad_(False)
    path = native_path(a.arm)
    pre = model.c.prefix
    orig = model._recur
    box = {}

    def wrapped(s, e, pos, segments, a_=None, *args, **kw):
        box['t'] += 1
        t = box['t']  # this pass maps x_(t-1) to s_t
        if t - 1 >= 9:
            q, s8, beta = box['q'], box['s8'], box['beta']
            d = ((s.float() - s8) * q).sum(-1, keepdim=True).clamp_min(0)
            s = (s.float() - beta * d * q).to(s.dtype)
        out = orig(s, e, pos, segments, a_, *args, **kw)
        if t == 4:
            box['s4'] = out.detach().float()
        if t == 8:
            box['s8'] = out.detach().float()
            diff = box['s8'] - box['s4']
            box['q'] = diff / diff.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            box['e'] = e.detach().float()
        return out

    model._recur = wrapped
    model.train()  # the training path keeps every pass on the graph (train_steps = (0, depth)); weights are frozen
    G, X, L = [], [], []
    with measurement_runtime(a.device), anchor_runtime(a.device):
        for start in range(0, len(meas), 4):
            x = rows.batch(meas[start:start + 4], a.device)
            B, T = x.shape
            beta = torch.zeros(B, T, 1, device=a.device, requires_grad=True)
            box.clear()
            box.update(t=0, beta=beta)
            model.train_steps = (0, a.depth)
            with torch.enable_grad():
                tl = model.token_losses(x, path).float()
                tl.sum().backward()
            model.train_steps = None
            g = beta.grad[:, pre - 1:-1, 0]
            feat = torch.cat([F.rms_norm(box['s8'], (box['s8'].shape[-1],)), F.rms_norm(box['e'], (box['e'].shape[-1],))], -1)[:, pre - 1:-1]
            G.append(g.cpu().numpy())
            X.append(feat.half().cpu().numpy())
            L.append(tl.detach().cpu().numpy())
    G, X, L = np.concatenate(G), np.concatenate(X).astype(np.float32), np.concatenate(L)
    nf = a.fit
    gf, gh = G[:nf].reshape(-1), G[nf:].reshape(-1)
    Xf, Xh = X[:nf].reshape(-1, X.shape[-1]), X[nf:].reshape(-1, X.shape[-1])
    yf = -gf  # > 0: a positive beta lowers the loss
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
    Zf, Zh = (Xf - mu) / sd, (Xh - mu) / sd
    w = np.linalg.solve(Zf.T @ Zf + a.ridge * len(Zf) * np.eye(Zf.shape[1]), Zf.T @ (yf - yf.mean()))
    pred_h = Zh @ w + yf.mean()
    corr = float(np.corrcoef(pred_h, -gh)[0, 1])
    gate = np.maximum(pred_h, 0)
    gate = gate * (0.1 / max(gate.mean(), 1e-12)) if gate.mean() > 0 else gate
    per_tok = lambda v: float(v / gh.size)
    out = dict(arm=a.arm, seed=a.seed, depth=a.depth, fit_rows=nf, hold_rows=len(meas) - nf, ridge=a.ridge,
               mean_L=float(L.mean()), share_neg_grad_fit=float((gf < 0).mean()), share_neg_grad_hold=float((gh < 0).mean()),
               mean_grad_hold=float(gh.mean()),
               dL_uniform_beta01_per_token=per_tok(0.1 * gh.sum()),
               dL_gate_mean01_per_token=per_tok((gate * gh).sum()),
               dL_oracle_mean01_per_token=per_tok((np.maximum(-gh, 0) / max(np.maximum(-gh, 0).mean(), 1e-12) * 0.1 * gh).sum()),
               corr_pred_vs_neg_grad_hold=corr, gate_active_share=float((pred_h > 0).mean()))
    Path(a.output).write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)
    print('DTR_PROBE_DONE', flush=True)


if __name__ == '__main__':
    main()
