"""L226 diagnostic (13 Dec): why the trajectory readout (traj_out) is ~+0.03 worse at r = 1. CPU only, no writes.

For a finished traj checkpoint, on a few measurement rows and at each depth r:
  - NLL with the learned trajectory readout, and with the base T_out forced (norm_out(s_r + a_1), traj switched off)
    on the same trained weights: if forcing the base readout is much worse, the learned mixing is in use; if both are
    equally bad, the trained core / coda themselves got worse;
  - the learned mixing weights: mean w over tokens and head groups for the anchor and each state, and the share of
    (token, group) cells where the anchor takes > 0.9 or < 0.1; the learned delta / gamma.
  python -I scripts/traj_weight_probe.py --base <run dir> --seed 4 --arm <arm> --rows <rows dir> [--n 8] [--steps 1 2 4]
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--arm', required=True)
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--n', type=int, default=8)
    p.add_argument('--steps', type=int, nargs='+', default=[1, 2, 4])
    a = p.parse_args()
    torch.set_num_threads(4)
    from efficient_llm.warm_order.loop_screen import config_for, make_model, native_path
    from scripts.local_screen import load as load_rows
    state = torch.load(a.base / f's{a.seed}' / a.arm / 'terminal.pt', map_location='cpu', weights_only=False)
    if state['arm'] != a.arm:
        raise ValueError('checkpoint identity mismatch')
    model = make_model(config_for(a.arm), a.arm)
    model.load_state_dict(state['model'])
    model.eval()
    rows, ids, _ = load_rows(a.rows)
    x = rows.batch(ids['measurement'][:a.n], 'cpu')
    path = native_path(a.arm)
    delta, gamma = model.traj_bias.detach().float()
    out = dict(arm=a.arm, seed=a.seed, rows=a.n, delta=[round(float(v), 3) for v in delta],
               gamma=[round(float(v), 3) for v in gamma], wq_norm=float(model.traj_wq.detach().norm()),
               q0_norm=float(model.traj_q0.detach().norm()), depths={})
    seen = {}
    orig = model._traj_mix

    def spy(states, e, anchors=None):
        """Recompute the weights exactly as _traj_mix does and keep them."""
        h = orig(states, e, anchors)
        import math
        i = len(model.translators) - 1
        u = model.translators[i].anchor(e) if anchors is None else anchors[i]
        G, dg = model.traj_wq.shape[0], model.traj_wq.shape[1]
        B, T, d = u.shape
        R = len(states)
        V = torch.stack([u, *states], 2).float().view(B, T, R + 1, G, dg)
        k = V * torch.rsqrt(V.pow(2).mean(-1, keepdim=True) + 1e-6)
        ne = model.translators[i].norm_e(e).float().view(B, T, G, dg)
        q = model.traj_q0.float() + torch.einsum('btgc,gdc->btgd', torch.cat([ne, k[:, :, -1]], -1), model.traj_wq.float())
        logits = torch.einsum('btgd,btrgd->btrg', q, k) / math.sqrt(dg)
        dl, gm = model.traj_bias.float()
        t = torch.arange(1, R + 1, dtype=torch.float32)
        prior = gm.unsqueeze(0) * ((t - R) / R).unsqueeze(-1)
        bias = torch.cat([(dl + torch.logsumexp(prior, 0)).unsqueeze(0), prior], 0)
        seen['w'] = torch.softmax(logits + bias, dim=2)
        seen['norms'] = V.pow(2).mean(-1).sqrt().mean((0, 1, 3))  # RMS of anchor and each state
        return h

    model._traj_mix = spy
    with torch.no_grad():
        for r in a.steps:
            model.eval_mode = dict(steps=r)
            nll_traj = float(model.token_losses(x, path).float().mean())
            w = seen['w']  # (B, T, R + 1, G)
            wq = model.traj_wq
            model.traj_wq = None  # base T_out on the same trained weights
            nll_base = float(model.token_losses(x, path).float().mean())
            model.traj_wq = wq
            out['depths'][r] = dict(
                nll_traj=round(nll_traj, 4), nll_base_tout=round(nll_base, 4),
                mean_w=[round(float(v), 3) for v in w.mean((0, 1, 3))],
                anchor_gt_0p9=round(float((w[:, :, 0] > .9).float().mean()), 3),
                anchor_lt_0p1=round(float((w[:, :, 0] < .1).float().mean()), 3),
                rms=[round(float(v), 3) for v in seen['norms']])
            print(json.dumps({r: out['depths'][r]}), flush=True)
    print('TRAJ_PROBE ' + json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
