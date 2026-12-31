"""R50 A2 (council R50, Codex 01 / 04): does the DRA gate's reaction to the state add contraction? Eval only.

At pass T (default 4) of an R = T forward, with the history (state of the earlier passes) fixed, a random per-token
perturbation delta (||delta|| = eps ||s|| per token) is added to the pass input s and the pass is run three times:
clean (s), recomputed gate (s + delta, the gate recomputed from s + delta) and held gate (s + delta, the clean pass's gate
for every token). lip_recompute / lip_hold = mean over tokens of ||out(s + delta) - out(s)|| / ||delta||. With delta = 0 the
held run must equal the clean one (checked). Also logs rms(a0), rms(g * a0) and rms(s) at pass T.
Gate (registered): lip_hold - lip_recompute >= 0.01 on both seeds, same sign on OPC and FineMath -> the gate's feedback
adds contraction; otherwise drop that reading.

  python -u scripts/dra_hold_g.py --run RUN_DIR --arm ARM --rows R41_DATA --out OUT.json [--T 4 --n 32 --eps 0.01]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    a = argparse.ArgumentParser()
    for k in ('--run', '--rows', '--out'):
        a.add_argument(k, type=Path, required=True)
    a.add_argument('--arm', required=True)
    a.add_argument('--T', type=int, default=4)
    a.add_argument('--n', type=int, default=32)
    a.add_argument('--eps', type=float, default=0.01)
    a.add_argument('--sources', nargs='+', default=['opc', 'finemath'])
    a.add_argument('--device', default='cuda')
    args = a.parse_args()
    from efficient_llm.warm_order.adaptation_runtime import measurement_runtime
    from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
    from efficient_llm.warm_order.loop_screen import SPECS, config_for, make_model, native_path
    from efficient_llm.warm_order.r37_data import PackedRows
    state = torch.load(args.run/'terminal.pt', map_location='cpu', weights_only=False)
    if state.get('arm') != args.arm:
        raise ValueError(f"checkpoint arm {state.get('arm')} != {args.arm}")
    model = make_model(config_for(args.arm), args.arm)
    model.load_state_dict(state['model'])
    model = model.to(args.device).eval()
    model.passes = SPECS[args.arm].get('passes', 3)
    if getattr(model, 'dra_kind', None) is None:
        raise ValueError('not a DRA arm')
    path, prefix, T = native_path(args.arm), int(model.c.prefix), args.T
    rec, gen = model._recur, torch.Generator(device=args.device).manual_seed(50)
    acc = []

    def wrap(s, e, pos, segments, a_=None, *rest, **kw):
        st = model._link_state
        if st['t'] + 1 != T:
            return rec(s, e, pos, segments, a_, *rest, **kw)
        pre = dict(st)
        model._dra_record = []
        out = rec(s, e, pos, segments, a_, *rest, **kw)
        g = model._dra_record[-1]['g']
        model._dra_record = None
        post = dict(st)
        sf = s.float()
        u = torch.randn(s.shape, generator=gen, device=s.device)
        u = u / u.norm(dim=-1, keepdim=True) * sf.norm(dim=-1, keepdim=True) * args.eps
        outs = {}
        for name, x, hold in (('zero_hold', s, {T: g}), ('recompute', (sf + u).to(s.dtype), None),
                              ('hold', (sf + u).to(s.dtype), {T: g})):
            st.clear()
            st.update(pre)
            model._dra_hold = hold
            try:
                outs[name] = rec(x, e, pos, segments, a_, *rest, **kw).float()
            finally:
                model._dra_hold = None
        st.clear()
        st.update(post)
        P = slice(prefix, None)
        o, un = out.float()[:, P], u[:, P].norm(dim=-1)
        a0 = a_[0].float()[:, P]
        gg = g.float().expand(*a_[0].shape[:-1], -1)[:, P] if g.shape[-1] > 1 else g.float()[:, P]
        acc.append(dict(
            zero_hold_maxdiff=float((outs['zero_hold'][:, P] - o).abs().max()),
            lip_recompute=float(((outs['recompute'][:, P] - o).norm(dim=-1) / un).mean()),
            lip_hold=float(((outs['hold'][:, P] - o).norm(dim=-1) / un).mean()),
            rms_a0=float(a0.square().mean(-1).sqrt().mean()),
            rms_ga0=float((gg * a0).square().mean(-1).sqrt().mean()),
            rms_s=float(sf[:, P].square().mean(-1).sqrt().mean()),
            gate_mean=float(g.float().mean())))
        return out
    model._recur = wrap
    res = dict(arm=args.arm, T=T, eps=args.eps, sources={})
    with torch.no_grad(), measurement_runtime(args.device), anchor_runtime(args.device):
        model.eval_mode = dict(steps=T)
        for src in args.sources:
            pr = PackedRows(args.rows/f'{src}_test')
            X = torch.as_tensor(np.array(pr.ids[:args.n], dtype=np.int64), device=args.device)
            acc.clear()
            for i in range(0, len(X), 8):
                model.hidden(X[i:i + 8], path)
            r = {k: float(np.mean([d[k] for d in acc])) for k in acc[0]}
            r['zero_hold_maxdiff'] = max(d['zero_hold_maxdiff'] for d in acc)
            r['hold_minus_recompute'] = r['lip_hold'] - r['lip_recompute']
            res['sources'][src] = r
            print(src, json.dumps({k: round(v, 5) for k, v in r.items()}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
