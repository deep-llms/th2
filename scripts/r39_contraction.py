"""R39 step 0 (council R39 brief: why do all DOT runs saturate at R2-R4?): eval-only loop dynamics of one checkpoint.

For R_max loops (model.eval_mode steps = R_max) on held-out rows, at every loop t (the model's own _recur call):
  delta_t   ||s_t - s_{t-1}|| / ||s_{t-1}||                 (how much the state still moves; per token, then mean)
  lip_t     ||F(s + u) - F(s)|| / ||u|| for a random u with ||u|| = eps ||s|| per token (local gain of the loop map
            along a random direction; < 1 = contraction). The perturbed call runs the same loop with the pass counters
            restored (sph1 pass-1 sphere, DC-DOT phase counter), so it is the same map as the unperturbed call.
  cos_t     cosine of consecutive updates (s_t - s_{t-1}, s_{t-1} - s_{t-2}): oscillation (< 0) or drift (> 0)
and from separate runs at R = 1 .. R_max: the mean KL(p_R || p_{R+1}) of the next-token distributions and the NLL.
Outputs: OUT/r39_contraction.json.

  python -u scripts/r39_contraction.py --run RUN_DIR --arm ARM --rows R37_DATA --out OUT [--rmax 8] [--n 32]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    a = argparse.ArgumentParser()
    for k in ('--run', '--rows', '--out'):
        a.add_argument(k, type=Path, required=True)
    a.add_argument('--arm', required=True)
    a.add_argument('--rmax', type=int, default=8)
    a.add_argument('--n', type=int, default=32, help='rows per source')
    a.add_argument('--eps', type=float, default=1e-2)
    a.add_argument('--sources', nargs='+', default=['edu', 'opc'])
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
    path, prefix = native_path(args.arm), int(model.c.prefix)
    orig = model._recur
    rec, on = [], {'v': False}
    gen = torch.Generator(device=args.device).manual_seed(39)

    def wrap(s, e, pos, segments, a_=None, *rest, **kw):
        ls = getattr(model, '_link_state', None)  # R39 / R40 links keep per-forward state (pass count, memory, momentum)
        pre = dict(ls) if ls is not None else None
        out = orig(s, e, pos, segments, a_, *rest, **kw)
        if on['v']:
            post = dict(ls) if ls is not None else None
            if ls is not None:
                ls.clear()
                ls.update(pre)
            sf = s.float()
            u = torch.randn(s.shape, generator=gen, device=s.device)
            u = u / u.norm(dim=-1, keepdim=True) * sf.norm(dim=-1, keepdim=True) * args.eps
            p12 = getattr(model, '_p12_t', None)
            dcs = getattr(model, '_dc_state', None)
            if p12 is not None:
                model._p12_t = p12 - 1
            if dcs is not None:
                dcs['t'] -= 1
            out2 = orig((sf + u).to(s.dtype), e, pos, segments, a_, *rest, **kw)
            if p12 is not None:
                model._p12_t = p12
            if ls is not None:
                ls.clear()
                ls.update(post)
            rec.append(dict(s=sf, out=out.float(), lip=((out2.float() - out.float()).norm(dim=-1) / u.norm(dim=-1))))
        return out
    model._recur = wrap
    res = {}
    with torch.no_grad(), measurement_runtime(args.device), anchor_runtime(args.device):
        for src in args.sources:
            pr = PackedRows(args.rows/f'{src}_test')
            X = torch.as_tensor(np.array(pr.ids[:args.n], dtype=np.int64), device=args.device)
            # loop dynamics at R_max
            stats = {k: [[] for _ in range(args.rmax)] for k in ('delta', 'lip', 'cos')}
            for i in range(0, len(X), 8):
                rec.clear()
                on['v'] = True
                model.eval_mode = dict(steps=int(args.rmax))
                try:
                    model.hidden(X[i:i + 8], path)
                finally:
                    on['v'] = False
                    model.eval_mode = {}
                if len(rec) != args.rmax:
                    raise ValueError(f'{len(rec)} loop calls captured, expected {args.rmax}')
                prev_upd = None
                for t, r in enumerate(rec):
                    s, o = r['s'][:, prefix:], r['out'][:, prefix:]
                    upd = o - s
                    stats['delta'][t].append(float((upd.norm(dim=-1) / s.norm(dim=-1).clamp_min(1e-6)).mean()))
                    stats['lip'][t].append(float(r['lip'][:, prefix:].mean()))
                    if prev_upd is not None:
                        stats['cos'][t].append(float(F.cosine_similarity(upd, prev_upd, dim=-1).mean()))
                    prev_upd = upd
            out = {k: [float(np.mean(v)) if v else None for v in vs] for k, vs in stats.items()}
            # prediction dynamics across R
            logps, nll = [], []
            for R in range(1, args.rmax + 1):
                model.eval_mode = dict(steps=R)
                try:
                    lp_all, nl = [], []
                    for i in range(0, len(X), 8):
                        x = X[i:i + 8]
                        h = model.readout_hidden(model.hidden(x, path))[:, prefix - 1:-1]
                        lp = torch.log_softmax(F.linear(h, model.embed.weight).float(), -1)
                        nl.append(float(-lp.gather(-1, x[:, prefix:, None]).mean()))
                        lp_all.append(lp.to(torch.bfloat16).cpu())
                finally:
                    model.eval_mode = {}
                logps.append(torch.cat(lp_all))
                nll.append(float(np.mean(nl)))
            kl = []
            for R in range(args.rmax - 1):
                p, q = logps[R].float(), logps[R + 1].float()
                kl.append(float((q.exp() * (q - p)).sum(-1).mean()))  # KL(p_{R+1} || p_R)
            out.update(nll=nll, kl_next=kl)
            res[src] = out
            print(src, json.dumps({k: [None if v is None else round(v, 4) for v in vs] for k, vs in out.items()}), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'r39_contraction.json').write_text(json.dumps(dict(arm=args.arm, run=str(args.run), rmax=args.rmax,
                                                                 eps=args.eps, res=res), indent=1) + '\n')


if __name__ == '__main__':
    main()
