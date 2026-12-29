"""R44 diagnostic (user 30 Dec: "the last core block's FFN feeds T_in of the next loop - should one FFN go?"): where inside
one loop does a perturbation of the state shrink? Eval only.

At every loop t (the model's own _recur call, R_max loops), a random perturbation u with ||u|| = eps ||s|| per token is added
to the loop input s, and the same loop is run twice (pass counters restored, as scripts/r39_contraction.py). The relative
perturbation rel_k = ||h'_k - h_k|| / ||h_k|| (per token, then mean over tokens after the prefix) is recorded at:
  in      the loop input s (rel = eps by construction)
  T_in    the input of the first core block (T_in(s, e) = norm_out(s + a), a = W n(e) the fixed anchor)
  bX.attn after block X's attention residual (h + attn(norm(h)))
  bX.ffn  after block X's FFN residual
Gains g_k = rel_k / rel_(k-1) say which sub-layer shrinks the perturbation (relative to the stream it rides on); the
product over a loop times ||out|| / ||s|| is the loop's local gain (r39 lip). Also recorded: rms(s), rms(anchor), and
cos(s, anchor), since the anchor re-injection + RMSNorm dilutes a perturbation of s by about ||s|| / ||s + a||.
Outputs: OUT/r44_sublayer_gain.json.

  python -u scripts/r44_sublayer_gain.py --run RUN_DIR --arm ARM --rows R37_DATA --out OUT [--rmax 6] [--n 32]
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
    a.add_argument('--rmax', type=int, default=6)
    a.add_argument('--n', type=int, default=32, help='rows per source')
    a.add_argument('--eps', type=float, default=1e-2)
    a.add_argument('--sources', nargs='+', default=['edu', 'opc', 'finemath'])
    a.add_argument('--device', default='cuda')
    a.add_argument('--random-init', action='store_true', help='smoke test: skip the checkpoint')
    args = a.parse_args()
    from efficient_llm.warm_order.adaptation_runtime import measurement_runtime
    from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
    from efficient_llm.warm_order.loop_screen import SPECS, config_for, make_model, native_path
    from efficient_llm.warm_order.r37_data import PackedRows
    from scripts.dc_dot import core_modules
    model = make_model(config_for(args.arm), args.arm)
    if not args.random_init:
        state = torch.load(args.run/'terminal.pt', map_location='cpu', weights_only=False)
        if state.get('arm') != args.arm:
            raise ValueError(f"checkpoint arm {state.get('arm')} != {args.arm}")
        model.load_state_dict(state['model'])
    model = model.to(args.device).eval()
    model.passes = SPECS[args.arm].get('passes', 3)
    path, prefix = native_path(args.arm), int(model.c.prefix)

    buf, cap = [], {'v': False}
    probe = torch.zeros(1, 64, dtype=torch.long, device=args.device)
    with torch.no_grad(), measurement_runtime(args.device), anchor_runtime(args.device):
        cmods = core_modules(model, probe, path)
    names = ['T_in']
    cmods[0].register_forward_pre_hook(lambda m, inp: buf.append(inp[0].float()) if cap['v'] else None)
    for bi, blk in enumerate(cmods):
        names += [f'b{bi + 1}.attn', f'b{bi + 1}.ffn']
        for kind in ('attention', 'ffn'):
            orig_fn = getattr(blk, kind)

            def fn(*xs, orig_fn=orig_fn, **kw):
                o = orig_fn(*xs, **kw)
                if cap['v']:
                    buf.append(o.float())
                return o
            setattr(blk, kind, fn)

    orig = model._recur
    rec, on = [], {'v': False}
    gen = torch.Generator(device=args.device).manual_seed(44)

    def run(s, e, pos, segments, a_, rest, kw):
        buf.clear()
        cap['v'] = True
        try:
            out = orig(s, e, pos, segments, a_, *rest, **kw)
        finally:
            cap['v'] = False
        if len(buf) != len(names):
            raise ValueError(f'{len(buf)} capture points, expected {len(names)}')
        return out, list(buf)

    def wrap(s, e, pos, segments, a_=None, *rest, **kw):
        if not on['v']:
            return orig(s, e, pos, segments, a_, *rest, **kw)
        ls = getattr(model, '_link_state', None)
        pre = dict(ls) if ls is not None else None
        out, h = run(s, e, pos, segments, a_, rest, kw)
        post = dict(ls) if ls is not None else None
        if ls is not None:
            ls.clear()
            ls.update(pre)
        sf = s.float()
        u = torch.randn(s.shape, generator=gen, device=s.device)
        u = u / u.norm(dim=-1, keepdim=True) * sf.norm(dim=-1, keepdim=True) * args.eps
        p12, dcs = getattr(model, '_p12_t', None), getattr(model, '_dc_state', None)
        if p12 is not None:
            model._p12_t = p12 - 1
        if dcs is not None:
            dcs['t'] -= 1
        out2, h2 = run((sf + u).to(s.dtype), e, pos, segments, a_, rest, kw)
        if p12 is not None:
            model._p12_t = p12
        if ls is not None:
            ls.clear()
            ls.update(post)
        P = slice(prefix, None)
        rel = [float((u[:, P].norm(dim=-1) / sf[:, P].norm(dim=-1)).mean())]
        for x, y in zip(h, h2):
            rel.append(float(((y[:, P] - x[:, P]).norm(dim=-1) / x[:, P].norm(dim=-1).clamp_min(1e-6)).mean()))
        o1, o2 = out.float()[:, P], out2.float()[:, P]
        anc = a_[0].float()[:, P] if a_ is not None else None
        rmss = float(sf[:, P].square().mean(-1).sqrt().mean())
        d = dict(rel=rel, lip=float(((o2 - o1).norm(dim=-1) / u[:, P].norm(dim=-1)).mean()), rms_s=rmss,
                 rms_out=float(o1.square().mean(-1).sqrt().mean()))
        if anc is not None and anc.shape == sf[:, P].shape:
            d.update(rms_anchor=float(anc.square().mean(-1).sqrt().mean()),
                     cos_s_anchor=float(F.cosine_similarity(sf[:, P], anc, dim=-1).mean()))
        rec.append(d)
        return out
    model._recur = wrap
    res = {}
    with torch.no_grad(), measurement_runtime(args.device), anchor_runtime(args.device):
        for src in args.sources:
            pr = PackedRows(args.rows/f'{src}_test')
            X = torch.as_tensor(np.array(pr.ids[:args.n], dtype=np.int64), device=args.device)
            per_t = [[] for _ in range(args.rmax)]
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
                for t, r in enumerate(rec):
                    per_t[t].append(r)
            out = []
            for t in range(args.rmax):
                rs = per_t[t]
                rel = np.mean([r['rel'] for r in rs], 0)
                row = dict(t=t + 1, rel=dict(zip(['in'] + names, rel.round(6).tolist())),
                           gain=dict(zip(names, (rel[1:] / rel[:-1]).round(4).tolist())),
                           lip=float(np.mean([r['lip'] for r in rs])),
                           rms_s=float(np.mean([r['rms_s'] for r in rs])), rms_out=float(np.mean([r['rms_out'] for r in rs])))
                for k in ('rms_anchor', 'cos_s_anchor'):
                    if k in rs[0]:
                        row[k] = float(np.mean([r[k] for r in rs]))
                out.append(row)
                g = row['gain']
                attn = np.prod([g[f'b{b + 1}.attn'] for b in range(len(cmods))])
                ffn = np.prod([g[f'b{b + 1}.ffn'] for b in range(len(cmods))])
                print(f"{src} t{t + 1}: lip {row['lip']:.3f} | T_in {g['T_in']:.3f} | attn x6 {attn:.3f} | ffn x6 {ffn:.3f} | "
                      f"rms s {row['rms_s']:.2f} out {row['rms_out']:.2f} anchor {row.get('rms_anchor', float('nan')):.2f} "
                      f"cos(s,a) {row.get('cos_s_anchor', float('nan')):.3f} | per block "
                      + ' '.join(f"{g[f'b{b + 1}.attn']:.2f}/{g[f'b{b + 1}.ffn']:.2f}" for b in range(len(cmods))), flush=True)
            res[src] = out
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'r44_sublayer_gain.json').write_text(json.dumps(dict(arm=args.arm, run=str(args.run), rmax=args.rmax,
                                                                   eps=args.eps, points=['in'] + names, res=res), indent=1) + '\n')


if __name__ == '__main__':
    main()
