"""R38 in-domain evaluation (scripts/r38_prep.py cal / test splits) of one checkpoint at R in --depths.
  em      teacher-forced exact match of the answer (' ' + RHS + '\\n'): every answer token is the argmax, per example
  nll     answer NLL (sum over the answer tokens), per example
  pairs   paired probe (as the R37 CodeI/O probe): one function, two calls a, b with different answers u, v of the same
          literal type and token length; right when l(a,u) + l(b,v) > l(a,v) + l(b,u), ties 1/2
Outputs: OUT/r38_eval.json (means), OUT/r38_eval.npz (per-example / per-pair values, for paired bootstraps by family).

  python -u scripts/r38_eval.py --run RUN_DIR --arm ARM --data R38_OUT --out OUT [--depths 1 2 3 4 5 6 8 12 16]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROW = 512


def main():
    a = argparse.ArgumentParser()
    for k in ('--run', '--data', '--tokenizer', '--out'):
        a.add_argument(k, type=Path, required=True)
    a.add_argument('--arm', required=True)
    a.add_argument('--depths', type=int, nargs='+', default=[1, 2, 3, 4, 5, 6, 8, 12, 16])
    a.add_argument('--limit', type=int, default=2048, help='examples per split')
    a.add_argument('--pairs', type=int, default=2048, help='pairs per split')
    a.add_argument('--device', default='cuda')
    a.add_argument('--link-off', action='store_true', help='R39: score with the inter-loop link switched off')
    a.add_argument('--svl-mode', choices=('svl', 'cut', 'off'), default=None, help='R40 SVL: test-time loop update')
    args = a.parse_args()
    from tokenizers import Tokenizer
    from efficient_llm.warm_order.adaptation_runtime import measurement_runtime
    from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
    from efficient_llm.warm_order.loop_screen import SPECS, config_for, make_model, native_path
    from scripts.r37_eval import score_conts
    tok = Tokenizer.from_file(str(args.tokenizer))
    enc = lambda s: tok.encode(s).ids  # noqa: E731
    state = torch.load(args.run/'terminal.pt', map_location='cpu', weights_only=False)
    if state.get('arm') != args.arm:
        raise ValueError(f"checkpoint arm {state.get('arm')} != {args.arm}")
    model = make_model(config_for(args.arm), args.arm)
    model.load_state_dict(state['model'])
    model = model.to(args.device).eval()
    model.passes = SPECS[args.arm].get('passes', 3)
    path = native_path(args.arm)
    if args.link_off:
        if not hasattr(model, '_link_off'):
            raise ValueError('--link-off needs an R39 link arm')
        model._link_off = True
    if args.svl_mode:
        if not hasattr(model, '_svl_mode'):
            raise ValueError('--svl-mode needs the SVL arm')
        model._svl_mode = args.svl_mode
    sets, fams = {}, {}
    for split in ('cal', 'test'):
        z = np.load(args.data/f'{split}.npz')
        n = min(args.limit, len(z['plen']))
        items = []
        for i in range(n):
            s = z['ids'][z['off'][i]:z['off'][i + 1]].astype(np.int64).tolist()
            p = int(z['plen'][i])
            items.append((s[:p], s[p:]))
        sets[f'ex_{split}'] = items
        fams[f'ex_{split}'] = [str(f) for f in z['fam'][:n]]
        items, fl = [], []
        for line in open(args.data/f'{split}_pairs.jsonl'):
            r = json.loads(line)
            pa, pb = enc(r['code'] + '\n\nassert ' + r['call_a'] + ' =='), enc(r['code'] + '\n\nassert ' + r['call_b'] + ' ==')
            cu, cv = enc(' ' + r['out_a'] + '\n'), enc(' ' + r['out_b'] + '\n')
            if max(len(pa), len(pb)) + max(len(cu), len(cv)) > ROW:
                continue
            items += [(pa, cu), (pa, cv), (pb, cu), (pb, cv)]
            fl.append(r['family'])
            if len(fl) >= args.pairs:
                break
        sets[f'pairs_{split}'] = items
        fams[f'pairs_{split}'] = fl
    out, bits = {}, {}
    try:
        with torch.no_grad(), measurement_runtime(args.device), anchor_runtime(args.device):
            for R in args.depths:
                model.eval_mode = dict(steps=int(R))
                rec = {}
                for name, items in sets.items():
                    sc = score_conts(model, path, items, args.device, bs=64)
                    if name.startswith('ex_'):
                        lp = np.array([x[0] for x in sc])
                        em = np.array([x[1] for x in sc], dtype=float)
                        rec[f'em_{name[3:]}'] = float(em.mean())
                        rec[f'nll_{name[3:]}'] = float(-lp.mean())
                        bits[f'{name}_r{R}'] = np.stack([lp, em], 1)
                    else:
                        s = np.array([x[0] for x in sc]).reshape(-1, 4)  # l(a,u), l(a,v), l(b,u), l(b,v)
                        d = (s[:, 0] + s[:, 3]) - (s[:, 1] + s[:, 2])
                        q = np.where(d > 0, 1., np.where(d == 0, .5, 0.))
                        rec[name] = float(q.mean()) if len(q) else None
                        bits[f'{name}_r{R}'] = q
                out[str(R)] = rec
                print(f'R{R}: ' + ' '.join(f'{k} {v:.4f}' for k, v in rec.items() if v is not None), flush=True)
    finally:
        model.eval_mode = {}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'r38_eval.json').write_text(json.dumps(dict(arm=args.arm, run=str(args.run), depths=args.depths,
                                                          families=fams, res=out), indent=1) + '\n')
    np.savez_compressed(args.out/'r38_eval.npz', **bits)


if __name__ == '__main__':
    main()
