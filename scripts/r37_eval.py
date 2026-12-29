"""R37 evaluation of one checkpoint at R in --depths (council R37, temp/council/R37/00_plan.md + 01 / 02):
  nll     held-out rows of finemath / opc / codeio / edu test (scripts/r37_prep.py): mean NLL over scored positions
          (from the model's prefix, as training), excluding the first token of each document and CodeI/O EOS padding;
          'res' = the same restricted to result tokens (the tokens after ' ==' or ' =' up to and incl. the newline)
  pairs   CodeI/O paired probe (Codex R36): for one function f and inputs a, b with outputs u != v (same type and token
          length), l(a, u) = log p_R(' ' + u + '\\n' | f, 'assert f(a) =='); right when l(a,u) + l(b,v) > l(a,v) + l(b,u),
          ties 1/2; cal and test pairs, per-pair scores saved for bootstraps by family
  crux    CRUXEval-O: NLL of ' ' + output + '\\n' after code + '\\nassert f(input) ==', and teacher-forced exact match (every
          continuation token the argmax = greedy decoding reproduces the gold output)
  arith   NLL of the answer continuation of the arithmetic tasks (requests_math), per task
Outputs: OUT/r37_eval.json, OUT/r37_eval.npz.

  python -u scripts/r37_eval.py --run RUN_DIR --arm ARM --data R37_OUT --cruxeval TEST.jsonl --math-requests M.json.gz
      --math-meta META.npz --tokenizer TOK.json --out OUT [--depths 1 2 3 4 5 6 8 12 16] [--rows 256]
"""
import argparse
import ast
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROW = 512


def logp_rows(model, path, x):
    """log-softmax rows (B, T, V) is too big; return the per-position log p of the next token and the argmax match."""
    h = model.readout_hidden(model.hidden(x, path))  # (B, T, d)
    out_lp, out_hit = [], []
    W = model.embed.weight
    for i in range(x.shape[0]):
        lg = F.linear(h[i, :-1], W).float()  # (T-1, V)
        lp = torch.log_softmax(lg, -1)
        tgt = x[i, 1:]
        out_lp.append(lp.gather(-1, tgt[:, None])[:, 0])
        out_hit.append(lg.argmax(-1) == tgt)
    return torch.stack(out_lp), torch.stack(out_hit)  # (B, T-1): position t predicts x[t+1]


def score_conts(model, path, items, device, bs=16):
    """items: [(prompt ids, continuation ids)] -> (sum log p of the continuation, all-argmax-correct)."""
    res = []
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        L = max(len(p) + len(c) for p, c in chunk)
        x = torch.zeros((len(chunk), L), dtype=torch.long)
        for j, (p, c) in enumerate(chunk):
            x[j, :len(p) + len(c)] = torch.as_tensor(p + c)
        lp, hit = logp_rows(model, path, x.to(device))
        for j, (p, c) in enumerate(chunk):
            sl = slice(len(p) - 1, len(p) - 1 + len(c))
            res.append((float(lp[j, sl].sum()), bool(hit[j, sl].all())))
    return res


def main():
    a = argparse.ArgumentParser()
    for k in ('--run', '--data', '--cruxeval', '--math-requests', '--math-meta', '--tokenizer', '--out'):
        a.add_argument(k, type=Path, required=True)
    a.add_argument('--arm', required=True)
    a.add_argument('--depths', type=int, nargs='+', default=[1, 2, 3, 4, 5, 6, 8, 12, 16])
    a.add_argument('--rows', type=int, default=256, help='held-out rows per source')
    a.add_argument('--pairs', type=int, default=2048)
    a.add_argument('--device', default='cuda')
    a.add_argument('--crux-limit', type=int, default=0, help='smoke only')
    a.add_argument('--arith-limit', type=int, default=500)
    args = a.parse_args()
    from tokenizers import Tokenizer
    from efficient_llm.warm_order.adaptation_runtime import measurement_runtime
    from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
    from efficient_llm.warm_order.loop_screen import SPECS, config_for, make_model, native_path
    from efficient_llm.warm_order.r37_data import PackedRows
    tok = Tokenizer.from_file(str(args.tokenizer))
    enc = lambda s: tok.encode(s).ids  # noqa: E731
    state = torch.load(args.run/'terminal.pt', map_location='cpu', weights_only=False)
    if state.get('arm') != args.arm:
        raise ValueError(f"checkpoint arm {state.get('arm')} != {args.arm}")
    model = make_model(config_for(args.arm), args.arm)
    model.load_state_dict(state['model'])
    model = model.to(args.device).eval()
    model.passes = SPECS[args.arm].get('passes', 3)
    path, prefix = native_path(args.arm), int(model.c.prefix)
    eq_ids = {enc(' ==')[0], enc(' =')[0]}
    nl = enc('\n')[0]
    # held-out rows and masks
    held = {}
    for src in ('finemath', 'opc', 'codeio', 'edu'):
        stem = args.data/f'{src}_test'
        if not Path(str(stem) + '.bin').exists():
            continue
        pr = PackedRows(stem)
        n = min(args.rows, len(pr))
        if n == 0:
            continue
        X = np.array(pr.ids[:n], dtype=np.int64)
        S = np.array(pr.starts[:n], dtype=np.int64)
        tgt_ok = np.zeros_like(X, dtype=bool)
        tgt_ok[:, prefix:] = True
        tgt_ok &= S == 0  # not the first token of a document, not padding
        res = np.zeros_like(tgt_ok)
        for i in range(n):
            on = False
            for t in range(ROW):
                if on:
                    res[i, t] = True
                    if X[i, t] == nl:
                        on = False
                if X[i, t] in eq_ids:
                    on = True
        held[src] = (X, tgt_ok[:, 1:], (res & tgt_ok)[:, 1:])
    # paired probe items
    pair_items = {}
    for split in ('cal', 'test'):
        f = args.data/f'codeio_{split}_pairs.jsonl'
        items, fams = [], []
        for line in open(f) if f.exists() else []:
            r = json.loads(line)
            pa, pb = enc(r['code'] + '\n\nassert ' + r['call_a'] + ' =='), enc(r['code'] + '\n\nassert ' + r['call_b'] + ' ==')
            cu, cv = enc(' ' + r['out_a'] + '\n'), enc(' ' + r['out_b'] + '\n')
            if max(len(pa), len(pb)) + max(len(cu), len(cv)) > ROW:
                continue
            items += [(pa, cu), (pa, cv), (pb, cu), (pb, cv)]
            fams.append(r['family'])
            if len(fams) >= args.pairs:
                break
        pair_items[split] = (items, fams)
    # CRUXEval-O
    crux = []
    from scripts.r37_prep import resolve
    for line in open(resolve(args.cruxeval)):
        r = json.loads(line)
        p, c = enc(r['code'] + '\nassert f(' + r['input'] + ') =='), enc(' ' + r['output'] + '\n')
        if len(p) + len(c) <= ROW:
            crux.append((p, c))
        if args.crux_limit and len(crux) >= args.crux_limit:
            break
    # arithmetic
    mreq = json.load(gzip.open(args.math_requests, 'rt'))['requests']
    meta = np.load(args.math_meta)
    arith = {}
    for k in meta.files:
        if k.startswith('arithmetic_') and k.endswith('_idx'):
            items = []
            for i in np.asarray(meta[k]).reshape(-1)[:args.arith_limit]:
                r = mreq[int(i)]
                items.append((json.loads(r['context']) if isinstance(r['context'], str) else r['context'],
                              json.loads(r['continuation']) if isinstance(r['continuation'], str) else r['continuation']))
            arith[k[:-4]] = items
    out, bits = {}, {}
    try:
        with torch.no_grad(), measurement_runtime(args.device), anchor_runtime(args.device):
            for R in args.depths:
                model.eval_mode = dict(steps=int(R))
                rec = {}
                for src, (X, ok, res) in held.items():
                    lps = []
                    for i in range(0, len(X), 16):
                        lp, _ = logp_rows(model, path, torch.as_tensor(X[i:i + 16], device=args.device))
                        lps.append(lp.cpu().numpy())
                    lp = np.concatenate(lps)
                    rec[f'nll_{src}'] = float(-lp[ok].mean())
                    rec[f'nll_{src}_res'] = float(-lp[res].mean()) if res.any() else None
                for split, (items, fams) in pair_items.items():
                    sc = score_conts(model, path, items, args.device)
                    s = np.array([x[0] for x in sc]).reshape(-1, 4)  # l(a,u), l(a,v), l(b,u), l(b,v)
                    d = (s[:, 0] + s[:, 3]) - (s[:, 1] + s[:, 2])
                    q = np.where(d > 0, 1., np.where(d == 0, .5, 0.))
                    rec[f'pairs_{split}'] = float(q.mean()) if len(q) else None
                    bits[f'pairs_{split}_r{R}'] = q
                sc = score_conts(model, path, crux, args.device)
                rec['crux_nll'] = float(-np.mean([x[0] for x in sc]))
                rec['crux_em'] = float(np.mean([x[1] for x in sc]))
                bits[f'crux_r{R}'] = np.array([[x[0], x[1]] for x in sc])
                for task, items in arith.items():
                    sc = score_conts(model, path, items, args.device)
                    rec[f'nll_{task}'] = float(-np.mean([x[0] for x in sc]))
                out[str(R)] = rec
                print(f'R{R}: ' + ' '.join(f'{k} {v:.4f}' for k, v in rec.items() if v is not None and not k.startswith('nll_arith')), flush=True)
    finally:
        model.eval_mode = {}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'r37_eval.json').write_text(json.dumps(dict(arm=args.arm, run=str(args.run), depths=args.depths,
                                                          pair_families={k: v[1] for k, v in pair_items.items()},
                                                          res=out), indent=1) + '\n')
    np.savez_compressed(args.out/'r37_eval.npz', **bits)


if __name__ == '__main__':
    main()
