"""DRA gate statistics (docs/DOT_ADAPTIVE_REENTRY_ANCHOR_20261231.md 4.1): eval only, one trained DRA checkpoint.

For each held-out source (finemath / opc / codeio / edu, the r37_eval rows and masks) and each test depth R, records the
gate of every pass t >= 2 at every position and reports, separately for result tokens ('res': after ' =' / ' ==' up to the
newline, as scripts/r37_eval.py) and the other scored tokens:
    V1 / V4: tau (scalar per token) mean, std, 10 / 50 / 90% quantiles; V4 also rho(handoff) / rho(gated anchor)
    V2: per-token channel mean of g (mean, std, quantiles over tokens) and the mean channel std of g
    V0: the static gate (same for every token): mean and std over channels
The gate at position i acts on the prediction of token i + 1, so it is paired with the r37 target mask at index i.

  python -u scripts/dra_tau_stats.py --run RUN_DIR --arm ARM --data R41_DATA --tokenizer TOK --out OUT.json [--depths 4 6 8]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROW = 512


def masks(X, S, prefix, eq_ids, nl):
    ok = np.zeros_like(X, dtype=bool)
    ok[:, prefix:] = True
    ok &= S == 0
    res = np.zeros_like(ok)
    for i in range(len(X)):
        on = False
        for t in range(X.shape[1]):
            if on:
                res[i, t] = True
                if X[i, t] == nl:
                    on = False
            if X[i, t] in eq_ids:
                on = True
    return ok[:, 1:], (res & ok)[:, 1:]


def summ(v):
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return None
    q = np.quantile(v, [.1, .5, .9])
    return dict(n=int(v.size), mean=float(v.mean()), std=float(v.std()), q10=float(q[0]), q50=float(q[1]), q90=float(q[2]))


def main():
    a = argparse.ArgumentParser()
    for k in ('--run', '--data', '--tokenizer', '--out'):
        a.add_argument(k, type=Path, required=True)
    a.add_argument('--arm', required=True)
    a.add_argument('--depths', type=int, nargs='+', default=[4, 6, 8])
    a.add_argument('--rows', type=int, default=128)
    a.add_argument('--device', default='cuda')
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
    kind = getattr(model, 'dra_kind', None)
    if kind is None:
        raise ValueError('not a DRA arm')
    path, prefix = native_path(args.arm), int(model.c.prefix)
    eq_ids, nl = {enc(' ==')[0], enc(' =')[0]}, enc('\n')[0]
    out = dict(arm=args.arm, kind=kind, depths=args.depths, stats={})
    if kind == 'v0':
        g = 2 * torch.sigmoid(model.dra.beta.detach().float())
        out['static_gate'] = dict(mean=float(g.mean()), std=float(g.std()), min=float(g.min()), max=float(g.max()))
    with torch.no_grad(), measurement_runtime(args.device), anchor_runtime(args.device):
        for src in ('finemath', 'opc', 'codeio', 'edu'):
            stem = args.data/f'{src}_test'
            if not Path(str(stem) + '.bin').exists():
                continue
            pr = PackedRows(stem)
            n = min(args.rows, len(pr))
            X = np.array(pr.ids[:n], dtype=np.int64)
            ok, res = masks(X, np.array(pr.starts[:n], dtype=np.int64), prefix, eq_ids, nl)
            for R in args.depths:
                model.eval_mode = dict(steps=int(R))
                acc = {}  # (t, 'res' | 'other', key) -> list
                for i in range(0, n, 16):
                    model._dra_record = []
                    model.hidden(torch.as_tensor(X[i:i + 16], device=args.device), path)
                    o, r = ok[i:i + 16], res[i:i + 16]
                    for e in model._dra_record:
                        g = e['g']
                        if g.shape[0] != o.shape[0]:  # V0 gate is broadcast (1, 1, d) -> (B, T, d)
                            g = g.expand(o.shape[0], *g.shape[1:])
                        g = g[:, :-1]
                        tok_mean = g.mean(-1).cpu().numpy()
                        ch_std = g.std(-1).cpu().numpy() if g.shape[-1] > 1 else None
                        er = None if e['extra_ratio'] is None else e['extra_ratio'][:, :-1, 0].cpu().numpy()
                        for name, m in (('res', r), ('other', o & ~r)):
                            acc.setdefault((e['t'], name, 'gate'), []).append(tok_mean[m])
                            if ch_std is not None:
                                acc.setdefault((e['t'], name, 'chan_std'), []).append(ch_std[m])
                            if er is not None:
                                acc.setdefault((e['t'], name, 'handoff_ratio'), []).append(er[m])
                model._dra_record = None
                for (t, name, key), v in sorted(acc.items()):
                    out['stats'].setdefault(src, {}).setdefault(f'R{R}', {}).setdefault(f't{t}', {}).setdefault(
                        name, {})[key] = summ(np.concatenate(v))
            print(src, json.dumps({R: {t: {nm: (x.get('gate') or {}).get('mean') for nm, x in v.items()}
                                       for t, v in d.items()} for R, d in out['stats'].get(src, {}).items()}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
