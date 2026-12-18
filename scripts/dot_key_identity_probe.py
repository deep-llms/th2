"""Phase 1 of docs/DOT_PRELUDE_KEYED_ATTENTION_20261218.md (Go / No-Go before training): does the attention KEY of the
core blocks lose the current token's identity?

For a frozen pair-layout DOT checkpoint, run r = 2 on held-out measurement rows and hook every block's self-attention
(prelude, core0..core5 at loop 1 and loop 2, coda). At each site record
  u = input_layernorm(h)                     (the attention input)
  k = k_norm(k_proj(u)) per head, before RoPE (the key actually matched, without the position phase)
  v = v_proj(u)
and report the linear-probe accuracy of the current token (top-K frequent tokens of the fit rows) on u, k and v, plus
CKA and mean cosine of k between loop 1 and loop 2 for each core block.

Go rule (the doc, 2.3): probe(k) in the second half of the core (core2..core5 at loop 1, or any core block at loop 2)
at least 0.20 below probe(k_prelude) or below 0.75. No-Go: probe(k) >= 0.85 at every core block in both loops.

  python -I scripts/dot_key_identity_probe.py --rows <rows dir> --run <base> <seed> <arm> [--run ...]
         [--device cuda|cpu] [--fit_rows 32 --eval_rows 16 --probe_k 2048 --probe_steps 400]
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import dot_mechanism_checks as mc  # noqa: E402  (probe, cka, load_model, device handling)


def sites(m):
    """(name, block) in execution order; core blocks run once per loop."""
    core = [m.blocks[1], m.blocks[2], *m.core_extra]
    out = [('prelude', m.blocks[0])] + [(f'core{j}', b) for j, b in enumerate(core)]
    if m.coda:
        out.append(('coda', m.blocks[3]))
    return out


@torch.no_grad()
def collect(m, rows, ids, batch, r=2):
    feats, toks = {}, []
    visit = {}

    def hook(name):
        def f(mod, args):
            u = args[0]
            b, t, _ = u.shape
            hd = mod.c.head_dim
            k = mod.k_norm(mod.k_proj(u).view(b, t, -1, hd)).reshape(b * t, -1)
            v = mod.v_proj(u).reshape(b * t, -1)
            i = visit.get(name, 0) + 1
            visit[name] = i
            key = name if name in ('prelude', 'coda') else f'{name}@t{i}'
            for kind, z in (('u', u.reshape(b * t, -1)), ('k', k), ('v', v)):
                feats.setdefault((key, kind), []).append(z.float().cpu())
            return None
        return f
    handles = [b.self_attn.register_forward_pre_hook(hook(n)) for n, b in sites(m)]
    try:
        m.eval_mode = dict(steps=r)
        for i in range(0, len(ids), batch):
            x = rows.batch(ids[i:i + batch], mc.DEV)
            visit.clear()
            with mc.amp():
                m.hidden(x, None)
            toks.append(x.reshape(-1).cpu())
    finally:
        for h in handles:
            h.remove()
    return {k: torch.cat(v) for k, v in feats.items()}, torch.cat(toks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--run', nargs=3, action='append', required=True, metavar=('BASE', 'SEED', 'ARM'))
    p.add_argument('--fit_rows', type=int, default=32)
    p.add_argument('--eval_rows', type=int, default=16)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--probe_k', type=int, default=2048)
    p.add_argument('--probe_steps', type=int, default=400)
    p.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    a = p.parse_args()
    mc.DEV = a.device
    mc.PROBE.update(K=a.probe_k, steps=a.probe_steps)
    from scripts.local_screen import load as load_rows
    rows, ids, _ = load_rows(a.rows)
    meas = ids['measurement']
    fit_ids, ev_ids = meas[:a.fit_rows], meas[a.fit_rows:a.fit_rows + a.eval_rows]
    for base, seed, arm in a.run:
        m = mc.load_model(base, int(seed), arm)
        if m.f.get('layout') != 'pair':
            raise ValueError('pair-layout DOT expected')
        fit, ftok = collect(m, rows, fit_ids, a.batch)
        ev, etok = collect(m, rows, ev_ids, a.batch)
        E = m.embed.weight.detach().float().cpu()
        res = dict(arm=arm, seed=int(seed), probe=dict(K=a.probe_k, steps=a.probe_steps, fit_rows=a.fit_rows,
                                                         eval_rows=a.eval_rows), sites={})
        for (key, kind) in sorted(fit):
            fd, ed = dict(tok=ftok), dict(tok=etok)
            fd[kind], ed[kind] = fit[(key, kind)], ev[(key, kind)]
            out = mc.probe(fd, ed, kind, E) if kind == 'u' else mc.probe(fd, ed, kind, E)
            res['sites'].setdefault(key, {})[kind] = out['probe']
        stab = {}
        g = torch.Generator().manual_seed(0)
        pick = torch.randperm(len(etok), generator=g)[:8192]
        for j in range(2 + len(m.core_extra)):
            k1, k2 = ev[(f'core{j}@t1', 'k')][pick], ev[(f'core{j}@t2', 'k')][pick]
            stab[f'core{j}'] = dict(cka=round(mc.cka(k1.to(mc.DEV), k2.to(mc.DEV)), 4),
                                    cos=round(float(F.cosine_similarity(k1, k2, -1).mean()), 4))
        res['key_stability_t1_t2'] = stab
        print(json.dumps(res), flush=True)
        del m
        if mc.DEV == 'cuda':
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
