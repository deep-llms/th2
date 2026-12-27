"""R29 (c) step 2 (Codex 01, council-agreed): does pass 6 read NEW information from the table?

Evaluation only, on a trained carry28_linked checkpoint. Rows come in quads G, K, G2, K2 (dot_synth.carry_quads):
G / K differ only in the source digit of column j and their answers differ; G2 / K2 differ in the same digit but a middle
column fixes the carry, so their answers agree (control). The model runs R = 6 passes. Passes 1-5 are untouched. At pass
6, in both core attention layers and at the query position only, the prefix keys / values (positions before the query
name: the table and SEP) are swapped with the partner row's (G <-> K, G2 <-> K2); the query's own Q / K / V, every other
position, the anchors and the coda stay as they are. Attention is causal, so the partner's prefix K / V inside the
patched forward equal its clean ones.

On the quads wrong at R5 and right at R6 (clean), we count
  switched: both G and K now predict the partner's answer (pass 6 read the table);
  control broken: G2 or K2 is now wrong (the swap itself breaks the read).
Codex 01 thresholds: >= 50 such quads on s5, switched >= 20 %, control broken <= 5 %; only then split by head.

Usage: python -m scripts.r29_patch --run DIR [--run DIR ...] --out FILE [--quads 512] [--set-seed 882] [--device cuda]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import scripts.dot_carry_pilot as cp
from efficient_llm.dot_pool.model import attend
from scripts.dc_dot import find_core_blocks

PATCH_PASS = 6


def install(model, core):
    st = dict(t=0, patch=False, p0=None)
    for j in core:
        base = model.blocks[j].self_attn

        def fwd(x, pos, segments, _base=base):
            cc = _base.c
            b, T, _ = x.shape
            q = _base.q_norm(_base.q_proj(x).view(b, T, cc.heads, cc.head_dim))
            k = _base.k_norm(_base.k_proj(x).view(b, T, cc.kv_heads, cc.head_dim))
            v = _base.v_proj(x).view(b, T, cc.kv_heads, cc.head_dim)
            ang = pos.float()[..., None] * _base.inv
            ang = torch.cat([ang, ang], -1)[:, :, None, :]
            cos, sin = ang.cos().to(q.dtype), ang.sin().to(q.dtype)

            def rot(z):
                return z * cos + torch.cat([-z[..., cc.head_dim // 2:], z[..., :cc.head_dim // 2]], -1) * sin
            q, k = rot(q), rot(k)
            out = attend(q, k, v, segments, cc.backend)
            if st['patch'] and st['t'] == PATCH_PASS:
                p0 = st['p0']
                idx = torch.arange(b, device=x.device)
                partner = idx - idx % 4 + torch.tensor([1, 0, 3, 2], device=x.device)[idx % 4]
                ks, vs = k.clone(), v.clone()
                ks[:, :p0], vs[:, :p0] = k[partner, :p0], v[partner, :p0]
                out_sw = attend(q, ks, vs, segments, cc.backend)
                out = out.clone()
                out[:, p0] = out_sw[:, p0]
            return _base.o_proj(out)
        base.forward = fwd
    orig_recur, orig_hidden = model._recur, model.hidden

    def rec(s, e, pos, segments, a=None, *args, **kw):
        st['t'] += 1
        return orig_recur(s, e, pos, segments, a, *args, **kw)

    def hidden(x, path=None, **kw):
        st['t'] = 0
        return orig_hidden(x, path, **kw)
    model._recur, model.hidden = rec, hidden
    return st


@torch.no_grad()
def preds(model, arm, x, R, st, patch, device):
    model.eval_mode['steps'] = int(R)
    st['patch'] = patch
    out = []
    for i in range(0, len(x), 512):
        xb = torch.as_tensor(x[i:i + 512], device=device)
        h = model.readout_hidden(model.hidden(xb, cp.native_path(arm)))[:, st['p0']]
        out.append(torch.nn.functional.linear(h, model.embed.weight).float().argmax(-1).cpu())
    st['patch'] = False
    model.eval_mode.pop('steps', None)
    return torch.cat(out).numpy()


def score(model, arm, by_k, st, device):
    res = {}
    for k, x in by_k.items():
        y = x[:, st['p0'] + 1]
        p5, p6, pp = (preds(model, arm, x, 5, st, False, device), preds(model, arm, x, 6, st, False, device),
                      preds(model, arm, x, 6, st, True, device))
        q5 = (p5 == y).reshape(-1, 4).all(1)
        q6 = (p6 == y).reshape(-1, 4).all(1)
        sel = ~q5 & q6
        yq, pq = y.reshape(-1, 4), pp.reshape(-1, 4)
        switched = (pq[:, 0] == yq[:, 1]) & (pq[:, 1] == yq[:, 0])
        broken = (pq[:, 2] != yq[:, 2]) | (pq[:, 3] != yq[:, 3])
        res[str(k)] = dict(quads=int(len(q5)), quad_r5=float(q5.mean()), quad_r6=float(q6.mean()), new_at_r6=int(sel.sum()),
                           switched_sel=int((switched & sel).sum()), broken_sel=int((broken & sel).sum()),
                           switched_all_r6=float(switched[q6].mean()) if q6.any() else None,
                           broken_all_r6=float(broken[q6].mean()) if q6.any() else None)
    tot = {f: sum(r[f] for r in res.values()) for f in ('new_at_r6', 'switched_sel', 'broken_sel')}
    n = tot['new_at_r6']
    res['pooled'] = dict(tot, switched_frac=tot['switched_sel'] / n if n else None, broken_frac=tot['broken_sel'] / n if n else None,
                         gate=bool(n >= 50 and tot['switched_sel'] >= .2 * n and tot['broken_sel'] <= .05 * n))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', nargs='+', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--arm', default='chain24_sphere')
    p.add_argument('--cols', type=int, default=28)
    p.add_argument('--quads', type=int, default=512)
    p.add_argument('--set-seed', type=int, default=882)
    p.add_argument('--ks', type=int, nargs='+', default=[5, 6, 7, 8, 9, 10, 11, 12])
    p.add_argument('--device', default='cuda')
    p.add_argument('--parity', action='store_true', help='check the override reproduces the original forward (patch off)')
    a = p.parse_args()
    import efficient_llm.warm_order.dot_synth as ds
    ds.CARRY_COLS = int(a.cols)
    cp.LINKED = True
    from efficient_llm.warm_order.loop_screen import make_model
    rng = np.random.default_rng(a.set_seed)
    by_k = {}
    for k in cp.TEST_K:  # the same draw order as eval_sets, on the new seed
        x, _ = ds.carry_quads(a.quads, k, rng, True)
        if k in a.ks:
            by_k[k] = x
    out = {}
    for run in a.run:
        model = make_model(cp.config(cp.QUERIES), a.arm).to(a.device)
        state = torch.load(Path(run) / 'terminal.pt', map_location=a.device, weights_only=False)
        model.load_state_dict(state['model'])
        model.eval()
        probe = torch.as_tensor(cp.carry_batch(2, cp.TRAIN_K, np.random.default_rng(7), cp.QUERIES, linked=True), device=a.device)
        core = find_core_blocks(model, probe, cp.native_path(a.arm))
        x0 = next(iter(by_k.values()))[:64]
        with cp.measurement_runtime(a.device), cp.anchor_runtime(a.device):
            ref = {R: preds(model, a.arm, x0, R, dict(p0=cp.prefix_len(), patch=False, t=0), False, a.device) for R in (5, 6)} if a.parity else None
            st = install(model, core)
            st['p0'] = cp.prefix_len()
            if a.parity:
                for R in (5, 6):
                    same = bool((preds(model, a.arm, x0, R, st, False, a.device) == ref[R]).all())
                    print('PARITY', run, 'R', R, same, flush=True)
                    if not same:
                        raise SystemExit('the attention override does not reproduce the original forward')
            out[run] = dict(core=core, res=score(model, a.arm, by_k, st, a.device))
        pr = out[run]['res']['pooled']
        print(run, 'core', core, '| new at R6', pr['new_at_r6'], 'switched', pr['switched_sel'], 'broken', pr['broken_sel'], 'gate', pr['gate'], flush=True)
        for k in a.ks:
            r = out[run]['res'][str(k)]
            print(f'   k{k}: quad R5 {100 * r["quad_r5"]:.1f} R6 {100 * r["quad_r6"]:.1f} new {r["new_at_r6"]} switched {r["switched_sel"]} broken {r["broken_sel"]}'
                  f' | among R6-right: switched {r["switched_all_r6"]} broken {r["broken_all_r6"]}', flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(set_seed=a.set_seed, quads=a.quads, patch_pass=PATCH_PASS, runs=out), indent=1) + '\n')


if __name__ == '__main__':
    main()
