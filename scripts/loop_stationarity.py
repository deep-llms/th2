"""L202 offline (ii): is the shared core "stationary" across loops, and do the loops pull the shared weights apart?
For each DotPair checkpoint, on held-out measurement rows:
  * stationarity: the core input at loop t (the loop T's output) at r = 4 - linear CKA and per-token cosine against
    loop 1, and its RMS per loop
  * gradient agreement: cosine between the gradient of the loss at r = 1 and at r = 2 / r = 3 (backprop through every
    loop) on the shared core weights, over the concatenated core parameters, averaged over batches
  python -I scripts/loop_stationarity.py --rows <rows dir> --run <base> <seed> <arm> [--run ...]
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_model(base, seed, arm):
    from efficient_llm.warm_order.loop_screen import config_for, make_model
    state = torch.load(Path(base) / f's{seed}' / arm / 'terminal.pt', map_location='cpu', weights_only=False)
    if state['arm'] != arm:
        raise ValueError('checkpoint identity mismatch')
    model = make_model(config_for(arm), arm)
    model.load_state_dict(state['model'])
    return model.to('cuda')


def cka(a, b):
    a = a.float() - a.float().mean(0)
    b = b.float() - b.float().mean(0)
    return float((a.t() @ b).norm() ** 2 / ((a.t() @ a).norm() * (b.t() @ b).norm()))


def core_params(m):
    return [p for blk in (m.blocks[1], m.blocks[2], *m.core_extra) for p in blk.parameters()]


def grad_at(m, x, r, truncated=False):
    """Core-weight gradient of the loss at depth r: through every loop (0, r), or as in training (r - 1, 1) - the last
    loop only (code review F2: the checkpoints were trained with truncated backprop)."""
    m.zero_grad(set_to_none=True)
    m.train_steps = (r - 1, 1) if truncated else (0, r)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = m.token_losses(x, None).mean()
    loss.backward()
    m.train_steps = None
    for mod in getattr(m, '_aux_mods', lambda: ())():  # review OPT-3b: MoE checkpoints keep their router aux losses
        mod.pop_aux()
    return torch.cat([p.grad.float().flatten() if p.grad is not None else torch.zeros(p.numel(), device=p.device)
                      for p in core_params(m)]), float(loss)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--run', nargs=3, action='append', required=True, metavar=('BASE', 'SEED', 'ARM'))
    p.add_argument('--n_rows', type=int, default=32)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--tokens', type=int, default=8192)
    a = p.parse_args()
    from scripts.local_screen import load as load_rows
    rows, ids, _ = load_rows(a.rows)
    x_ids = ids['measurement'][:a.n_rows]
    for base, seed, arm in a.run:
        m = load_model(base, int(seed), arm)
        res = dict(arm=arm, seed=int(seed))
        # stationarity of the core input across loops (r = 4)
        outs = []
        # the first core block's input (follow-up review: the entrance translator is an identity in the L243 tin_off
        # arms and is not called there; the core input is the same quantity in every arm)
        hook = m.blocks[1].register_forward_pre_hook(lambda mod, args: outs.append(args[0].detach()))
        # fallback for arms whose core runs through _core_step (post-norm / order swap / qkv bank, L206 / L217), where the
        # block's own forward (and so the hook) is not called: the first T_in output _tx(0, ...) of every _recur call
        tx_outs, cur = [], {'on': False}
        orig_tx, orig_recur = m._tx, m._recur

        def tx(j, *xs, **kw):
            o = orig_tx(j, *xs, **kw)
            if j == 0 and cur['on']:
                tx_outs.append(o.detach())
                cur['on'] = False
            return o

        # R50 (05): the inputs of every core sub-layer (self_attn / mlp module calls) in loops 1 and 2, to see an operator
        # change in loop 2 that the core-input CKA cannot (attention bypassed by the qkv bank is not captured)
        sub_in, sub_hooks = {}, []
        for bi, blk in enumerate((m.blocks[1], m.blocks[2], *m.core_extra)):
            for kind in ('self_attn', 'mlp'):
                mod_ = getattr(blk, kind, None)
                if mod_ is None:
                    continue

                def sub_hook(mod, args, kwargs, bi=bi, kind=kind):
                    x0 = args[0] if args else next((v for v in kwargs.values() if torch.is_tensor(v)), None)
                    if x0 is not None and cur.get('loop') in (1, 2):
                        sub_in.setdefault((kind, bi, cur['loop']), []).append(x0.detach().reshape(-1, x0.shape[-1]))
                sub_hooks.append(mod_.register_forward_pre_hook(sub_hook, with_kwargs=True))

        def recur(*xs, **kw):
            cur['loop'] = cur.get('loop', 0) + 1
            cur['on'] = True
            try:
                return orig_recur(*xs, **kw)
            finally:
                cur['on'] = False
        m._tx, m._recur = tx, recur
        m.eval()
        m.eval_mode = dict(steps=4)
        per_loop = [[] for _ in range(4)]
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for i in range(0, len(x_ids), a.batch):
                outs.clear()
                tx_outs.clear()
                cur['loop'] = 0
                m.hidden(rows.batch(x_ids[i:i + a.batch], 'cuda'))
                # T_in output first (it equals the block-1 input in every plain arm, and stays the core input when the
                # blocks are reordered, e.g. crevalt); multires keeps the block-1 input of its coarse later loops (R48)
                if m.f.get('multires') and len(outs) >= 4:
                    loops, res['core_in_src'] = outs[:4], 'block1'
                elif len(tx_outs) >= 4:
                    loops, res['core_in_src'] = tx_outs[:4], 'tin'
                elif len(outs) >= 4:
                    loops, res['core_in_src'] = outs[:4], 'block1'
                else:
                    raise RuntimeError(f'core input captured {len(outs)} (block 1) / {len(tx_outs)} (T_in) times, need 4')
                n0 = loops[0].shape[1]
                res['core_in_len'] = [int(o.shape[1]) for o in loops]
                for t, o in enumerate(loops):
                    if o.shape[1] != n0:  # multires runs later loops on a shorter sequence: nearest-upsample to compare
                        if n0 % o.shape[1]:
                            raise ValueError(f'loop {t + 1} length {o.shape[1]} does not divide {n0}')
                        o = o.repeat_interleave(n0 // o.shape[1], dim=1)
                    per_loop[t].append(o.reshape(-1, o.shape[-1]))
        hook.remove()
        m._tx, m._recur = orig_tx, orig_recur
        for h_ in sub_hooks:
            h_.remove()
        g = torch.Generator().manual_seed(0)
        sub = {}
        for (kind, bi, lp), v in sorted(sub_in.items()):
            if lp != 1 or (kind, bi, 2) not in sub_in:
                continue
            x1, x2 = torch.cat(v), torch.cat(sub_in[(kind, bi, 2)])
            if x1.shape != x2.shape:
                continue
            sel = torch.randperm(len(x1), generator=g)[:a.tokens].to(x1.device)
            sub[f'{kind}{bi + 1}'] = cka(x1[sel], x2[sel])
        res['sublayer_in_cka_12'] = sub
        for kind in ('self_attn', 'mlp'):
            vals = [v for k, v in sub.items() if k.startswith(kind)]
            res[f'sublayer_in_cka_12_{kind}_mean'] = sum(vals) / len(vals) if vals else None
        del sub_in
        g = torch.Generator().manual_seed(0)
        X = [torch.cat(v) for v in per_loop]
        pick = torch.randperm(len(X[0]), generator=g)[:a.tokens].to(X[0].device)
        X = [v[pick] for v in X]
        res['core_in'] = {t + 1: dict(cka_vs_1=cka(X[0], X[t]),
                                      cos_vs_1=float(torch.nn.functional.cosine_similarity(X[t].float(), X[0].float(), -1).mean()),
                                      rms=float(X[t].float().pow(2).mean().sqrt())) for t in range(4)}
        # gradient agreement on the shared core weights
        m.train()
        acc, n = dict(full12=0., full13=0., trunc12=0., trunc13=0., shared12=0., shared13=0.), 0
        cos = torch.nn.functional.cosine_similarity

        def shared_cos(u, v):  # R50 review: only the entries that get a gradient at both depths (head3 / bank_qkv)
            k = (u != 0) & (v != 0)
            return float(cos(u[k], v[k], 0)) if bool(k.any()) else float('nan')
        for i in range(0, len(x_ids), a.batch):
            x = rows.batch(x_ids[i:i + a.batch], 'cuda')
            g1, _ = grad_at(m, x, 1)
            for mode, tr in (('full', False), ('trunc', True)):
                g2, _ = grad_at(m, x, 2, tr)
                g3, _ = grad_at(m, x, 3, tr)
                acc[f'{mode}12'] += float(cos(g1, g2, 0))
                acc[f'{mode}13'] += float(cos(g1, g3, 0))
                if tr:
                    acc['shared12'] += shared_cos(g1, g2)
                    acc['shared13'] += shared_cos(g1, g3)
            n += 1
        res['grad_cos_r1_r2'], res['grad_cos_r1_r3'] = acc['full12'] / n, acc['full13'] / n
        res['grad_cos_trunc_r1_r2'], res['grad_cos_trunc_r1_r3'] = acc['trunc12'] / n, acc['trunc13'] / n
        res['grad_cos_trunc_shared_r1_r2'], res['grad_cos_trunc_shared_r1_r3'] = acc['shared12'] / n, acc['shared13'] / n
        if float(m.f.get('udrop', 0.) or 0.) > 0:  # R50 review: the same truncated gradients with the training-only dropout off
            keep_ud, m.f['udrop'], nd, k = m.f['udrop'], 0., dict(a12=0., a13=0.), 0
            try:
                for i in range(0, len(x_ids), a.batch):
                    x = rows.batch(x_ids[i:i + a.batch], 'cuda')
                    g1, _ = grad_at(m, x, 1)
                    nd['a12'] += float(cos(g1, grad_at(m, x, 2, True)[0], 0))
                    nd['a13'] += float(cos(g1, grad_at(m, x, 3, True)[0], 0))
                    k += 1
            finally:
                m.f['udrop'] = keep_ud
            res['grad_cos_trunc_nodrop_r1_r2'], res['grad_cos_trunc_nodrop_r1_r3'] = nd['a12'] / k, nd['a13'] / k
        print(json.dumps(res), flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
