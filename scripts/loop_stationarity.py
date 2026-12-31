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
        m.eval()
        m.eval_mode = dict(steps=4)
        per_loop = [[] for _ in range(4)]
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for i in range(0, len(x_ids), a.batch):
                outs.clear()
                m.hidden(rows.batch(x_ids[i:i + a.batch], 'cuda'))
                loops = outs[:4]  # the first core block runs once per loop
                n0 = loops[0].shape[1]
                res['core_in_len'] = [int(o.shape[1]) for o in loops]
                for t, o in enumerate(loops):
                    if o.shape[1] != n0:  # multires runs later loops on a shorter sequence: nearest-upsample to compare
                        if n0 % o.shape[1]:
                            raise ValueError(f'loop {t + 1} length {o.shape[1]} does not divide {n0}')
                        o = o.repeat_interleave(n0 // o.shape[1], dim=1)
                    per_loop[t].append(o.reshape(-1, o.shape[-1]))
        hook.remove()
        g = torch.Generator().manual_seed(0)
        X = [torch.cat(v) for v in per_loop]
        pick = torch.randperm(len(X[0]), generator=g)[:a.tokens].to(X[0].device)
        X = [v[pick] for v in X]
        res['core_in'] = {t + 1: dict(cka_vs_1=cka(X[0], X[t]),
                                      cos_vs_1=float(torch.nn.functional.cosine_similarity(X[t].float(), X[0].float(), -1).mean()),
                                      rms=float(X[t].float().pow(2).mean().sqrt())) for t in range(4)}
        # gradient agreement on the shared core weights
        m.train()
        acc, n = dict(full12=0., full13=0., trunc12=0., trunc13=0.), 0
        for i in range(0, len(x_ids), a.batch):
            x = rows.batch(x_ids[i:i + a.batch], 'cuda')
            g1, _ = grad_at(m, x, 1)
            for mode, tr in (('full', False), ('trunc', True)):
                g2, _ = grad_at(m, x, 2, tr)
                g3, _ = grad_at(m, x, 3, tr)
                acc[f'{mode}12'] += float(torch.nn.functional.cosine_similarity(g1, g2, 0))
                acc[f'{mode}13'] += float(torch.nn.functional.cosine_similarity(g1, g3, 0))
            n += 1
        res['grad_cos_r1_r2'], res['grad_cos_r1_r3'] = acc['full12'] / n, acc['full13'] / n
        res['grad_cos_trunc_r1_r2'], res['grad_cos_trunc_r1_r3'] = acc['trunc12'] / n, acc['trunc13'] / n
        print(json.dumps(res), flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
