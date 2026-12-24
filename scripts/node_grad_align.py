"""Gradient alignment between depths of a finished looped fit (24 Dec; evidence for the depth-orthogonal one-loop update).

A one-loop training step moves the weights along g_1 = grad L_1. To first order it changes the loss at depth R by
-eta <g_R, g_1>, so it shrinks the 8 -> 32 gain when <g_8 - g_32, g_1> > 0. The proposed update removes from g_1, tensor
by tensor, its part in span{g_8, g_32} measured on a batch; this script measures, on held-out batches, whether that
projection (built on batch A) also removes the effect on another batch B (the expected effect, not only the batch's).
Training-mode losses with the run's own backprop windows: R = 1 -> (0, 1); R = 8 -> (0, 8); R = 32 -> (24, 8).
CPU only; nothing is trained or written next to the run.
  python scripts/node_grad_align.py --rows ROWS --run RUN_DIR --arm ARM --seed S --batches 4 --rows-per-batch 4 \
      --output OUT.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def groups(model):
    """Parameter -> group name (prelude, loop = core blocks + T_in, readout = T_out + coda + final norm, embed)."""
    g = {}
    for p in model.blocks[0].parameters():
        g[id(p)] = 'prelude'
    for mod in (model.blocks[1], model.blocks[2], *model.core_extra, model.translators[0]):
        for p in mod.parameters():
            g[id(p)] = 'loop'
    for mod in (model.translators[-1], *model.blocks[3:], model.head_output_norm):
        for p in mod.parameters():
            g[id(p)] = 'readout'
    return g


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rows', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--arm', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--batches', type=int, default=4, help='batches; pairs (A, B) are consecutive batches')
    p.add_argument('--rows-per-batch', type=int, default=4)
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    import scripts.loop_screen_study as loop
    from efficient_llm.warm_order.loop_screen import config_for, native_path
    from scripts.local_screen import load
    rows, ids, _ = load(Path(a.rows))
    meas = ids['measurement']
    model = loop.build(config_for(a.arm), a.arm, 'cpu', a.seed)
    state = torch.load(Path(a.run) / 'terminal.pt', map_location='cpu', weights_only=False)
    if state.get('arm') not in (None, a.arm) or state.get('seed') not in (None, a.seed):
        raise SystemExit(f"checkpoint is {state.get('arm')} seed {state.get('seed')}")
    model.load_state_dict(state['model'])
    del state
    path = native_path(a.arm)
    bp = int(model.f.get('backprop', 8))
    windows = {1: (0, 1), 8: (0, min(8, bp) if bp >= 8 else 8), 32: (32 - bp, bp)}
    params = [q for q in model.parameters() if q.requires_grad]
    grp = groups(model)
    names = [grp.get(id(q), 'embed') for q in params]
    model.train()

    def grads(x, R):
        model.train_steps = windows[R]
        try:
            loss = model.token_losses(x, path).mean()
            g = torch.autograd.grad(loss, params, allow_unused=True)
        finally:
            model.train_steps = None
        return float(loss), [torch.zeros_like(q) if t is None else t.detach().float() for q, t in zip(params, g)]

    def proj_basis(gs):
        """Per tensor: orthonormal basis of span{g_8, g_32} (Gram-Schmidt)."""
        out = []
        for i in range(len(params)):
            b = []
            for g in gs:
                u = g[i].clone()
                for v in b:
                    u -= (u * v).sum() * v
                n = u.norm()
                if n > 1e-20:
                    b.append(u / n)
            out.append(b)
        return out

    def project(g, basis):
        o = []
        for gi, b in zip(g, basis):
            v = gi.clone()
            for u in b:
                v -= (v * u).sum() * u
            o.append(v)
        return o

    def dot(x, y, sel=None):
        return float(sum((xi * yi).sum() for xi, yi, n in zip(x, y, names) if sel is None or n == sel))

    res = dict(arm=a.arm, seed=a.seed, rows_per_batch=a.rows_per_batch, windows={str(k): v for k, v in windows.items()},
               pairs=[])
    sels = [None, 'loop', 'prelude', 'readout', 'embed']
    t0 = time.time()
    for b in range(0, a.batches - 1, 2):
        xa = rows.batch(meas[b * a.rows_per_batch:(b + 1) * a.rows_per_batch], 'cpu')
        xb = rows.batch(meas[(b + 1) * a.rows_per_batch:(b + 2) * a.rows_per_batch], 'cpu')
        G = {}
        for tag, x in (('A', xa), ('B', xb)):
            for R in (1, 8, 32):
                G[tag, R] = grads(x, R)
                print(f'batch {b} {tag} R={R} loss {G[tag, R][0]:.4f} {time.time() - t0:.0f}s', flush=True)
        g = {k: v[1] for k, v in G.items()}
        BA = proj_basis([g['A', 8], g['A', 32]])
        g1p = project(g['A', 1], BA)
        row = dict(loss={f'{t}{R}': G[t, R][0] for (t, R) in G})
        for sel in sels:
            key = sel or 'all'
            n1 = dot(g['A', 1], g['A', 1], sel)
            d = {}
            for X, Y in (('A1', 'A8'), ('A1', 'A32'), ('A8', 'A32'), ('A1', 'B1'), ('A1', 'B8'), ('A1', 'B32'), ('A8', 'B8')):
                gx, gy = g[X[0], int(X[1:])], g[Y[0], int(Y[1:])]
                d[f'cos_{X}_{Y}'] = dot(gx, gy, sel) / max((dot(gx, gx, sel) * dot(gy, gy, sel)) ** .5, 1e-30)
            d['frac_g1_removed_by_projection'] = 1 - dot(g1p, g1p, sel) / max(n1, 1e-30)
            # first-order change of each loss per unit step (eta = 1) along -g1 (tilt) and along -P g1 (projected)
            for t in ('A', 'B'):
                for R in (1, 8, 32):
                    d[f'dL_{t}{R}_tilt'] = -dot(g[t, R], g['A', 1], sel)
                    d[f'dL_{t}{R}_proj'] = -dot(g[t, R], g1p, sel)
                d[f'dgap_{t}_tilt'] = d[f'dL_{t}8_tilt'] - d[f'dL_{t}32_tilt']
                d[f'dgap_{t}_proj'] = d[f'dL_{t}8_proj'] - d[f'dL_{t}32_proj']
            row[key] = d
        res['pairs'].append(row)
        print('PAIR', b, json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items() if kk.startswith(('cos_A1', 'frac', 'dgap', 'dL_A1', 'dL_B1'))}
                                     for k, v in row.items() if k in ('all', 'loop')}), flush=True)
        Path(a.output).write_text(json.dumps(res, indent=1))
    print('GRAD_ALIGN_DONE', a.arm, flush=True)


if __name__ == '__main__':
    main()
