"""Section 4 of docs/DOT_TRANSLATORS_AND_TRUNCATED_BACKPROP_20261218.md: where does a truncated backward window lose
gradient signal?

For a frozen pair-layout DOT checkpoint, fix the forward depth r and, on the same batches, compute the loss gradient
with the last 1 pass, the last 2 passes and all r passes on the gradient path (identical forward values). For each
parameter group (prelude, entrance translator, shared core, exit translator, coda, tied embedding / head) report the
cosine between g_k and g_full and the relative error ||g_full - g_k|| / ||g_full||, summed over the batches.

  python -I scripts/dot_window_gradients.py --rows <rows dir> --run <base> <seed> <arm> [--run ...] [--depth 4]
         [--batches 4 --batch 2] [--device cpu|cuda] [--init]   (--init: the arm's untrained initialisation)
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def group(name):
    if name.startswith(('blocks.0.', 'prelude_extra.')):
        return 'prelude'
    if name.startswith('translators.0.'):
        return 'entrance'
    if name.startswith('translators.1.'):
        return 'exit'
    if name.startswith(('blocks.1.', 'blocks.2.', 'core_extra.')):
        return 'core'
    if name.startswith(('blocks.3.', 'coda_extra.')):
        return 'coda'
    if 'embed' in name:
        return 'embed_head'
    return 'other'


def flat_grads(m, x, path, steps):
    m.zero_grad(set_to_none=True)
    m.train()
    m.train_steps = steps
    try:
        m.token_losses(x, path).mean().backward()
    finally:
        m.train_steps = None
    out = {}
    for n, p in m.named_parameters():
        if p.grad is not None:
            out.setdefault(group(n), []).append(p.grad.detach().float().reshape(-1).cpu())
    return {g: torch.cat(v) for g, v in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--run', nargs=3, action='append', required=True, metavar=('BASE', 'SEED', 'ARM'))
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--batches', type=int, default=4)
    p.add_argument('--batch', type=int, default=2)
    p.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    p.add_argument('--init', action='store_true', help='use the untrained initialisation of the arm (early reference)')
    a = p.parse_args()
    from scripts.local_screen import load as load_rows
    from efficient_llm.warm_order.loop_screen import config_for, make_model, native_path
    rows, ids, _ = load_rows(a.rows)
    cal = ids['calibration']
    for base, seed, arm in a.run:
        torch.manual_seed(int(seed))
        m = make_model(config_for(arm), arm)
        if not a.init:
            state = torch.load(Path(base)/f's{seed}'/arm/'terminal.pt', map_location='cpu', weights_only=False)
            if state['arm'] != arm:
                raise ValueError('checkpoint identity mismatch')
            m.load_state_dict(state['model'])
        m = m.to(a.device)
        r = a.depth
        windows = {'k1': (r - 1, 1), 'k2': (r - 2, 2), 'full': (0, r)}
        acc = {w: {} for w in windows}
        for b in range(a.batches):
            x = rows.batch(cal[b * a.batch:(b + 1) * a.batch], a.device)
            for w, steps in windows.items():
                for g, v in flat_grads(m, x, native_path(arm), steps).items():
                    acc[w][g] = acc[w][g] + v if g in acc[w] else v
        res = dict(arm=arm, seed=int(seed), init=bool(a.init), depth=r, batches=a.batches, groups={})
        for g, full in acc['full'].items():
            row = dict(norm_full=round(float(full.norm()), 6))
            for w in ('k1', 'k2'):
                gk = acc[w].get(g)
                if gk is None:
                    row[w] = dict(cos=None, rel_err=1.0, norm=0.0)
                    continue
                cos = float(torch.dot(gk, full) / (gk.norm() * full.norm() + 1e-30))
                rel = float((full - gk).norm() / (full.norm() + 1e-30))
                row[w] = dict(cos=round(cos, 4), rel_err=round(rel, 4), norm=round(float(gk.norm()), 6))
            res['groups'][g] = row
        print(json.dumps(res), flush=True)
        del m


if __name__ == '__main__':
    main()
