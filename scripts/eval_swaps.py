"""L218 (user, 12 Dec: in a single pass, does swapping W_q / W_k / W_v between layers hurt - for the sandwich DOT and
the plain DOT?): evaluation only. For each DotPair checkpoint, the mean held-out NLL at depth r with every core block
using its pair partner's (B1<->B2, B3<->B4, B5<->B6) q / k / v projections (eval_mode['swap']), against no swap.
  python -I scripts/eval_swaps.py --rows <rows dir> --run <base> <seed> <arm> [--run ...] [--steps 1] [--n_rows 64]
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
    return model.to('cuda').eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--run', nargs=3, action='append', required=True, metavar=('BASE', 'SEED', 'ARM'))
    p.add_argument('--steps', type=int, nargs='+', default=[1])
    p.add_argument('--n_rows', type=int, default=64)
    p.add_argument('--batch', type=int, default=8)
    a = p.parse_args()
    from scripts.local_screen import load as load_rows
    rows, ids, _ = load_rows(a.rows)
    x_ids = ids['measurement'][:a.n_rows]
    for base, seed, arm in a.run:
        m = load_model(base, int(seed), arm)
        res = dict(arm=arm, seed=int(seed), nll={})
        for r in a.steps:
            for sw in (None, 'q', 'k', 'v', 'qk', 'qkv'):
                m.eval_mode = dict(steps=r, **({'swap': sw} if sw else {}))
                tot, n = 0., 0
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    for i in range(0, len(x_ids), a.batch):
                        lo = m.token_losses(rows.batch(x_ids[i:i + a.batch], 'cuda'), None).float()
                        tot += float(lo.sum())
                        n += lo.numel()
                res['nll'][f'r{r}_{sw or "none"}'] = tot / n
        print(json.dumps(res), flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
