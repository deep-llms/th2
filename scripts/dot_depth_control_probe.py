"""Idea 2 of docs/DOT_TRAINING_AT_TWO_DEPTHS_20261220.md on a deep-trained checkpoint: how much does the per-group
gradient change between loop 3 and loop 32 vary across groups of sequences?

For a frozen checkpoint, split the first `groups x rows_per_group` calibration rows into groups. For each group g and
each depth r, take the gradient a_{r,g} of the mean language-modelling loss at depth r (training forward with
train_steps = (max(0, r - window), min(r, window)), no optimizer). Accumulate, per parameter group key, the centered
Gram matrix over depths

    G[i, j] = sum_g <a_{i,g} - mean_g a_i, a_{j,g} - mean_g a_j>

without storing every vector: G = S - <sum_g a_i, sum_g a_j> / n_groups with S[i, j] = sum_g <a_{i,g}, a_{j,g}>.
Output rows are compatible with docs/results/dot_depth_control_20261220/check.py (keys 'core' and 'all').
CPU only, read-only on the checkpoint.

  python -I scripts/dot_depth_control_probe.py --rows <rows_dir> --ckpt <terminal.pt> --arm <arm> --seed <s> \
      --out <jsonl> [--window 2 --depths 1 2 3 8 32 --groups 8 --rows_per_group 4 --length 96]
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def keys_of(model):
    core = {id(p) for b in (model.blocks[1], model.blocks[2], *model.core_extra) for p in b.parameters()}
    out = {'core': [], 'all': []}
    for name, p in model.named_parameters():
        out['all'].append(p)
        if id(p) in core:
            out['core'].append(p)
    return out


def flat(params):
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1).double() for p in params])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', type=Path, required=True)
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--window', type=int, default=2)
    ap.add_argument('--depths', type=int, nargs='+', default=[1, 2, 3, 8, 32])
    ap.add_argument('--groups', type=int, default=8)
    ap.add_argument('--rows_per_group', type=int, default=4)
    ap.add_argument('--length', type=int, default=96)
    a = ap.parse_args()
    from scripts.local_screen import load
    from efficient_llm.warm_order.loop_screen import config_for, make_model, native_path
    rows, ids, _ = load(a.rows)
    torch.manual_seed(a.seed)
    m = make_model(config_for(a.arm), a.arm)
    st = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    if st.get('arm') not in (None, a.arm):
        raise ValueError('checkpoint identity mismatch')
    m.load_state_dict(st['model'])
    m.train()
    path = native_path(a.arm)
    keys = keys_of(m)
    sel = [int(i) for i in ids['calibration'][32:32 + a.groups * a.rows_per_group]]
    D = len(a.depths)
    S = {k: torch.zeros(D, D, dtype=torch.float64) for k in keys}
    sums = {k: [None] * D for k in keys}
    for g in range(a.groups):
        x = rows.batch(sel[g * a.rows_per_group:(g + 1) * a.rows_per_group], 'cpu')[:, :a.length]
        vec = {k: [] for k in keys}
        for r in a.depths:
            m.zero_grad(set_to_none=True)
            m.train_steps = (max(0, r - a.window), min(r, a.window))
            m.token_losses(x, path).mean().backward()
            m.train_steps = None
            for k in keys:
                vec[k].append(flat(keys[k]))
        for k in keys:
            V = torch.stack(vec[k])
            S[k] += V @ V.T
            for i in range(D):
                sums[k][i] = V[i].clone() if sums[k][i] is None else sums[k][i] + V[i]
        print(f'group {g + 1}/{a.groups} done', flush=True)
    grams = {}
    for k in keys:
        T = torch.stack(sums[k])
        grams[k] = (S[k] - T @ T.T / a.groups).tolist()
    row = dict(probe=a.ckpt.parent.parent.parent.name, window=a.window, seed=a.seed, arm=a.arm, depths=a.depths,
               group_count=a.groups, length=a.length, rows=sel, grams=grams)
    with a.out.open('a') as f:
        print(json.dumps(row), file=f)
    print('WROTE', a.out, flush=True)


if __name__ == '__main__':
    main()
