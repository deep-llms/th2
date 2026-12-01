"""How much rank does T's W need? (user, 29 Nov). Post hoc on a trained we-form DOT: replace each translator's W by its
rank-k SVD truncation and score the calibration rows at the native depth. No retraining; the original W is restored
after every case.

  python scripts/t_rank_probe.py --run /disk/thuat/dot_runs_local/l1_20261126/s0/dotpair_rand_inj_lin_si_coda_we_lr14_2x
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True, help='a run dir with terminal.pt (arm and seed from its path)')
    p.add_argument('--rows', type=Path, default=Path('/disk/thuat/dot_data_20261126/local_rows'))
    p.add_argument('--ranks', nargs='+', type=int, default=[0, 4, 16, 64, 128, 256, 384, 512])
    a = p.parse_args()
    from scripts.anchor_long_study import score
    from scripts.local_screen import load
    from efficient_llm.warm_order.loop_screen import config_for, make_model, native_path
    arm = a.run.name
    rows, ids, _ = load(a.rows)
    model = make_model(config_for(arm), arm)
    state = torch.load(a.run/'terminal.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'])
    model = model.cuda().eval()
    cal = ids['calibration']
    path = native_path(arm)

    def nll():
        return float(score(model, rows, cal, {'v': dict(path=path, skip=None)}, 'cuda')['v'].mean())

    ts = list(model.translators)
    original = [t.mlp.weight.detach().clone() for t in ts]
    svd = [torch.linalg.svd(w.double(), full_matrices=False) for w in original]
    out = dict(arm=arm, run=str(a.run), d=original[0].shape[0], full=nll())
    for i, (u, sv, vh) in enumerate(svd):
        energy = (sv ** 2).cumsum(0) / (sv ** 2).sum()
        out[f'T{i}_rank_for_energy'] = {q: int((energy < q).sum()) + 1 for q in (.5, .9, .99)}
        out[f'T{i}_top_singular'] = [round(float(x), 4) for x in sv[:8]]
    cases = {'both': range(len(ts)), 'loop_T_only': [0], 'coda_T_only': [len(ts) - 1]}
    for name, which in cases.items():
        for k in a.ranks:
            with torch.no_grad():
                for i in which:
                    u, sv, vh = svd[i]
                    ts[i].mlp.weight.copy_(((u[:, :k] * sv[:k]) @ vh[:k]).to(original[i].dtype))
            out[f'{name}_rank{k}'] = nll()
            with torch.no_grad():
                for t, w in zip(ts, original):
                    t.mlp.weight.copy_(w)
            print(name, k, round(out[f'{name}_rank{k}'], 4), f"({out[f'{name}_rank{k}'] - out['full']:+.4f})", flush=True)
    (a.run/'t_rank_probe.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: v for k, v in out.items() if not k.startswith(('both_', 'loop_', 'coda_'))}, indent=1))


if __name__ == '__main__':
    main()
