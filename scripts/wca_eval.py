"""R52 WCA-DOT evaluation (eval only): NLL on the trainer's measurement rows at block budgets M and block paths.

  python -u scripts/wca_eval.py --rows ROWS --run BASE SEED ARM --out OUT.json [--sweep]
M = 6 / 12 / 18: 1 / 2 / 3 full passes. M = 9: one full pass, T_in, then the path's three blocks. Paths: the arm's trained
paths, the held-out 035 / 145 / 305 / 415, and with --sweep all 20 increasing triples i<j<k plus the 20 swaps j,i,k
(selection on the calibration rows, report on the measurement rows). Non-WCA checkpoints (eqw2) get the path machinery
only (install_wca kind 'eval').
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--run', nargs=3, required=True, metavar=('BASE', 'SEED', 'ARM'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--sweep', action='store_true')
    a = p.parse_args()
    import scripts.loop_screen_study as study
    from efficient_llm.warm_order.adaptation_runtime import measurement_runtime
    from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
    from efficient_llm.warm_order.loop_screen import SPECS, config_for, make_model, native_path
    from scripts.local_screen import load as load_rows
    from scripts.wca_links import install_wca
    base, seed, arm = Path(a.run[0]), int(a.run[1]), a.run[2]
    state = torch.load(base/f's{seed}'/arm/'terminal.pt', map_location='cpu', weights_only=False)
    if state['arm'] != arm:
        raise ValueError('checkpoint identity mismatch')
    model = make_model(config_for(arm), arm)
    model.load_state_dict(state['model'])
    model = model.to('cuda').eval()
    model.passes = SPECS[arm].get('passes', 3)
    if getattr(model, 'wca_kind', None) is None:
        install_wca(model, dict(kind='eval'))
    rows, ids, _ = load_rows(a.rows)
    path = native_path(arm)
    trained = [''.join(map(str, q)) for q in SPECS[arm].get('wca', {}).get('paths', ())]
    held = ['035', '145', '305', '415']
    sweep = []
    if a.sweep:
        for i, j, k in itertools.combinations(range(6), 3):
            sweep += [f'{i}{j}{k}', f'{j}{i}{k}']

    def nll(data, R, pth=None):
        model.eval_mode = dict(steps=R)
        model._wca_eval_path = pth
        try:
            return float(study.score(model, rows, data, {'v': dict(path=path, skip=None)}, 'cuda')['v'].mean())
        finally:
            model.eval_mode = {}
            model._wca_eval_path = None
    res = dict(arm=arm, seed=seed, meas={}, cal={})
    with torch.no_grad(), measurement_runtime('cuda'), anchor_runtime('cuda'):
        for M, R in (('6', 1), ('12', 2), ('18', 3)):
            res['meas'][M] = nll(ids['measurement'], R)
        for q in dict.fromkeys(trained + held + ['135', '315', '024', '204'] + sweep):
            res['meas'][f'9:{q}'] = nll(ids['measurement'], 2, q)
            if a.sweep:
                res['cal'][f'9:{q}'] = nll(ids['calibration'], 2, q)
            print(q, round(res['meas'][f'9:{q}'], 4), flush=True)
    if a.sweep:
        inc = [q for q in sweep if q[0] < q[1]]
        swp = [q for q in sweep if q[0] > q[1]]
        bi = min(inc, key=lambda q: res['cal'][f'9:{q}'])
        bs = min(swp, key=lambda q: res['cal'][f'9:{q}'])
        res['sweep'] = dict(best_increasing=bi, best_swapped=bs, meas_increasing=res['meas'][f'9:{bi}'],
                            meas_swapped=res['meas'][f'9:{bs}'], swapped_minus_increasing=res['meas'][f'9:{bs}'] - res['meas'][f'9:{bi}'])
    print(json.dumps({k: v for k, v in res.items() if k != 'cal'})[:3000], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
