"""DOT-WM main read (Codex R57): W vs A vs P on the SAME fresh boards, per-board exact match, paired bootstrap.

For one seed, loads dotwm_{W,A,P}_s{seed}.pt from --dir, draws N fresh Markov sequences of length L (seen edges
only, env.train_batch) from an rng that no training or eval set uses (900_000 + 1000 * L + seed), and scores every arm
on exactly those boards. Reports EM per arm and paired differences with a bootstrap CI over boards.
Eval only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dotwm_env as env  # noqa: E402
import dotwm_pilot as dp  # noqa: E402


def load(arm, seed, d):
    meta = json.loads((d / f'dotwm_{arm}_s{seed}.json').read_text())
    m = dp.WM(arm, ff_shared=meta.get('ff_shared')).cuda()
    m.load_state_dict(torch.load(d / f'dotwm_{arm}_s{seed}.pt', map_location='cuda', weights_only=True))
    m.eval()
    n_params = sum(p.numel() for p in m.parameters())
    assert n_params == meta['params'], (arm, n_params, meta['params'])
    return m, n_params


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--seed', type=int, required=True)
    a.add_argument('--dir', type=Path, default=Path('temp/dotwm_20270101'))
    a.add_argument('--arms', nargs='+', default=['W', 'A', 'P'])
    a.add_argument('--lengths', nargs='+', type=int, default=[4, 8, 12])
    a.add_argument('--n', type=int, default=4096)
    a.add_argument('--boot', type=int, default=10000)
    a.add_argument('--out', type=Path, required=True)
    args = a.parse_args()
    models = {arm: load(arm, args.seed, args.dir) for arm in args.arms}
    res = dict(seed=args.seed, n=args.n, params={k: v[1] for k, v in models.items()}, em={}, diff={})
    brng = np.random.default_rng(12345 + args.seed)
    for L in args.lengths:
        rng = np.random.default_rng(900_000 + 1000 * L + args.seed)
        s, x, k, u = env.train_batch(rng, args.n, L)
        ok = {arm: dp.em(m, s, x, k, u, 'cuda').numpy().astype(np.float64) for arm, (m, _) in models.items()}
        res['em'][f'L{L}'] = {arm: round(100 * float(v.mean()), 2) for arm, v in ok.items()}
        ok_re = {arm: dp.em(m, s, x, k, u, 'cuda', reenc=True).numpy().astype(np.float64) for arm, (m, _) in models.items()}
        res.setdefault('em_reenc', {})[f'L{L}'] = {arm: round(100 * float(v.mean()), 2) for arm, v in ok_re.items()}
        # Codex R57/21: boards where every arm gets every single step right when fed the true state (teacher-forced),
        # then full rollout vs re-encoding on that intersection
        step_ok = {}
        for arm, (m, _) in models.items():
            allok = np.ones(args.n, dtype=bool)
            for t in range(L):
                allok &= dp.em(m, s, x[:, t:t + 2], k[:, t:t + 1], u[:, t:t + 1], 'cuda').numpy().astype(bool)
            step_ok[arm] = allok
        inter = np.logical_and.reduce([step_ok[a_] for a_ in args.arms])
        ni = int(inter.sum())
        rec = dict(n_inter=ni, teacher_forced_all_steps={a_: round(100 * float(step_ok[a_].mean()), 2) for a_ in args.arms})
        if ni > 0:
            si, xi, ki, ui = s[inter], x[inter], k[inter], u[inter]
            cont = {arm: dp.em(m, si, xi, ki, ui, 'cuda').numpy().astype(np.float64) for arm, (m, _) in models.items()}
            reen = {arm: dp.em(m, si, xi, ki, ui, 'cuda', reenc=True).numpy().astype(np.float64) for arm, (m, _) in models.items()}
            rec['cont_em'] = {a_: round(100 * float(v.mean()), 2) for a_, v in cont.items()}
            rec['reenc_em'] = {a_: round(100 * float(v.mean()), 2) for a_, v in reen.items()}
            idi = brng.integers(0, ni, size=(args.boot, ni))
            for i, x1 in enumerate(args.arms):
                for x2 in args.arms[i + 1:]:
                    for nm, dd in (('cont', cont), ('reenc', reen)):
                        dlt = dd[x1] - dd[x2]
                        bs = dlt[idi].mean(1)
                        rec[f'{nm}_{x1}-{x2}'] = dict(mean=round(100 * float(dlt.mean()), 2),
                                                      ci95=[round(100 * float(np.quantile(bs, .025)), 2),
                                                            round(100 * float(np.quantile(bs, .975)), 2)])
        res.setdefault('intersection', {})[f'L{L}'] = rec
        idx = brng.integers(0, args.n, size=(args.boot, args.n))
        for i, x1 in enumerate(args.arms):
            for x2 in args.arms[i + 1:]:
                dlt = ok[x1] - ok[x2]
                bs = dlt[idx].mean(1)
                res['diff'][f'L{L}_{x1}-{x2}'] = dict(mean=round(100 * float(dlt.mean()), 2),
                                                     ci95=[round(100 * float(np.quantile(bs, .025)), 2),
                                                           round(100 * float(np.quantile(bs, .975)), 2)])
                dr = ok_re[x1] - ok_re[x2]
                br = dr[idx].mean(1)
                res['diff'][f'L{L}_reenc_{x1}-{x2}'] = dict(mean=round(100 * float(dr.mean()), 2),
                                                           ci95=[round(100 * float(np.quantile(br, .025)), 2),
                                                                 round(100 * float(np.quantile(br, .975)), 2)])
        print(L, res['em'][f'L{L}'], 'reenc', res['em_reenc'][f'L{L}'], {kk: v for kk, v in res['diff'].items() if kk.startswith(f'L{L}_')}, flush=True)
        print('  inter', json.dumps(res['intersection'][f'L{L}']), flush=True)
    args.out.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
