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


@torch.no_grad()
def mid_reenc(model, s, x, k, u, mid, bs=256):
    """Codex R57/25: roll out `mid` steps, read the board, re-encode it once, continue; return (board at mid correct,
    final correct with the single re-encode)."""
    okm, okf = [], []
    for i in range(0, len(s), bs):
        S, X, K, U = (dp.T(a_[i:i + bs], 'cuda') for a_ in (s, x, k, u))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z, ctx = model.start(S, X[:, 0])
            for t in range(mid):
                z = model.step(z, ctx, K[:, t], U[:, t])
            pm = model.readout(z, ctx).argmax(-1)
            z = dp.n(model.encode(S, pm)[0])
            for t in range(mid, K.shape[1]):
                z = model.step(z, ctx, K[:, t], U[:, t])
            pf = model.readout(z, ctx).argmax(-1)
        okm.append((pm == X[:, mid]).all(-1).cpu())
        okf.append((pf == X[:, -1]).all(-1).cpu())
    return torch.cat(okm).numpy(), torch.cat(okf).numpy().astype(np.float64)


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
        if L == 8:
            mids = {arm: mid_reenc(m, s, x, k, u, 4) for arm, (m, _) in models.items()}
            inter4 = np.logical_and.reduce([mids[a_][0] for a_ in args.arms])
            n4 = int(inter4.sum())
            r4 = dict(n_inter_step4=n4, step4_correct={a_: round(100 * float(mids[a_][0].mean()), 2) for a_ in args.arms})
            if n4 > 0:
                cont4 = {a_: ok[a_][inter4] for a_ in args.arms}
                re4 = {a_: mids[a_][1][inter4] for a_ in args.arms}
                r4['cont_em'] = {a_: round(100 * float(v.mean()), 2) for a_, v in cont4.items()}
                r4['reenc_at4_em'] = {a_: round(100 * float(v.mean()), 2) for a_, v in re4.items()}
                id4 = brng.integers(0, n4, size=(args.boot, n4))
                for i, x1 in enumerate(args.arms):
                    for x2 in args.arms[i + 1:]:
                        for nm, dd in (('cont', cont4), ('reenc_at4', re4)):
                            dlt = dd[x1] - dd[x2]
                            bsm = dlt[id4].mean(1)
                            r4[f'{nm}_{x1}-{x2}'] = dict(mean=round(100 * float(dlt.mean()), 2),
                                                          ci95=[round(100 * float(np.quantile(bsm, .025)), 2),
                                                                round(100 * float(np.quantile(bsm, .975)), 2)])
                        # interaction D = (x1 - x2) continuous - (x1 - x2) re-encoded at step 4, paired per board
                        dd_ = (cont4[x1] - cont4[x2]) - (re4[x1] - re4[x2])
                        bsm = dd_[id4].mean(1)
                        r4[f'D_{x1}-{x2}'] = dict(mean=round(100 * float(dd_.mean()), 2),
                                                  ci95=[round(100 * float(np.quantile(bsm, .025)), 2),
                                                        round(100 * float(np.quantile(bsm, .975)), 2)])
            res['reenc_at_step4_L8'] = r4
            print('  reenc@4', json.dumps(r4), flush=True)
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
