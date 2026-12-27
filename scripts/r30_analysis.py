"""R30 read (temp/council/R30/decision.md): DC-DOT on M3 + sph1 at d768, paired by seed with the M3 + sph1 base.
Usage: python scripts/r30_analysis.py RUN_ROOT [RUN_ROOT ...]   (directories holding s<seed>/<arm>/summary.json, e.g. the
node's <batch>/run or an extracted compact pack; the first match of a (seed, arm) wins)

GO (i): mean dNLL r1 <= -0.010, negative on all three seeds, and dNLL <= +0.002 at every depth r4..r16;
        the LAMBADA r1 >= +0.8 route only with dNLL r1 <= -0.005 and the paired 95% CI lower bound > 0.
GO (ii): dNLL r1 <= +0.003 and dNLL r8 and r16 <= -0.006 (means), negative on all three seeds, 3-task r8 paired CI >= 0.
Always: within-model gains 4 -> 32 and 8 -> 32, r32 not worse than the base by more than 0.01, train time ratio (<= 1.03).
Controls (DC-shared, DC-exit): DC-full minus each control, mean over the available seeds, at least 50% of the GO margin on
the winning metric (r1: -0.005; r8 and r16: -0.003; LAMBADA r1: +0.4) and better on >= 2/3 seeds.
"""
import glob
import json
import os
import sys

import numpy as np

P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
ARMS = dict(base='tr_m2b2_sph1_eqt_2x', dc='tr_m2b2_sph1_dc_eqt_2x', dcsh='tr_m2b2_sph1_dcsh_eqt_2x', dcex='tr_m2b2_sph1_dcex_eqt_2x')
DEPTHS = ('r1', 'r2', 'r3', 'r4', 'r6', 'r8', 'r16', 'r32')
NATIVE = 'r2'  # the M3 arms evaluate natively at mean_recurrence = 2 passes; summary.json stores that depth as 'native'
T3 = ('hellaswag', 'piqa', 'arc_easy')


def find(roots):
    runs = {}
    for root in roots:
        for f in sorted(glob.glob(f'{root}/s*/*/summary.json')):
            d = os.path.dirname(f)
            seed, name = int(os.path.basename(os.path.dirname(d))[1:]), os.path.basename(d).replace(P, '')
            for key, arm in ARMS.items():
                if name.split('__')[0] == arm and (seed, key) not in runs:
                    runs[(seed, key)] = d
    return runs


def nll(d):
    s = json.load(open(f'{d}/summary.json'))
    n = dict(s['nll'])
    if NATIVE not in n and 'native' in n:
        n[NATIVE] = n['native']
    return n, s.get('train_seconds')


def ds_pair(da, db, R, rng):
    fa, fb = f'{da}/downstream_items_r{R}.npz', f'{db}/downstream_items_r{R}.npz'
    if not (os.path.exists(fa) and os.path.exists(fb)):
        return None
    a, b = np.load(fa), np.load(fb)
    diffs = [a[f'{t}_correct'].astype(float) - b[f'{t}_correct'].astype(float) for t in T3]
    m = np.mean([x.mean() for x in diffs])
    bm = [np.mean([x[rng.integers(0, len(x), len(x))].mean() for x in diffs]) for _ in range(2000)]
    dl = a['lambada_openai_correct'].astype(float) - b['lambada_openai_correct'].astype(float)
    bl = [dl[rng.integers(0, len(dl), len(dl))].mean() for _ in range(2000)]
    return dict(t3=100 * m, t3_lo=100 * np.quantile(bm, .025), t3_hi=100 * np.quantile(bm, .975),
                lam=100 * dl.mean(), lam_lo=100 * np.quantile(bl, .025), lam_hi=100 * np.quantile(bl, .975))


def main(roots):
    runs = find(roots)
    rng = np.random.default_rng(7)
    seeds = sorted({s for s, _ in runs})
    for (s, key), d in sorted(runs.items()):
        n, t = nll(d)
        print(f'== {key} s{s} train {round(t or 0)} s | NLL', ' '.join(f'{k} {n[k]:.4f}' for k in DEPTHS if k in n),
              f'| gain 4->32 {n["r4"] - n["r32"]:+.4f} 8->32 {n["r8"] - n["r32"]:+.4f}' if all(k in n for k in ('r4', 'r8', 'r32')) else '')
    delta = {}  # (arm, seed) -> {depth: arm minus base}
    for key in ('dc', 'dcsh', 'dcex'):
        for s in seeds:
            if (s, key) in runs and (s, 'base') in runs:
                (na, ta), (nb, tb) = nll(runs[(s, key)]), nll(runs[(s, 'base')])
                delta[(key, s)] = {k: na[k] - nb[k] for k in DEPTHS if k in na and k in nb}
                ds = {R: ds_pair(runs[(s, key)], runs[(s, 'base')], R, rng) for R in (1, 2, 4, 8, 16, 32)}
                print(f'   {key} - base s{s}: ' + ' '.join(f'{k} {v:+.4f}' for k, v in delta[(key, s)].items())
                      + f' | time ratio {ta / tb:.3f}' if ta and tb else '')
                for R, r in ds.items():
                    if r:
                        print(f'      DS r{R}: 3-task {r["t3"]:+.2f} [{r["t3_lo"]:+.2f}, {r["t3_hi"]:+.2f}]  LAMBADA {r["lam"]:+.2f} [{r["lam_lo"]:+.2f}, {r["lam_hi"]:+.2f}]')
    dseeds = [s for s in seeds if ('dc', s) in delta]
    if not dseeds:
        print('NO_DC_PAIRS')
        return
    mean = lambda key, k, ss: float(np.mean([delta[(key, s)][k] for s in ss]))
    allneg = lambda key, k, ss: all(delta[(key, s)][k] < 0 for s in ss)
    go1 = (mean('dc', 'r1', dseeds) <= -.010 and allneg('dc', 'r1', dseeds)
           and all(mean('dc', k, dseeds) <= .002 for k in ('r4', 'r6', 'r8', 'r16') if k in delta[('dc', dseeds[0])]))
    go2 = (mean('dc', 'r1', dseeds) <= .003 and all(mean('dc', k, dseeds) <= -.006 and allneg('dc', k, dseeds) for k in ('r8', 'r16')))
    print(f'\n== DC-full vs base over seeds {dseeds}: mean dNLL ' + ' '.join(f'{k} {mean("dc", k, dseeds):+.4f}' for k in DEPTHS if k in delta[('dc', dseeds[0])])
          + f' | GO (i) NLL route {go1} | GO (ii) {go2} (the 3-task r8 CI and LAMBADA route: read the DS lines) | seeds {len(dseeds)}/3')
    for ctl in ('dcsh', 'dcex'):
        cs = [s for s in dseeds if (ctl, s) in delta]
        if not cs:
            continue
        diff = {k: [delta[('dc', s)][k] - delta[(ctl, s)][k] for s in cs] for k in ('r1', 'r8', 'r16')}
        print(f'   DC-full - {ctl} (seeds {cs}): ' + ' '.join(f'{k} mean {np.mean(v):+.4f} better on {sum(x < 0 for x in v)}/{len(v)}' for k, v in diff.items())
              + f' | margin (i) r1 <= -0.005: {np.mean(diff["r1"]) <= -.005} | margin (ii) r8 and r16 <= -0.003: {np.mean(diff["r8"]) <= -.003 and np.mean(diff["r16"]) <= -.003}')


if __name__ == '__main__':
    main(sys.argv[1:])
