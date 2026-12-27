"""R27 read (temp/council/R27/decision.md): ASOS vs its replay control on carry28_linked.
Usage: python scripts/r27_analysis.py <batch dir with carry28_asos_s* and carry28_asosrep_s*>
Q(R) = mean quad accuracy on k 9-12. R* in {8, 10, 12, 16} is chosen by ASOS's Q on the seed-4 calibration set and
locked; the fresh set (879) is then scored. Pass needs both differences (ASOS at R* minus its own best R <= 5, and minus
the replay control's best R <= R*) with a mean >= 5, positive on all three seeds and >= 5 on at least two.
"""
import glob
import json
import os
import sys

import numpy as np

HARD = (9, 10, 11, 12)
GRID = ('8', '10', '12', '16')


def load(B):
    runs = {}
    for d in glob.glob(f'{B}/carry28_asos*_s*'):
        if not os.path.isdir(d) or not os.path.exists(f'{d}/summary.json'):
            print('NO_SUMMARY', os.path.basename(d))
            continue
        name = os.path.basename(d)
        arm, s = name.rsplit('_s', 1)
        runs[(arm.replace('carry28_', ''), int(s))] = json.load(open(f'{d}/summary.json'))
    return runs


def Q(m, R, ks=HARD, key='quad'):
    return 100 * float(np.mean([(m[R][str(k)].get(key) or 0) for k in ks]))


def main(B):
    runs = load(B)
    depths = ('1', '2', '3', '4', '5', '6', '8', '10', '12', '16', '24', '32')
    for (arm, s), sm in sorted(runs.items()):
        print(f'== {arm} s{s} train {round(sm["train_seconds"])}s cols {sm.get("cols")} asos {sm.get("asos")}')
        for st in ('fresh', 'measurement'):
            m = sm['results'][st]
            print(f'   {st[:5]} quad k9-12 ', ' '.join(f'R{R} {Q(m, R):5.1f}' for R in depths if R in m))
            print(f'   {st[:5]} quad k5-8  ', ' '.join(f'R{R} {Q(m, R, (5, 6, 7, 8)):5.1f}' for R in depths if R in m))
            print(f'   {st[:5]} pair k1-4  ', ' '.join(f'R{R} {Q(m, R, (1, 2, 3, 4), "pair"):5.1f}' for R in depths if R in m))
        mf = sm['results']['fresh']
        print('   fresh quad by k (rows k5..k12, cols R1..R12):')
        for k in range(5, 13):
            print('     k%-2d' % k, ' '.join('%5.1f' % (100 * (mf[R][str(k)].get('quad') or 0)) for R in ('1', '2', '3', '4', '5', '6', '8', '10', '12') if R in mf))
        mt = sm.get('matched') or {}
        if mt:
            print('   R=k+1 pair', ' '.join('%5.1f' % (100 * mt[f'{k}+1']['pair']) for k in range(1, 13)))
    byk = {}
    for s in (4, 5, 6):
        f = f'{B}/carry28_asos_s{s}/asos_weights_by_k.json'
        if os.path.exists(f):
            byk[s] = json.load(open(f))
            print(f'   ASOS s{s} mean weights by k (passes 1..5):', {k: [round(x, 2) for x in v] for k, v in byk[s].items()})
    if ('asos', 4) not in runs:
        print('NO_ASOS_S4')
        return
    cal = runs[('asos', 4)]['results']['calibration']
    grid = [R for R in GRID if R in cal] or [max(cal, key=int)]
    Rs = max(grid, key=lambda R: (Q(cal, R), -int(R)))
    print(f'\n== locked on ASOS s4 calibration: R* = {Rs} (Q {Q(cal, Rs):.1f}) ==')
    d1, d2 = [], []
    for s in (4, 5, 6):
        if ('asos', s) not in runs or ('asosrep', s) not in runs:
            continue
        ma, mr = runs[('asos', s)]['results']['fresh'], runs[('asosrep', s)]['results']['fresh']
        own = max(Q(ma, R) for R in ('1', '2', '3', '4', '5') if R in ma)
        ctl = max(Q(mr, R) for R in depths if int(R) <= int(Rs) and R in mr)
        a, b = Q(ma, Rs) - own, Q(ma, Rs) - ctl
        d1.append(a); d2.append(b)
        print(f'   s{s}: ASOS Q(R*) {Q(ma, Rs):.1f} | own best R<=5 {own:.1f} -> {a:+.1f} | replay best R<=R* {ctl:.1f} -> {b:+.1f} | '
              f'Q R5 ASOS {Q(ma, "5"):.1f} vs replay {Q(mr, "5"):.1f} | easy k1-4 pair R5 {Q(ma, "5", (1, 2, 3, 4), "pair"):.1f} '
              f'(replay {Q(mr, "5", (1, 2, 3, 4), "pair"):.1f}), R* {Q(ma, Rs, (1, 2, 3, 4), "pair"):.1f} (replay {Q(mr, Rs, (1, 2, 3, 4), "pair"):.1f})')
    if d1:
        ok = lambda d: np.mean(d) >= 5 and min(d) > 0 and sum(x >= 5 for x in d) >= 2
        print(f'   mean own-depth gain {np.mean(d1):+.1f} pass={ok(d1)} | mean gain over replay {np.mean(d2):+.1f} pass={ok(d2)} | seeds {len(d1)}')


if __name__ == '__main__':
    main(sys.argv[1])
