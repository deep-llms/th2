"""R29 read (temp/council/R29/decision.md): LDAC vs C0-Sphere on carry28_linked, seeds 4-6, fresh set 881.
Usage: python scripts/r29_analysis.py <batch dir with carry28_c0sph_s* and carry28_ldac_s*>
R* in {8, 10, 12, 16}: the highest mean LDAC Q over the three seeds on calibration (878), ties to the smaller R; locked
before the fresh set is read. Q = mean quad k9-12. Pass needs, with no seed dropped:
  depth gain Q_L(R*) - max_{r<=5} Q_L(r) and gain over C0 Q_L(R*) - max_{r<=R*} Q_C0(r): each mean >= 5, positive on all
  three seeds, >= 5 on at least two;
  side gates: Q_L(5) >= Q_C0(5) - 2; pair k1-4 at R5 >= 95 on every seed and >= C0 - 1 at R5 and at R*;
  new-solve count: among the k9-12 quads neither model ever got fully right at R1..R5 (set U), LDAC solves more at R*
  than C0 on at least two seeds.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.r27_analysis import Q  # noqa: E402

GRID = ('8', '10', '12', '16')
HARD = (9, 10, 11, 12)
EASY = (1, 2, 3, 4)
SHALLOW = ('1', '2', '3', '4', '5')


def load(B):
    runs = {}
    for arm in ('c0sph', 'ldac'):
        for s in (4, 5, 6):
            f = f'{B}/carry28_{arm}_s{s}/summary.json'
            if os.path.exists(f):
                runs[(arm, s)] = json.load(open(f))
            else:
                print('MISSING', arm, s)
    return runs


def bits(m, R, ks=HARD):
    return np.array([int(c) for k in ks for c in (m[R][str(k)].get('quadbits') or '')], dtype=int)


def main(B):
    runs = load(B)
    seeds = [s for s in (4, 5, 6) if ('c0sph', s) in runs and ('ldac', s) in runs]
    for (arm, s), sm in sorted(runs.items()):
        m = sm['results']['fresh']
        print(f'== {arm} s{s} fresh {sm.get("fresh")} train {round(sm["train_seconds"])}s r_train {sm["r_train"]} backprop {sm["backprop"]} '
              f'ldac {({k: v for k, v in (sm.get("ldac") or {}).items() if k != "log"}) or None}')
        print('   quad k9-12', ' '.join(f'R{R} {Q(m, R):5.1f}' for R in m))
        print('   quad k5-8 ', ' '.join(f'R{R} {Q(m, R, (5, 6, 7, 8)):5.1f}' for R in m))
        print('   pair k1-4 ', ' '.join(f'R{R} {Q(m, R, EASY, "pair"):5.1f}' for R in m))
        lg = (sm.get('ldac') or {}).get('log') or {}
        if lg:
            print('   ldac log (step: ce / pen)', ' '.join(f'{st}:{v["ce"]:.3f}/{v["pen"]:.3f}' for st, v in sorted(lg.items(), key=lambda x: int(x[0])) if int(st) % 1000 == 0))
    lseeds = [s for s in (4, 5, 6) if ('ldac', s) in runs]
    if not lseeds:
        return
    grid = [R for R in GRID if all(R in runs[('ldac', s)]['results']['calibration'] for s in lseeds)] or ['8']
    cal = {R: np.mean([Q(runs[('ldac', s)]['results']['calibration'], R) for s in lseeds]) for R in grid}
    Rs = max(grid, key=lambda R: (cal[R], -int(R)))
    print(f'\n== R* locked on LDAC calibration (mean of seeds {lseeds}): ' + ' '.join(f'R{R} {v:.1f}' for R, v in cal.items()) + f' -> R* = {Rs}')
    d1, d2, gates, wins = [], [], [], []
    for s in seeds:
        ml, mc = runs[('ldac', s)]['results']['fresh'], runs[('c0sph', s)]['results']['fresh']
        own = max(Q(ml, R) for R in SHALLOW)
        ctl = max(Q(mc, R) for R in mc if int(R) <= int(Rs))
        a, b = Q(ml, Rs) - own, Q(ml, Rs) - ctl
        d1.append(a); d2.append(b)
        g = dict(quad5=Q(ml, '5') >= Q(mc, '5') - 2,
                 easy95=Q(ml, '5', EASY, 'pair') >= 95,
                 easy_vs_c0=Q(ml, '5', EASY, 'pair') >= Q(mc, '5', EASY, 'pair') - 1 and Q(ml, Rs, EASY, 'pair') >= Q(mc, Rs, EASY, 'pair') - 1)
        bl = {R: bits(ml, R) for R in ml}
        bc = {R: bits(mc, R) for R in mc}
        never = (np.stack([bl[R] for R in SHALLOW]).max(0) == 0) & (np.stack([bc[R] for R in SHALLOW]).max(0) == 0)
        nl, nc = int((bl[Rs] * never).sum()), int((bc[Rs] * never).sum())
        wins.append(nl > nc)
        lost = {who: {R: int((bb['5'] * (1 - bb[R])).sum()) for R in ('8', '12', '16') if R in bb and len(bb[R])} for who, bb in (('ldac', bl), ('c0', bc))}
        gates.append(g)
        print(f'   s{s}: Q_L(R*) {Q(ml, Rs):.1f} | own best R<=5 {own:.1f} -> {a:+.1f} | C0 best R<=R* {ctl:.1f} -> {b:+.1f} | R8: L {Q(ml, "8"):.1f} C0 {Q(mc, "8"):.1f}'
              f' | gates {g} | U {int(never.sum())} of {len(never)}: solved at R* L {nl} C0 {nc} | right at R5 then lost {lost}')
    if d1:
        ok = lambda d: np.mean(d) >= 5 and min(d) > 0 and sum(x >= 5 for x in d) >= 2
        allg = len(gates) == 3 and all(all(g.values()) for g in gates)
        nsolve = sum(wins) >= 2
        print(f'\n== R* = {Rs} | mean depth gain {np.mean(d1):+.1f} pass={ok(d1)} | mean gain over C0 {np.mean(d2):+.1f} pass={ok(d2)} | '
              f'side gates {allg} | new-solve wins {sum(wins)}/{len(wins)} pass={nsolve} | seeds {len(d1)} | '
              f'VERDICT {"PASS" if len(d1) == 3 and ok(d1) and ok(d2) and allg and nsolve else "FAIL"}')


if __name__ == '__main__':
    main(sys.argv[1])
