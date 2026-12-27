"""R28 read (temp/council/R28/decision.md): ASOS with per-sample deviations halved vs its replay control, carry28_linked.
Usage: python scripts/r28_analysis.py <batch dir with carry28_asos_s* and carry28_asosrep_s*>
R* = 8 is locked in advance; the fresh set is 880 (summary asos.fresh). No seed is dropped. Gates:
  easy: ASOS pair k1-4 >= 95 at R5 on every seed, and at most 1 point below the replay control at R5 and at R8;
  quad R5 at most 2 points below the replay control (Q = mean quad k9-12);
  depth gain Q_ASOS(8) - max_{r<=5} Q_ASOS(r) and gain over the control Q_ASOS(8) - max_{r<=8} Q_replay(r):
  each with mean >= 5, positive on all three seeds, >= 5 on at least two.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.r27_analysis import Q, load  # noqa: E402

RSTAR = '8'
EASY = (1, 2, 3, 4)


def curves(B, name):
    f = f'{B}/{name}/summary.json'
    if not os.path.exists(f):
        return
    sm = json.load(open(f))
    rows = []
    for e in sm.get('log', []):
        if e['step'] % 1000 == 0 or e['step'] == sm.get('steps'):
            q = e['quick']['calibration']
            rows.append('%d:%.3f/%.0f/%.0f' % (e['step'], e['loss'], 100 * q['4']['1']['pair'], 100 * q['8']['4']['pair']))
    print(f'   curve {name} (step:loss/p1 R4/p4 R8)', ' '.join(rows))


def main(B):
    runs = load(B)
    for s in (4, 5, 6):
        for arm in ('asos', 'asosrep'):
            curves(B, f'carry28_{arm}_s{s}')
        f = f'{B}/carry28_asos_s{s}/asos_diag.json'
        if os.path.exists(f):
            dg = json.load(open(f))
            print(f'   diag s{s} (step: w_last right / wrong, frac right)', ' '.join(
                '%s:%s/%s/%.2f' % (st, '-' if d.get('w_last_right') is None else '%.2f' % d['w_last_right'],
                                   '-' if d.get('w_last_wrong') is None else '%.2f' % d['w_last_wrong'], d.get('frac_right', 0))
                for st, d in sorted(dg.items(), key=lambda x: int(x[0])) if int(st) % 1000 == 0))
    d1, d2, gates = [], [], []
    for s in (4, 5, 6):
        if ('asos', s) not in runs or ('asosrep', s) not in runs:
            print(f'   s{s}: MISSING', [a for a in ('asos', 'asosrep') if (a, s) not in runs])
            continue
        sa, sr = runs[('asos', s)], runs[('asosrep', s)]
        print(f'   s{s}: fresh set {sa["asos"].get("fresh")} / {sr["asos"].get("fresh")}, shrink {sa["asos"].get("shrink")}')
        ma, mr = sa['results']['fresh'], sr['results']['fresh']
        depths = [R for R in ma if R in mr]
        print('      quad k9-12 ASOS  ', ' '.join(f'R{R} {Q(ma, R):5.1f}' for R in depths))
        print('      quad k9-12 replay', ' '.join(f'R{R} {Q(mr, R):5.1f}' for R in depths))
        print('      pair k1-4 ASOS  ', ' '.join(f'R{R} {Q(ma, R, EASY, "pair"):5.1f}' for R in depths))
        print('      pair k1-4 replay', ' '.join(f'R{R} {Q(mr, R, EASY, "pair"):5.1f}' for R in depths))
        own = max(Q(ma, R) for R in ('1', '2', '3', '4', '5'))
        ctl = max(Q(mr, R) for R in depths if int(R) <= int(RSTAR))
        a, b = Q(ma, RSTAR) - own, Q(ma, RSTAR) - ctl
        d1.append(a); d2.append(b)
        e5, e8 = Q(ma, '5', EASY, 'pair'), Q(ma, RSTAR, EASY, 'pair')
        g = dict(easy95=e5 >= 95, easy_vs_ctl=e5 >= Q(mr, '5', EASY, 'pair') - 1 and e8 >= Q(mr, RSTAR, EASY, 'pair') - 1,
                 quad5_vs_ctl=Q(ma, '5') >= Q(mr, '5') - 2)
        gates.append(g)
        print(f'      Q(8) {Q(ma, RSTAR):.1f} | own best R<=5 {own:.1f} -> {a:+.1f} | replay best R<=8 {ctl:.1f} -> {b:+.1f} | gates {g}')
        mf = ma
        print('      ASOS fresh quad by k (k5..k12; R1 2 3 4 5 6 8 10 12):')
        for k in range(5, 13):
            print('        k%-2d' % k, ' '.join('%5.1f' % (100 * (mf[R][str(k)].get('quad') or 0)) for R in ('1', '2', '3', '4', '5', '6', '8', '10', '12') if R in mf))
    if d1:
        ok = lambda d: np.mean(d) >= 5 and min(d) > 0 and sum(x >= 5 for x in d) >= 2
        allg = len(gates) == 3 and all(all(g.values()) for g in gates)
        print(f'\n== R* = {RSTAR} (locked) | mean depth gain {np.mean(d1):+.1f} pass={ok(d1)} | mean gain over replay {np.mean(d2):+.1f} '
              f'pass={ok(d2)} | side gates on all three seeds {allg} | seeds {len(d1)} | '
              f'VERDICT {"PASS" if len(d1) == 3 and ok(d1) and ok(d2) and allg else "FAIL"}')


if __name__ == '__main__':
    main(sys.argv[1])
