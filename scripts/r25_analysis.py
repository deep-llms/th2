"""R25 phase-1 read (temp/council/R25/decision.md, 03_claude_round2.md): DC-DOT and VPub on carry16_linked.
Usage: python scripts/r25_analysis.py <batch dir with carryL_* runs and vhold_c0_* evaluations>
Pair accuracy = both members of a counterfactual pair right; bootstrap resamples whole quads (paired across arms: the
evaluation sets are seeded, so quad i is the same problem for every arm of a seed).
"""
import glob
import json
import os
import sys

import numpy as np

GROUPS = {'k1-2': (1, 2), 'k1-4': (1, 2, 3, 4), 'k5-8': (5, 6, 7, 8), 'k9-12': (9, 10, 11, 12)}
HARD = ('k5-8', 'k9-12')
RSTAR = ('8', '10', '12')
ARMS = ('c0', 'dcfull', 'dcexit', 'dcshared', 'vpub', 'vgen', 'vperm', 'lastread')
rng = np.random.default_rng(0)


def load(B):
    runs = {}
    for d in glob.glob(f'{B}/carryL_*'):
        if not os.path.isdir(d):
            continue
        f = f'{d}/summary.json'
        if not os.path.exists(f):
            print('NO_SUMMARY', os.path.basename(d))
            continue
        name = os.path.basename(d)[len('carryL_'):]
        arm, seed = name.rsplit('_s', 1)
        runs[(arm, int(seed))] = json.load(open(f))
    return runs


def acc(m, R, g, key='pair'):
    return 100 * float(np.mean([(m[R][str(k)].get(key) or 0) for k in GROUPS[g]]))


def bits(m, R, g):
    return np.concatenate([np.array([int(c) for c in m[R][str(k)]['pairbits']]) for k in GROUPS[g]])


def boot(diffs):
    d = np.concatenate(diffs).astype(float)
    idx = rng.integers(0, len(d), (2000, len(d)))
    bs = d[idx].mean(1)
    return 100 * d.mean(), 100 * np.quantile(bs, .025), 100 * np.quantile(bs, .975)


def main(*Bs):
    runs, B = {}, Bs[0]
    for b in Bs:  # several batch folders (e.g. seeds 4 / 5 and the seed-6 batch) merged by (arm, seed)
        runs.update(load(b))
    seeds = sorted({s for _, s in runs})
    depths = ('1', '2', '4', '6', '8', '10', '12', '16', '32')
    print('== pair accuracy (%), measurement set; train seconds ==')
    for (arm, s), sm in sorted(runs.items(), key=lambda x: (ARMS.index(x[0][0]) if x[0][0] in ARMS else 99, x[0][1])):
        m = sm['results']['measurement']
        print(f'{arm:9s} s{s} t={round(sm["train_seconds"])}s r_train={sm["r_train"]} dc={sm.get("dc")} vpub={sm.get("vpub")}')
        for g in GROUPS:
            print('   %-6s' % g, ' '.join('R%s %5.1f' % (R, acc(m, R, g)) for R in depths if R in m))
        for g in HARD:  # Gemini R26: quad = G, K and both broken-middle controls right (no table-sum shortcut)
            print('   quad %-6s' % g, ' '.join('R%s %5.1f' % (R, acc(m, R, g, 'quad')) for R in depths if R in m))
        if sm.get('phase_div'):
            print('   phase_div', {R: {k: round(v, 4) for k, v in d.items()} for R, d in sm['phase_div'].items()})
        if sm.get('gate_profile'):
            gp = sm['gate_profile'].get('8', {})
            print('   gate R8 per pass (layer: mean all / prefix / query):',
                  {t: [(r['layer'], round(float(np.mean(r['all'])), 3), round(float(np.mean(r['prefix'])), 3),
                        round(float(np.mean(r['query'])), 3)) for r in rows] for t, rows in gp.items()})
    if ('c0', 4) not in runs:
        print('NO_C0_S4: rules not evaluated')
        return
    vh = {}
    for b in Bs:
        vh.update(load_vhold(b))
    for A, controls, beyond in (('dcfull', ('c0', 'dcexit', 'dcshared'), '4'), ('vpub', ('c0', 'vgen', 'vperm'), '6')):
        if (A, 4) not in runs:
            continue
        cal_a, cal_c = runs[(A, 4)]['results']['calibration'], runs[('c0', 4)]['results']['calibration']
        g, Rs = max(((g, R) for g in HARD for R in RSTAR), key=lambda gr: acc(cal_a, gr[1], gr[0]) - acc(cal_c, gr[1], gr[0]))
        print(f'\n== {A}: locked on s4 calibration (max {A} - C0): group {g}, R* {Rs} ==')
        for X in controls + (('vhold',) if A == 'vpub' else ()):
            per, diffs = [], []
            for s in seeds:
                if (A, s) not in runs:
                    continue
                ma = runs[(A, s)]['results']['measurement']
                if X == 'vhold':
                    if s not in vh:
                        continue
                    mcal = max(vh[s], key=lambda mm: acc(vh[s][mm]['calibration'], Rs, g))
                    mx = vh[s][mcal]['measurement']
                    tag = f'vhold(m{mcal})'
                else:
                    if (X, s) not in runs:
                        continue
                    mx, tag = runs[(X, s)]['results']['measurement'], X
                per.append('s%d %+.1f' % (s, acc(ma, Rs, g) - acc(mx, Rs, g)))
                diffs.append(bits(ma, Rs, g) - bits(mx, Rs, g))
            if diffs:
                mu, lo, hi = boot(diffs)
                print(f'   {A} - {tag:12s} at {g} R{Rs}: {" | ".join(per)} | pooled {mu:+.1f} [{lo:+.1f}, {hi:+.1f}]')
        for s in seeds:
            if (A, s) not in runs or ('c0', s) not in runs:
                continue
            ma, mc = runs[(A, s)]['results']['measurement'], runs[('c0', s)]['results']['measurement']
            within = max(acc(ma, R, g) for R in ma if int(R) <= int(beyond))
            print(f'   s{s}: {A} R{Rs} - own best R<={beyond} = {acc(ma, Rs, g) - within:+.1f}; '
                  f'own best R<=6 = {acc(ma, Rs, g) - max(acc(ma, R, g) for R in ma if int(R) <= 6):+.1f}; '
                  f'easy k1-4: R6 {acc(ma, "6", "k1-4") - acc(mc, "6", "k1-4"):+.1f}, R{Rs} {acc(ma, Rs, "k1-4") - acc(mc, Rs, "k1-4"):+.1f} vs C0; '
                  f'k1-2 R1 {acc(ma, "1", "k1-2"):.1f} (C0 {acc(mc, "1", "k1-2"):.1f}), R2 {acc(ma, "2", "k1-2"):.1f} (C0 {acc(mc, "2", "k1-2"):.1f})')
            if A == 'dcfull' and ('lastread', s) in runs:
                ml = runs[('lastread', s)]['results']['measurement']
                print(f'      Pareto: {A} R8 {g} {acc(ma, "8", g):.1f} vs 0.85 x lastread {0.85 * acc(ml, "8", g):.1f}; '
                      f'C0 R8 {acc(mc, "8", g):.1f}')


def load_vhold(B):
    out = {}
    for d in glob.glob(f'{B}/vhold_c0_s*_m*'):
        f = f'{d}/post_eval.json'
        if not os.path.exists(f):
            continue
        name = os.path.basename(d)
        s, m = int(name.split('_s')[1].split('_m')[0]), int(name.split('_m')[1])
        out.setdefault(s, {})[m] = json.load(open(f))['res']['vhold']
    return out


if __name__ == '__main__':
    main(*sys.argv[1:])
