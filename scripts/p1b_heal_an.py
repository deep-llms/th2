"""P1prime healing analysis (set P1B_RUNS=dir). Cal-select LR per (prefix, arm, seed) by AUC of paired_em over steps<=1000, report test f50 / em@500 / em@1000 and paired bootstrap vs reference arm at step 500."""
import json, os, sys, glob
import numpy as np
os.chdir(os.environ.get('P1B_RUNS', '/disk/thuat/efficient_llm/temp/p1b_runs'))
def auc(c):
    ks = sorted(((int(k.split('_')[1]), v['paired_em']) for k, v in c.items() if int(k.split('_')[1]) <= 1000))
    x = np.array([k for k, _ in ks], float); y = np.array([v for _, v in ks])
    return float(((y[1:] + y[:-1]) / 2 * np.diff(x)).sum() / x[-1])
def load(pfx, arm, lr, sp, s):
    f = f'{pfx}_{arm}_lr{lr}_{sp}_s{s}.json'
    return json.load(open(f)) if os.path.exists(f) else None
def pick(pfxs, arm, s, lrs):
    best = None
    for pfx in pfxs:
        for lr in lrs:
            c = load(pfx, arm, lr, 'cal', s); t = load(pfx, arm, lr, 'test', s)
            if c is None or t is None: continue
            a = auc(c['curve'])
            if best is None or a > best[0]: best = (a, lr, t, pfx)
    return best
def boot(a, b, n=2000, seed=0):
    a = np.array(a, float); b = np.array(b, float); d = a - b; r = np.random.default_rng(seed)
    bs = [d[r.integers(0, len(d), len(d))].mean() * 100 for _ in range(n)]
    return d.mean() * 100, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
pfx = sys.argv[1].split(','); arms = sys.argv[2].split(','); ref = sys.argv[3]; lrs = sys.argv[4].split(',')
SEEDS = tuple(int(x) for x in os.environ.get('P1B_SEEDS', '0,1,2').split(','))
for s in SEEDS:
    R = {a: pick(pfx, a, s, lrs) for a in arms}
    line = [f's{s}']
    for a in arms:
        if R[a] is None: line.append(f'{a}: pending'); continue
        au, lr, t, p = R[a]; c = t['curve']
        line.append(f"{a}: lr*{lr} cAUC {au:.1f} f50 {t['first_step_paired_em_ge_50']} em500 {c['heal_500']['paired_em']:.1f} em1000 {c['heal_1000']['paired_em']:.1f}")
    print(' | '.join(line))
    if R.get(ref):
        for a in arms:
            if a == ref or R[a] is None: continue
            m, lo, hi = boot(R[ref][2]['curve']['heal_500']['per_pair_both_correct'], R[a][2]['curve']['heal_500']['per_pair_both_correct'])
            print(f'   {ref} - {a} @500: {m:+.1f} [{lo:+.1f}, {hi:+.1f}]')

# Codex R57/86: primary = ref (DOT) minus the BEST dense arm at step 500, the max over dense arms recomputed inside
# every bootstrap resample of the same pair indices (dense arms = chen_scalar, dense_inject, dense_norm, if present).
DENSE = [a for a in ('chen_scalar', 'dense_inject', 'dense_norm') if a in arms]
if DENSE and ref not in DENSE:
    print('--- primary: %s - max(dense) paired EM @500, max recomputed per bootstrap resample ---' % ref)
    for s in SEEDS:
        R = {a: pick(pfx, a, s, lrs) for a in [ref] + DENSE}
        if any(R[a] is None for a in R):
            print(f's{s}: pending'); continue
        vec = {a: np.array(R[a][2]['curve']['heal_500']['per_pair_both_correct'], float) for a in R}
        n = len(vec[ref]); rng = np.random.default_rng(0)
        point = vec[ref].mean() * 100 - max(vec[a].mean() for a in DENSE) * 100
        best = max(DENSE, key=lambda a: vec[a].mean())
        bs = []
        for _ in range(4000):
            idx = rng.integers(0, n, n)
            bs.append(vec[ref][idx].mean() * 100 - max(vec[a][idx].mean() for a in DENSE) * 100)
        print(f's{s}: {ref} - max dense (point best {best}) @500 = {point:+.1f} [{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}]')

# agy R57/87: cal-selected best dense (cal EM@500 at each arm's LR*), specialist gate >= 90%, pre control at LR 2e-3
print('--- validity + cal-selected rival ---')
for s in SEEDS:
    row = []
    for a in arms:
        f = f'{a}_s{s}.json'
        if os.path.exists(f):
            d = json.load(open(f)); row.append(f"{a}: spec {d.get('specialist_A_3step_single_em')}/{d.get('specialist_B_3step_single_em')} ge90 {d.get('specialists_ge_90_single_em')}")
        pf = f'healpre_{a}_lr2e-3_s{s}.json'
        if os.path.exists(pf):
            row.append(f"pre@500 {json.load(open(pf))['curve']['heal_500']['paired_em']:.1f}")
    o = f'joint_oracle_d6_s{s}.json'
    if os.path.exists(o):
        od = json.load(open(o)); row.append('oracle ' + str({k: v for k, v in od.items() if 'joint' in k and isinstance(v, (int, float, bool))}))
    print(f's{s}: ' + ' | '.join(row))
    D = [a for a in DENSE if pick(pfx, a, s, lrs) is not None]
    if D and pick(pfx, ref, s, lrs) is not None:
        calem = {}
        for a in D:
            au, lr, t, p = pick(pfx, a, s, lrs)
            c = load(p, a, lr, 'cal', s)
            calem[a] = (c['curve']['heal_500']['paired_em'], au)
        riv = max(calem, key=lambda a: calem[a])
        m, lo, hi = boot(pick(pfx, ref, s, lrs)[2]['curve']['heal_500']['per_pair_both_correct'], pick(pfx, riv, s, lrs)[2]['curve']['heal_500']['per_pair_both_correct'])
        print(f'   {ref} - cal-selected dense ({riv}) @500: {m:+.1f} [{lo:+.1f}, {hi:+.1f}]')
