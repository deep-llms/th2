"""R34 DC-full diagnostic read (CPU, numpy only): the outputs of scripts/r34_dc_diag.py for several seeds.
Per depth: NLL and 3-task accuracy of base / dc / draft per seed; pooled paired differences (dc - base, draft - base,
draft - dc) of the 3-task mean with a paired bootstrap 95% CI over items (tasks weighted equally, as
scripts/r19_cap2line.py); per task flips (right -> wrong, wrong -> right) of dc against base and of draft against dc;
mean margin differences per task; LAMBADA accuracy differences.
Usage: python -I scripts/r34_dc_diag_read.py DIR_s4 DIR_s5 DIR_s6
"""
import json
import sys
from pathlib import Path

import numpy as np

T3 = ('hellaswag', 'piqa', 'arc_easy')
PAIRS = (('dc', 'base'), ('draft', 'base'), ('draft', 'dc'))


def load(d, case, R):
    f = Path(d)/f'{case}_r{R}.npz'
    return dict(np.load(f)) if f.exists() else None


def boot(diffs, rng, n=2000):
    m = np.mean([x.mean() for x in diffs])
    bm = [np.mean([x[rng.integers(0, len(x), len(x))].mean() for x in diffs]) for _ in range(n)]
    return 100 * m, 100 * np.quantile(bm, .025), 100 * np.quantile(bm, .975)


def main(dirs):
    rng = np.random.default_rng(7)
    summ = {d: json.loads((Path(d)/'summary.json').read_text())['res'] for d in dirs if (Path(d)/'summary.json').exists()}
    depths = sorted({int(k.split('_r')[1]) for s in summ.values() for k in s})
    for R in depths:
        print(f'== R{R}')
        for d, s in summ.items():
            row = ' | '.join(f'{c} NLL {s[f"{c}_r{R}"]["nll"]:.4f} 3t {100 * s[f"{c}_r{R}"]["acc3"]:.2f} '
                             f'lamb {100 * s[f"{c}_r{R}"]["acc"]["lambada_openai"]:.2f}' for c in ('base', 'dc', 'draft') if f'{c}_r{R}' in s)
            chk = {c: s[f'{c}_r{R}'].get('item_mismatch') for c in ('base', 'dc') if f'{c}_r{R}' in s}
            print(f'  {Path(d).name}: {row} | stored-item mismatches {chk}')
        for a, b in PAIRS:
            per_seed, pooled = [], {t: [] for t in T3 + ('lambada_openai',)}
            flips = {t: [0, 0] for t in T3}
            marg = {t: [] for t in T3 + ('lambada_openai',)}
            for d in summ:
                xa, xb = load(d, a, R), load(d, b, R)
                if xa is None or xb is None:
                    continue
                diffs = [xa[f'{t}_correct'].astype(float) - xb[f'{t}_correct'].astype(float) for t in T3]
                per_seed.append(100 * np.mean([x.mean() for x in diffs]))
                for t in T3 + ('lambada_openai',):
                    pooled[t].append(xa[f'{t}_correct'].astype(float) - xb[f'{t}_correct'].astype(float))
                    marg[t].append(xa[f'{t}_margin'].astype(float) - xb[f'{t}_margin'].astype(float))
                for t in T3:
                    ca, cb = xa[f'{t}_correct'].astype(bool), xb[f'{t}_correct'].astype(bool)
                    flips[t][0] += int((cb & ~ca).sum())
                    flips[t][1] += int((~cb & ca).sum())
            if not per_seed:
                continue
            m, lo, hi = boot([np.concatenate(pooled[t]) for t in T3], rng)
            lam = 100 * np.concatenate(pooled['lambada_openai']).mean()
            print(f'  {a} - {b}: 3-task pooled {m:+.2f} [{lo:+.2f}, {hi:+.2f}] per seed ' + ' '.join(f'{v:+.2f}' for v in per_seed)
                  + f' | LAMBADA {lam:+.2f} | flips right->wrong / wrong->right '
                  + ' '.join(f'{t[:4]} {f[0]}/{f[1]}' for t, f in flips.items())
                  + ' | margin ' + ' '.join(f'{t[:4]} {np.concatenate(v).mean():+.4f}' for t, v in marg.items()))


if __name__ == '__main__':
    main(sys.argv[1:])
