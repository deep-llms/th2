"""Paired downstream comparison between run directories (any bundle / local layout): the 3-task average
(HellaSwag, PIQA, ARC-Easy) arm - reference in percentage points with an item-paired 95% CI (tasks independent,
seeds pooled by concatenating paired items), and LAMBADA separately (it tracks NLL; never averaged in).
  python -I scripts/downstream_pairs.py --pair NAME ARM_DIR[,ARM_DIR...] REF_DIR[,REF_DIR...] [--pair ...] [--tag _r1]
Seeds are paired by position in the two comma lists.
"""
import argparse
import json
from pathlib import Path

import numpy as np

TASKS = ('hellaswag', 'piqa', 'arc_easy')


def items(d, tag):
    return np.load(Path(d) / f'downstream_items{tag}.npz')


def paired(arms, refs, tasks, tag, ref_tag):
    means, variances = [], []
    for t in tasks:
        diff = np.concatenate([items(a, tag)[f'{t}_correct'].astype(float) - items(r, ref_tag)[f'{t}_correct'].astype(float)
                               for a, r in zip(arms, refs)])
        means.append(diff.mean())
        variances.append(diff.var(ddof=1) / len(diff))
    return 100 * float(np.mean(means)), 100 * 1.96 * float(np.sqrt(sum(variances))) / len(tasks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pair', nargs=3, action='append', required=True, metavar=('NAME', 'ARMS', 'REFS'))
    p.add_argument('--tag', default='', help="the arm's item file suffix, e.g. _r1")
    p.add_argument('--ref-tag', default='')
    a = p.parse_args()
    out = []
    for name, arms, refs in a.pair:
        arms, refs = arms.split(','), refs.split(',')
        if len(arms) != len(refs):
            raise SystemExit(f'{name}: seeds do not pair')
        m3, h3 = paired(arms, refs, TASKS, a.tag, a.ref_tag)
        per = {t: paired(arms, refs, (t,), a.tag, a.ref_tag)[0] for t in TASKS}
        ml, hl = paired(arms, refs, ('lambada_openai',), a.tag, a.ref_tag)
        out.append(dict(name=name, seeds=len(arms), three_task=m3, ci=h3, per_task=per, lambada=ml, lambada_ci=hl))
        print(f"{name:44s} n={len(arms)}  3-task {m3:+.2f} ± {h3:.2f}  (HS {per['hellaswag']:+.2f}, PIQA {per['piqa']:+.2f},"
              f" ARC {per['arc_easy']:+.2f})  LAMBADA {ml:+.2f} ± {hl:.2f}")
    print(json.dumps(out))


if __name__ == '__main__':
    main()
