"""Paired downstream comparison between run directories (any bundle / local layout): the 3-task average
(HellaSwag, PIQA, ARC-Easy) arm - reference in percentage points with an item-paired 95% CI (tasks independent,
seeds pooled by concatenating paired items), and LAMBADA separately (it tracks NLL; never averaged in).
  python -I scripts/downstream_pairs.py --pair NAME ARM_DIR[,ARM_DIR...] REF_DIR[,REF_DIR...] [--pair ...] [--tag _r1]
Seeds are paired by position in the two comma lists.
--suite x5 (12 Dec): the five extra pinned tasks (ARC-Challenge, WinoGrande, OpenBookQA, SciQ, BoolQ; item files
*_x5.npz); --suite all8: the 3 tasks + those 5 (LAMBADA still separate). --tag / --ref-tag stay the depth part (_r1).
"""
import argparse
import json
from pathlib import Path

import numpy as np

TASKS = ('hellaswag', 'piqa', 'arc_easy')
X5 = ('arc_challenge', 'winogrande', 'openbookqa', 'sciq', 'boolq')
SUITES = dict(base=TASKS, x5=X5, all8=TASKS + X5)
SHORT = dict(hellaswag='HS', piqa='PIQA', arc_easy='ARC', arc_challenge='ARC-C', winogrande='WG', openbookqa='OBQA',
             sciq='SciQ', boolq='BoolQ')


def items(d, tag, task=''):
    return np.load(Path(d) / f"downstream_items{tag}{'_x5' if task in X5 else ''}.npz")


def paired(arms, refs, tasks, tag, ref_tag):
    means, variances = [], []
    for t in tasks:
        diff = np.concatenate([items(a, tag, t)[f'{t}_correct'].astype(float) - items(r, ref_tag, t)[f'{t}_correct'].astype(float)
                               for a, r in zip(arms, refs)])
        means.append(diff.mean())
        variances.append(diff.var(ddof=1) / len(diff))
    return 100 * float(np.mean(means)), 100 * 1.96 * float(np.sqrt(sum(variances))) / len(tasks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pair', nargs=3, action='append', required=True, metavar=('NAME', 'ARMS', 'REFS'))
    p.add_argument('--tag', default='', help="the arm's item file suffix, e.g. _r1")
    p.add_argument('--ref-tag', default='')
    p.add_argument('--suite', default='base', choices=tuple(SUITES))
    a = p.parse_args()
    tasks = SUITES[a.suite]
    out = []
    for name, arms, refs in a.pair:
        arms, refs = arms.split(','), refs.split(',')
        if len(arms) != len(refs):
            raise SystemExit(f'{name}: seeds do not pair')
        m3, h3 = paired(arms, refs, tasks, a.tag, a.ref_tag)
        per = {t: paired(arms, refs, (t,), a.tag, a.ref_tag)[0] for t in tasks}
        lam = paired(arms, refs, ('lambada_openai',), a.tag, a.ref_tag) if a.suite != 'x5' else (float('nan'), float('nan'))
        ml, hl = lam
        out.append(dict(name=name, seeds=len(arms), suite=a.suite, three_task=m3, ci=h3, per_task=per, lambada=ml, lambada_ci=hl))
        label = {'base': '3-task', 'x5': '5-task', 'all8': '8-task'}[a.suite]
        print(f"{name:44s} n={len(arms)}  {label} {m3:+.2f} ± {h3:.2f}  ("
              + ', '.join(f'{SHORT[t]} {per[t]:+.2f}' for t in tasks) + ')'
              + ('' if a.suite == 'x5' else f'  LAMBADA {ml:+.2f} ± {hl:.2f}'))
    print(json.dumps(out))


if __name__ == '__main__':
    main()
