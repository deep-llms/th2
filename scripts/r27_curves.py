"""R27 training curves (read-only): when did ASOS s4/s6 stop learning, before or after k3/k4 open?
Usage: python scripts/r27_curves.py <batch dir with carry28_asos*_s*>
Prints, every 500 steps, the training loss and the quick calibration read (256 rows; pair for k1/k2/k4, quad for k8)
at R4 and R8, plus the per-query-slot mean ASOS weights of query 0 from asos_weights.npy.
"""
import glob
import json
import os
import sys

import numpy as np


def cell(q, R, k, key):
    try:
        v = q['calibration'][str(R)][str(k)].get(key)
    except KeyError:
        return '  -  '
    return '%5.1f' % (100 * v) if v is not None else '  -  '


def main(B):
    for d in sorted(glob.glob(f'{B}/carry28_asos*_s*')):
        f = f'{d}/summary.json'
        if not os.path.exists(f):
            continue
        sm = json.load(open(f))
        print(f'== {os.path.basename(d)} steps {sm.get("steps")}')
        print('   step   loss | R4 p1 p2 p4 q8 | R8 p1 p2 p4 q8')
        for e in sm.get('log', []):
            if e['step'] % 500 and e['step'] != sm.get('steps'):
                continue
            q = e.get('quick') or {}
            r4 = ' '.join(cell(q, 4, k, key) for k, key in ((1, 'pair'), (2, 'pair'), (4, 'pair'), (8, 'quad')))
            r8 = ' '.join(cell(q, 8, k, key) for k, key in ((1, 'pair'), (2, 'pair'), (4, 'pair'), (8, 'quad')))
            print(f'   {e["step"]:5d} {e["loss"]:6.3f} | {r4} | {r8}')
        wf = f'{d}/asos_weights.npy'
        if os.path.exists(wf):
            w = np.load(wf)  # (steps, queries, R): batch-mean weight per query slot and pass
            for s in range(0, len(w), 1000):
                print(f'   w q0 step {s:5d}', ' '.join('%.2f' % x for x in w[s:s + 250, 0].mean(0)))


if __name__ == '__main__':
    main(sys.argv[1])
