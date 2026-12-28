"""R34 carry28 read (CPU): Q(R) = mean quad accuracy over k9-12 and pair k1-4, per run, on the calibration and fresh sets.
Usage: python -I scripts/r34_carry_read.py RUN_DIR [RUN_DIR ...]   (each holds summary.json of scripts/dot_carry_pilot.py)
"""
import json
import sys
from pathlib import Path


def main(dirs):
    for d in dirs:
        f = Path(d)/'summary.json'
        if not f.exists():
            print(Path(d).name, 'running')
            continue
        s = json.loads(f.read_text())
        print(f'== {Path(d).name} train {s.get("train_seconds", 0):.0f} s params {s.get("params")}')
        for st in ('calibration', 'fresh'):
            r = s['results'].get(st, {})
            q = {R: 100 * sum((r[R][str(k)]['quad'] or 0) for k in (9, 10, 11, 12)) / 4 for R in r}
            p = {R: 100 * sum(r[R][str(k)]['pair'] for k in (1, 2, 3, 4)) / 4 for R in r}
            print(f'  {st[:5]} Q9-12 ' + ' '.join(f'R{R} {v:.1f}' for R, v in q.items()))
            print(f'  {st[:5]} pair1-4 ' + ' '.join(f'R{R} {v:.1f}' for R, v in p.items()))


if __name__ == '__main__':
    main(sys.argv[1:])
