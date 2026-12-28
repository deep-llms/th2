"""R34 (Codex 11): per-quad flips of the PTA carry28 test-time controls against the normal read, from post_eval.json
quadbits (k9-12, fresh set): for each control and depth, quads solved -> lost and lost -> solved.
Usage: python -I scripts/r34_carry_flips.py POST_DIR [POST_DIR ...]   (each holds post_eval.json of --eval-run --post)
"""
import json
import sys
from pathlib import Path


def main(dirs):
    for d in dirs:
        res = json.loads((Path(d)/'post_eval.json').read_text())['res']
        print(f'== {Path(d).name}')
        base = res['base']['fresh']
        for cfg in [c for c in res if c != 'base']:
            row = []
            for R in ('2', '3', '4', '5', '6', '8'):
                if R not in base:
                    continue
                lost = won = tot = 0
                for k in ('9', '10', '11', '12'):
                    a, b = base[R][k]['quadbits'], res[cfg]['fresh'][R][k]['quadbits']
                    lost += sum(x == '1' and y == '0' for x, y in zip(a, b))
                    won += sum(x == '0' and y == '1' for x, y in zip(a, b))
                    tot += len(a)
                row.append(f'R{R} -{lost}/+{won} of {tot}')
            print(f'  {cfg}: ' + ' | '.join(row))


if __name__ == '__main__':
    main(sys.argv[1:])
