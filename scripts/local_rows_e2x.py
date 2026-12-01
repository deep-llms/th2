"""Rows dir for 8x / 16x runs (user, 1 Dec 2026): the E2 row pins unchanged (measurement, calibration, train_s0,
train_s1 copied byte for byte from --base) plus 'train_ext', every single-document E2X row as a global id
(len(E2) + local index), and an 'extension' manifest entry (stem, row counts, data hashes) for local_screen.load.

  python scripts/local_rows_e2x.py --base <root>/local_rows --e2x <root>/dot/e2x/train --out <root>/local_rows_e2x
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from efficient_llm.warm_order.data import Rows, sha
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--e2x', type=Path, required=True, help='E2X stem (without .bin / .starts)')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    manifest = json.loads((a.base/'manifest.json').read_text())
    for name, digest in manifest['files'].items():
        if sha(a.base/f'{name}.npy') != digest:
            raise ValueError('Row pin changed: ' + name)
    e2, e2x = Rows(manifest['stem']), Rows(a.e2x)
    a.out.mkdir(parents=True, exist_ok=False)
    for name in manifest['files']:
        shutil.copyfile(a.base/f'{name}.npy', a.out/f'{name}.npy')
    ext = (e2x.eligible() + len(e2.ids)).astype(np.int64)
    np.save(a.out/'train_ext.npy', ext)
    files = dict(manifest['files'], train_ext=sha(a.out/'train_ext.npy'))
    out = dict(manifest, files=files, extension=dict(
        stem=str(a.e2x), offset=len(e2.ids), rows=len(e2x.ids), eligible=len(ext),
        data_sha256={suffix: sha(str(a.e2x) + suffix) for suffix in ('.bin', '.starts')}))
    (a.out/'manifest.json').write_text(json.dumps(out, indent=1) + '\n')
    print('ROWS_E2X', json.dumps(dict(offset=len(e2.ids), rows=len(e2x.ids), eligible=len(ext), files=files)), flush=True)


if __name__ == '__main__':
    main()
