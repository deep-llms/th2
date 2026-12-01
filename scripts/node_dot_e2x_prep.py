"""Prepare the E2X continuation and its rows dir on the GPU node (user, 1 Dec 2026: 8x / 16x token runs), CPU only.

Inputs: the controller `#d` downloads of DCLM shards 20..49 under --root/raw/dclm (each destination a file or a
directory holding that one file), and the node's existing E2 preparation under --root/norm (shards 0..19 tokenized
with receipts, dot/e2, local_rows; scripts/node_dot_data_prep.py). Stages, each recorded in <out>/status.json:
  resolve  locate the 30 new shards and symlink them into <root>/norm/raw/dclm
  verify   SHA256 and size of each new shard against the pinned recipe
  e2x      scripts/local_dot_e2x_build.py on <root>/norm; its proof must equal the local build
           (resources/dot_e2x_expected_20261201.json), so node and local runs read identical E2X rows
  rows     scripts/local_rows_e2x.py -> <root>/norm/local_rows_e2x; every row-array SHA must equal the local pins
  python scripts/node_dot_e2x_prep.py --root /mnt/local/_data/deep-llms_th2/dot_data_20261128 --out <status dir>
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.node_dot_data_prep import RECIPE, Status, resolve, run, sha  # noqa: E402

EXPECTED = ROOT/'resources/dot_e2x_expected_20261201.json'
FIRST, LAST = 20, 49


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--stages', nargs='+', default=['resolve', 'verify', 'e2x', 'rows'])
    p.add_argument('--workers', type=int, default=20)
    p.add_argument('--python', default=sys.executable, help='training env interpreter')
    a = p.parse_args()
    status = Status(a.out)
    recipe = json.loads(RECIPE.read_text())
    want = json.loads(EXPECTED.read_text())
    shards = recipe['corpora']['dclm']['files'][FIRST:LAST + 1]
    norm = a.root/'norm'
    expected = {f"raw/dclm/{s['index']:05d}.parquet": (s['sha256'], s['bytes']) for s in shards}
    try:
        if 'resolve' in a.stages:
            found = {}
            for rel in expected:
                src = resolve(a.root/rel)
                dst = norm/rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.is_symlink() and dst.resolve() != src.resolve():
                    raise ValueError(f'{dst} already points elsewhere')
                if not dst.exists():
                    dst.symlink_to(src)
                found[rel] = str(src.relative_to(a.root))
            status.set('resolve', ok=True, files=len(found))
        if 'verify' in a.stages:
            bad = [rel for rel, (digest, size) in expected.items()
                   if (norm/rel).resolve().stat().st_size != size or sha((norm/rel).resolve()) != digest]
            if bad:
                raise ValueError(f'hash/size mismatch: {bad}')
            status.set('verify', ok=True, files=len(expected))
        if 'e2x' in a.stages:
            rc = run([a.python, '-u', 'scripts/local_dot_e2x_build.py', '--root', norm, '--shards', LAST + 1,
                      '--tokens', want['tokens'], '--workers', a.workers], a.out/'e2x.log')
            built = norm/'dot/e2x_build.json'
            proof = json.loads(built.read_text())['proof'] if built.is_file() else {}
            if rc or proof != want['proof']:
                raise ValueError(f'E2X build differs from the local build (rc {rc}); see e2x.log')
            status.set('e2x', ok=True, proof=proof)
        if 'rows' in a.stages:
            rows = norm/'local_rows_e2x'
            rc = run([a.python, '-u', 'scripts/local_rows_e2x.py', '--base', norm/'local_rows', '--e2x',
                      norm/'dot/e2x/train', '--out', rows], a.out/'rows.log')
            got = json.loads((rows/'manifest.json').read_text()) if (rows/'manifest.json').is_file() else {}
            if rc or got.get('files') != want['files'] or got.get('extension', {}).get('data_sha256') != want['data_sha256']:
                raise ValueError(f'E2X row pins differ from the local pins (rc {rc})')
            status.set('rows', ok=True, files=got['files'])
    except Exception as e:
        status.set('failed', ok=False, error=f'{type(e).__name__}: {e}')
        raise
    (a.out/'complete.json').write_text(json.dumps(dict(ok=True, stages=a.stages, root=str(a.root)), indent=1) + '\n')
    print('NODE_E2X_PREP_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
