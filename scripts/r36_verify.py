"""R36: verify the downloaded files against resources/r36_data_manifest.json (size, and sha256 for LFS files or the git
blob sha1 for small non-LFS files). Writes a JSON report. CPU only.
  python -I scripts/r36_verify.py --manifest resources/r36_data_manifest.json --out REPORT.json
"""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    m = json.loads(a.manifest.read_text())
    rep, bad = [], 0
    for f in m['files']:
        dest = Path(f['dest'])
        if dest.is_dir():  # a #d destination may be a directory holding the file
            inner = [x for x in dest.iterdir() if x.is_file()]
            dest = inner[0] if len(inner) == 1 else dest
        r = dict(path=f['path'], dest=str(dest), exists=dest.is_file())
        if r['exists']:
            r['size'] = dest.stat().st_size
            r['size_ok'] = r['size'] == f['size']
            if f.get('sha256'):
                h = hashlib.sha256()
                with dest.open('rb') as fh:
                    for b in iter(lambda: fh.read(16 << 20), b''):
                        h.update(b)
                r['sha_ok'] = h.hexdigest() == f['sha256']
            else:
                data = dest.read_bytes()
                r['sha_ok'] = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest() == f['git_oid']
        ok = r['exists'] and r.get('size_ok') and r.get('sha_ok')
        bad += not ok
        rep.append(r)
    a.out.write_text(json.dumps(dict(files=len(rep), bad=bad, report=rep), indent=1) + '\n')
    print('VERIFIED', len(rep), 'files, bad', bad)
    for r in rep:
        if not (r['exists'] and r.get('size_ok') and r.get('sha_ok')):
            print('BAD', r)


if __name__ == '__main__':
    main()
