#1 +20+a
#th2-gepj-dot-l216-partial-bundle-20261212-a01
set -uo pipefail
printf 'L216 PARTIAL RESULT BUNDLE a01 (reads finished runs, writes new tar files under the batch out dir only; never signals a process)\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l216_20261212
dst=$out/partial_a01
test -e "$dst" && { echo PARTIAL_EXISTS; ls -la "$dst"; sha256sum "$dst"/*.tar.gz; exit 0; }
mkdir -p "$dst"
python3 - "$out/run" "$dst" <<'PY'
import hashlib, sys, tarfile
from pathlib import Path
base, dst = Path(sys.argv[1]), Path(sys.argv[2])
names = ('summary.json', 'terminal.json', 'calibration.jsonl', 'downstream_scores.json', 'downstream_scores_r1.json')
runs = [r for r in sorted(base.glob('s*/*')) if r.is_dir() and not r.name.startswith('qualification-')
        and (r / 'downstream_scores.json').is_file()]
print('FINISHED_RUNS_WITH_DOWNSTREAM', len(runs))
part, n, tar = 0, 0, None
for r in runs:
    if tar is None or n >= 14:
        if tar is not None:
            tar.close()
        part += 1; n = 0
        tar = tarfile.open(dst / f'part{part}.tar.gz', 'w:gz')
    for nm in names:
        f = r / nm
        if f.is_file():
            tar.add(f, arcname=str(f.relative_to(base)))
    n += 1
if tar is not None:
    tar.close()
for t in sorted(dst.glob('part*.tar.gz')):
    print('PART', t, t.stat().st_size, hashlib.sha256(t.read_bytes()).hexdigest())
PY
