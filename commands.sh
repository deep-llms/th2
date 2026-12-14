#1 +60+a
#th2-gepj-dot-l234-curves-20261214-a01
set -uo pipefail
printf 'L234 LEARNING CURVES (read-only): calibration NLL at 25 / 50 / 75 / 100%% of training for every finished run\n'
base=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l234_20261214/run
for f in "$base"/s*/*/calibration.jsonl; do
  python3 - "$f" <<'PY'
import json, sys
p = sys.argv[1]; rows = [json.loads(l) for l in open(p)]
want = (18432, 36352, 54784, 72960)
d = {r['step']: r['nll'] for r in rows}
vals = [d.get(w) for w in want]
if vals[-1] is not None:
    arm = p.split('/')[-2].split('parsched_')[-1]; seed = p.split('/')[-3]
    print('CURVE', seed, arm, ' '.join('%.4f' % v if v is not None else 'na' for v in vals))
PY
done
printf 'DONE\n'
