#1 +120+a
#th2-wbpa-dot-l256-compact-20261220-a01
set -uo pipefail
printf "CPU-ONLY RESULTS PACK (never signals a process; no GPU; writes only l256_compact*)\n"
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l256_20261220
# compact pack of the small L250h / L250i / L251 results (CPU only; only when the batch is terminal with native restored)
if test -f "$out/run/terminal.json" && test -f "$out/inspection-a01.json"; then
cd "$out/src"
CUDA_VISIBLE_DEVICES= nice -n 10 "$PY" -I - <<'PYEOF'
import hashlib, json, shutil, sys, tarfile
from pathlib import Path
out = Path('/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l256_20261220')
sys.path.insert(0, str(out/'src'))
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
tgz = out/'l256_compact.tar.gz'
if tgz.exists():
    print('EXPORT_EXISTS', tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest()); sys.exit(0)
import numpy as np
from scripts.node_depth_items import compact
meta = out/'src'/'resources'/'downstream_math_20261216'/'downstream_3task_meta.npz'
stage = out/'l256_compact'
stage.mkdir()
n = 0
for run in sorted((out/'run').glob('s*/*')):
    if run.name.startswith('qualification-') or not run.is_dir():
        continue
    s, a = run.parent.name, run.name.replace(P, '')
    dst = stage/s/a
    dst.mkdir(parents=True)
    for f in sorted(run.iterdir()):
        if f.name in ('summary.json', 'calibration.jsonl') or (f.name.startswith('downstream_items_r') and f.suffix == '.npz') \
                or (f.name.startswith('downstream_summary') and f.suffix == '.json'):
            shutil.copy2(f, dst/f.name)
    try:
        arrays, summ = compact(json.loads((run/'downstream_scores.json').read_text()), meta)
        np.savez_compressed(dst/'downstream_items_native.npz', **{k: v for k, v in arrays.items() if not k.endswith('_ll')})
    except Exception as ex:
        print('R1_COMPACT_FAILED', s, a, repr(ex)[:200])
    n += 1
with tarfile.open(tgz, 'w:gz') as t:
    t.add(stage, arcname='l256_compact')
print('EXPORT', n, 'runs', tgz, tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest())
PYEOF
fi
