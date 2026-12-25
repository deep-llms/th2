#1 +150+a
#th2-wbpa-dot-scm2s5-compact-20261225-p1
set -uo pipefail
printf 'CPU-ONLY RESULTS PACK of the finished SCM 2x s5 run (never signals a process; no GPU)\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
pooldir=$O/dot_pool_20261223
pool=$pooldir/state
cd "$O"
CUDA_VISIBLE_DEVICES= nice -n 10 "$PY" -I - <<'PYEOF'
import hashlib, json, shutil, sys, tarfile
from pathlib import Path
O = Path('/mnt/local/_outputs/deep-llms_th2')
src = O/'dot_wbpa_scm_20261225'/'src'
sys.path.insert(0, str(src))
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
tgz = O/'dot_wbpa_scm2_20261225'/'scm2s5_compact_p1.tar.gz'
if tgz.exists():
    print('EXPORT_EXISTS', tgz, tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest()); sys.exit(0)
import numpy as np
from scripts.node_depth_items import compact
meta = src/'resources'/'downstream_math_20261216'/'downstream_3task_meta.npz'
stage = O/'dot_wbpa_scm2_20261225'/'scm2s5_compact_p1'
stage.mkdir()
n, skipped = 0, []
for batch in ('dot_wbpa_scm2_20261225',):
    for run in sorted((O/batch/'run').glob('s*/*')):
        if run.name.startswith('qualification-') or not run.is_dir():
            continue
        s, a = run.parent.name, run.name.replace(P, '')
        if not (run/'summary.json').exists():
            skipped.append(f'{batch}/{s}/{a}')
            continue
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
print('NOT_YET', skipped)
with tarfile.open(tgz, 'w:gz') as t:
    t.add(stage, arcname='scm2s5_compact_p1')
print('EXPORT', n, 'runs', tgz, tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest())
PYEOF
sleep 30
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" > /tmp/dot_status_scm2s5.txt 2>&1; sed -n "/\"queue\"/,/\"notes\"/p" /tmp/dot_status_scm2s5.txt | cut -c1-200
tail -n 6 "$pooldir/daemon.log" | cut -c1-250
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
