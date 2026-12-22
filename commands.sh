#1 +300+a
#th2-wbpa-dot-l267-l263-compact-20261222-a01
set -uo pipefail
repo=$(pwd)
cd "$repo"
printf "== l263\n"
printf "CPU-ONLY RESULTS PACK (never signals a process; no GPU; writes only l263_compact*)\n"
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l263_20261222
# compact pack of the small L250h / L250i / L251 results (CPU only; only when the batch is terminal with native restored)
if test -f "$out/run/terminal.json"; then  # pool batch: terminal when all its jobs are done
cd "$out/src"
CUDA_VISIBLE_DEVICES= nice -n 10 "$PY" -I - <<'PYEOF'
import hashlib, json, shutil, sys, tarfile
from pathlib import Path
out = Path('/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l263_20261222')
sys.path.insert(0, str(out/'src'))
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
tgz = out/'l263_compact.tar.gz'
if tgz.exists():
    print('EXPORT_EXISTS', tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest()); sys.exit(0)
import numpy as np
from scripts.node_depth_items import compact
meta = out/'src'/'resources'/'downstream_math_20261216'/'downstream_3task_meta.npz'
stage = out/'l263_compact'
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
    t.add(stage, arcname='l263_compact')
print('EXPORT', n, 'runs', tgz, tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest())
PYEOF
fi
cd "$repo"
test -f /mnt/local/_outputs/deep-llms_th2/dot_wbpa_l263_20261222/run/terminal.json && echo TERMINAL_l263 || echo NOT_TERMINAL_l263
printf "== l267\n"
printf "CPU-ONLY RESULTS PACK (never signals a process; no GPU; writes only l267_compact*)\n"
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l267_20261222
# compact pack of the small L250h / L250i / L251 results (CPU only; only when the batch is terminal with native restored)
if test -f "$out/run/terminal.json"; then  # pool batch: terminal when all its jobs are done
cd "$out/src"
CUDA_VISIBLE_DEVICES= nice -n 10 "$PY" -I - <<'PYEOF'
import hashlib, json, shutil, sys, tarfile
from pathlib import Path
out = Path('/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l267_20261222')
sys.path.insert(0, str(out/'src'))
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
tgz = out/'l267_compact.tar.gz'
if tgz.exists():
    print('EXPORT_EXISTS', tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest()); sys.exit(0)
import numpy as np
from scripts.node_depth_items import compact
meta = out/'src'/'resources'/'downstream_math_20261216'/'downstream_3task_meta.npz'
stage = out/'l267_compact'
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
    t.add(stage, arcname='l267_compact')
print('EXPORT', n, 'runs', tgz, tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest())
PYEOF
fi
cd "$repo"
test -f /mnt/local/_outputs/deep-llms_th2/dot_wbpa_l267_20261222/run/terminal.json && echo TERMINAL_l267 || echo NOT_TERMINAL_l267
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
pooldir=/mnt/local/_outputs/deep-llms_th2/dot_pool_20261221
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pooldir/state" | tail -n 30 | sed "s/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_//g" | cut -c1-220
for f in /mnt/local/_outputs/deep-llms_th2/dot_wbpa_l267_20261222/supervisor.log; do tail -n 12 "$f" | sed "s/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_//g" | cut -c1-200; done
