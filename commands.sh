#1 +240+a
#th2-wbpa-dot-cap2line-compact-20261226-p1
set -uo pipefail
printf 'CPU-ONLY RESULTS PACK: finished Cap2-line fits (DOT-Cap2 s4 / s5, D2-Cap2 s4, D1-Cap2 s4, M3 s6, DOT goc s5; summaries, per-item downstream), the R14 chain12 results and the re-entry diagnostic; never signals a process\n'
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
tgz = O/'dot_r14c_20261226'/'cap2line_compact_p1.tar.gz'
if tgz.exists():
    print('EXPORT_EXISTS', tgz, tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest()); sys.exit(0)
import numpy as np
from scripts.node_depth_items import compact
meta = src/'resources'/'downstream_math_20261216'/'downstream_3task_meta.npz'
stage = O/'dot_r14c_20261226'/'cap2line_compact_p1'
stage.mkdir()
n, skipped = 0, []
for batch in ('dot_wbpa_cap2_20261226', 'dot_wbpa_r11_20261226', 'dot_wbpa_cap2cac_20261226', 'dot_wbpa_m3s6_20261226', 'dot_wbpa_dotgoc5_20261226'):
    for run in sorted((O/batch/'run').glob('s*/*')):
        if run.name.startswith('qualification-') or not run.is_dir():
            continue
        s, a = run.parent.name, run.name.replace(P, '')
        if not (run/'summary.json').exists():
            skipped.append(f'{batch}/{s}/{a}')
            continue
        dst = stage/s/a
        if dst.exists():
            dst = stage/s/(a + '__' + batch)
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
for pb in ('dot_r14c_20261226', 'dot_r14w_20261226'):
    if not (O/pb).exists():
        continue
    for f in sorted((O/pb).glob('*/summary.json')) + sorted((O/pb).glob('**/post_cap.json')) + sorted((O/pb).glob('*/reentry_diag.json')) \
            + sorted((O/pb).glob('log_*.txt')) + sorted((O/pb).glob('*.log')) + [O/pb/'jobs.txt']:
        if 'cap2line_compact' in str(f) or '/src/' in str(f) or not f.exists():
            continue
        dst = stage/'probes'/pb/f.relative_to(O/pb)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
        print('PROBE_FILE', pb, f.relative_to(O/pb))
with tarfile.open(tgz, 'w:gz') as t:
    t.add(stage, arcname='cap2line_compact_p1')
print('EXPORT', n, 'runs', tgz, tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest())
PYEOF
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" 2>/dev/null | sed -n "/\"queue\"/,/\"notes\"/p" | cut -c1-200
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo '=== chain12 R14 workers'; cat $O/dot_r14c_20261226/log_*.txt $O/dot_r14w_20261226/log_*.txt 2>/dev/null | grep -E "END|WORKER_DONE" | tail -n 30
