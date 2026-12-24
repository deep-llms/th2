#1 +120+a
#th2-wbpa-dot-scm-b01-20261225
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'SUBMIT SCM 4x seed 4 + SCM 2x seed 5 to the shared GPU pool (two GPUs idle; stops nothing), then a CPU-only results pack of the finished L284c (3x s4) and L284d (2x s5) runs\n'
date -u
hostname
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
pooldir=$O/dot_pool_20261223
pool=$pooldir/state
out=$O/dot_wbpa_scm2_20261225
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then
  echo BATCH_ALREADY_SUBMITTED
else
  mkdir -p "$src/docs/results/local_rows_20261126"
  cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
  cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
  (cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
  wc -l "$out/src.sha256"
  (cd "$src" && "$PY" -u scripts/node_gpu_pool.py submit --pool "$pool" --base "$out/run" --log "$out/supervisor.log" --rows "$data/norm/local_rows_e2x" --requests "$data/downstream/requests.json" --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta "$src/resources/downstream_math_20261216/downstream_3task_meta.npz" --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 --jobs "4:${P}tr_r32b8_scm" "5:${P}tr_r32b8_scm_2x") || echo SUBMIT_FAILED
fi
cd "$O"
CUDA_VISIBLE_DEVICES= nice -n 10 "$PY" -I - <<'PYEOF'
import hashlib, json, shutil, sys, tarfile
from pathlib import Path
O = Path('/mnt/local/_outputs/deep-llms_th2')
src = O/'dot_wbpa_scm_20261225'/'src'
sys.path.insert(0, str(src))
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
tgz = O/'dot_wbpa_l284c_20261224'/'l284cd_compact_p1.tar.gz'
if tgz.exists():
    print('EXPORT_EXISTS', tgz, tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest()); sys.exit(0)
import numpy as np
from scripts.node_depth_items import compact
meta = src/'resources'/'downstream_math_20261216'/'downstream_3task_meta.npz'
stage = O/'dot_wbpa_l284c_20261224'/'l284cd_compact_p1'
stage.mkdir()
n, skipped = 0, []
for batch in ('dot_wbpa_l284c_20261224', 'dot_wbpa_l284d_20261224'):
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
    t.add(stage, arcname='l284cd_compact_p1')
print('EXPORT', n, 'runs', tgz, tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest())
PYEOF
sleep 30
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | head -n 24 | cut -c1-200 || true
tail -n 6 "$pooldir/daemon.log" | cut -c1-250
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
