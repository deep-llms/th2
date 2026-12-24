#1 +20+a
#th2-wbpa-dot-scm-probe-20261225-p01
set -uo pipefail
printf 'READ-ONLY PROBE (no training, never signals a process): SCM step-0 logs and pool status\n'
date -u
hostname
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
out=$O/dot_wbpa_scm_20261225
tmux ls 2>&1 | head -n 20
ls -la "$out/step0" "$out/step0/rec" "$out/step0/nll" 2>&1 | head -n 60
for f in log_job.txt log_record.txt log_nll.txt; do echo "== $f"; tail -n 40 "$out/step0/$f" 2>&1; done
cat "$out/step0/scm_step0_pack_a01.sha256" 2>/dev/null
"$PY" "$O/dot_pool_20261223/src/scripts/node_gpu_pool.py" status --pool "$O/dot_pool_20261223/state" | head -n 40 | cut -c1-200 || true
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
