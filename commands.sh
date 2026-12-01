#1 +40+a
#th2-pq5r-dot-gpu-inspection-after-reset-20261201-a01
set -euo pipefail
printf 'READ_ONLY_GPU_INSPECTION (never signals a process)\n'
date -u
d=/mnt/local/_outputs/deep-llms_th2/dot_inspect_20261201_reset
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
mkdir -p "$d"
test -e "$d/inspection-a01.json" || "$PY" scripts/node_gpu_inspect.py "$d/inspection-a01.json"
sha256sum "$d/inspection-a01.json"
cat "$d/inspection-a01.json"
echo
ls -la /mnt/local/_gpu_guard/
sha256sum /tmp/llm_pretrain_burn.py /mnt/local/_gpu_guard/gpu_guard.sh /mnt/local/_gpu_guard/polite_burn.py resources/llm_pretrain_burn.py 2>&1
ps -eo pid,ppid,lstart,args | grep -E "burn|guard" | grep -v grep | cut -c1-200
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
