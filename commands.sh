#1 +60+a
#th2-wbpa-dot-inspect-20261223-a01
set -uo pipefail
printf 'READ-ONLY INSPECTION RECEIPT for a fresh pool start (never signals a process)\n'
date -u
hostname
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
insp=/mnt/local/_outputs/deep-llms_th2/dot_inspect_20261223
printf 'old pool terminal: '; head -c 300 /mnt/local/_outputs/deep-llms_th2/dot_pool_20261221/state/terminal.json; echo
ls -la /mnt/local/_gpu_guard/ | tail -n +2
test -e /mnt/local/_gpu_guard/DISABLED && { echo GUARD_MARKER_PRESENT; cat /mnt/local/_gpu_guard/DISABLED; echo; } || echo NO_GUARD_MARKER
mkdir -p "$insp"
test -e "$insp/inspection-a01.json" || "$PY" scripts/node_gpu_inspect.py "$insp/inspection-a01.json"
sha256sum "$insp/inspection-a01.json"
python3 -c "import json,sys;j=json.load(open(sys.argv[1]));print('host',j.get('host'),'workers',len(j.get('workers',[])),'gpus',len(j.get('gpus',[])))" "$insp/inspection-a01.json"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
tmux ls 2>&1 | grep -i native
