#1 +20+a
#th2-wbpa-dot-probe-now-20261223-a01
set -uo pipefail
printf 'READ-ONLY PROBE: what runs on the GPUs right now (never signals a process)\n'
date -u
hostname
uptime
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o pid=,etime=,args= -p "$p" | cut -c1-200; done
pgrep -fa llm_pretrain_burn | cut -c1-160 | head -4 || true
tmux ls 2>&1
ls -la /mnt/local/_gpu_guard/ | tail -n +2
cat /mnt/local/_gpu_guard/DISABLED 2>/dev/null; echo
tail -n 5 /mnt/local/_outputs/deep-llms_th2/dot_pool_20261223/daemon.log | cut -c1-200
