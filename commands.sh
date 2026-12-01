#1 +45+a
#th2-pq5r-dot-node-state-probe-20261201-a01
printf 'READ_ONLY_NODE_STATE_PROBE (never signals a process)\n'
date -u
hostname
uptime
ls -la /mnt/local/ 2>&1 | head -30
df -h /mnt/local 2>&1 | tail -1
ls -la /mnt/local/_outputs/deep-llms_th2/ 2>&1 | tail -40
ls -la /mnt/local/_data/deep-llms_th2/ 2>&1 | head -20
ls /mnt/local/_data/deep-llms_th2/dot_data_20261128/norm 2>&1 | head -20
ls /mnt/local/_data/deep-llms_th2/dot_data_20261128/norm/local_rows_e2x 2>&1 | head
ls /mnt/local/conda-py311/envs 2>&1
ls -la /mnt/local/deep-llms_th2 2>&1 | head -5
tmux ls 2>&1
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
ps -eo pid,ppid,lstart,args | grep -E "burn|guard" | grep -v grep | cut -c1-220
ls -la /mnt/local/_gpu_guard/ 2>&1
last -x 2>/dev/null | head -5
