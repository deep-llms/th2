#1 +30+a
#th2-wbpa-dot-check-20261227-1409
printf 'READ-ONLY check (new body): uptime, GPUs, tmux sessions, R24 outputs; no process is touched\n'
date -u; uptime
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>&1 | head -8
tmux ls 2>&1 | grep -E "dot|pool" | head -20
O=/mnt/local/_outputs/deep-llms_th2
ls $O/dot_r24_20261226/ 2>&1 | head -20
tail -3 $O/dot_r24_20261226/log_waiter.txt 2>&1
cat $O/dot_r24_20261226/log_w*.txt 2>/dev/null | grep -E "END|WORKER_DONE" | cut -c1-120
