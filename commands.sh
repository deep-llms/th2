#1 +20+a
#th2-o35g-dot-probe-20260102-a01
date -u
hostname
tmux ls 2>/dev/null | grep -E "dot_r5|dot_r6"
O=/mnt/local/_outputs/deep-llms_th2
tail -n 3 $O/dot_o35g_r67lmcompose_20260102/queue.log 2>/dev/null
ls $O/dot_o35g_r69p1c_20260102/lock 2>/dev/null | wc -l
tail -n 2 $O/dot_o35g_r69p1c_20260102/queue.log 2>/dev/null
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
