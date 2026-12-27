#1 +25+a
#th2-wbpa-dot-check-20261227-1610
printf 'READ-ONLY check: clock, memory, GPU memory, tmux sessions, newest outputs; no process is touched\n'
date -u; free -g 2>&1 | head -2
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>&1 | head -8
tmux ls 2>&1 | head -25
ls -t /mnt/local/_outputs/deep-llms_th2/ 2>&1 | head -6
