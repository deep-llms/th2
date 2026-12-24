#1 +20+a
#th2-wbpa-dot-probe-20261224-p01
date -u
hostname
ls ~ | head -n 20
tmux ls 2>&1 | head -n 20
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
