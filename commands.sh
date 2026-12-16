#1 +20+a
#th2-gepj-probe-ls-20261217-a01
date -u
hostname
uptime
ls ~ | head -20
tmux ls 2>&1 | head -10
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>&1 | head -8
ls /mnt/local/_outputs/deep-llms_th2/dot_gepj_l244_20261216/ 2>&1 | head -12
tail -n 5 /mnt/local/_outputs/deep-llms_th2/dot_gepj_l244_20261216/supervisor.log 2>&1 | cut -c1-160
