#1 +25+a
#th2-wbpa-dot-check-20261227-1510
printf 'READ-ONLY check: clock, load, disk, GPU list, tmux sessions; no process is touched\n'
date -u; uptime; df -h /mnt/local 2>&1 | tail -1
nvidia-smi -L 2>&1 | head -8
tmux ls 2>&1 | head -25
ls -t /mnt/local/_outputs/deep-llms_th2/ 2>&1 | head -6
