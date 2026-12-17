#1 +20+a
#th2-wbpa-dot-l249-health-20261217-a01
date -u
hostname
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l249_l247s56_20261217
tail -n 12 "$out/supervisor.log" | cut -c1-220
for f in "$out"/run/logs/fit-*.log; do echo "== ${f##*/}"; tail -n 2 "$f" | cut -c1-260; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
tmux ls
