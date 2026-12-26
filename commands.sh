#1 +40+a
#th2-wbpa-dot-c12read-20261226-p01
set -uo pipefail
printf 'READ-ONLY: chain12 base and chain8 follow-up pilots (cap 8, D1, D2), GPU memory; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
echo '=== chain12'; grep -v Warning $O/dot_chain12_20261226/log_job.txt 2>/dev/null | tail -n 16; cat $O/dot_chain12_20261226/cap4/chain24_dot/s4/progress.json 2>/dev/null; echo
echo '=== chain8b'; grep -v Warning $O/dot_chain8b_20261226/log_job.txt 2>/dev/null | tail -n 45
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
