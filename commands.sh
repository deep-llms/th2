#1 +20+a
#th2-wbpa-dot-dtrprobe-probe-20261225-p01
set -uo pipefail
printf 'READ-ONLY PROBE (never signals a process): DTR check log\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_dtrprobe_20261225
grep -E '^\{|DONE|Error|Traceback' "$out"/log_dtr.txt 2>&1 | cut -c1-900 | tail -n 8
tail -n 3 "$out"/log_dtr.txt 2>&1 | cut -c1-300
tail -n 2 "$out"/log_job.txt 2>&1
