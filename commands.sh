#1 +20+a
#th2-wbpa-dot-entropy-probe-20261225-p01
set -uo pipefail
printf 'READ-ONLY PROBE (never signals a process): entropy job logs\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_entropy_20261225
tail -n 8 "$out"/log_s4.txt "$out"/log_s5.txt "$out"/log_job.txt 2>&1
cat "$out"/entropy_pack_a01.sha256 2>&1
ls -la "$out" 2>&1 | head -12
