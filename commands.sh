#1 +30+a
#th2-wbpa-dot-pc12read-20261226-p01
set -uo pipefail
printf 'READ-ONLY: the post-cap evaluation on the chain12 checkpoint and the chain8 D2 pilot; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
grep -v Warning $O/dot_postcap_20261226/log_chain12.txt 2>/dev/null | grep -E "R(4|6|8|12|16|32) |DONE|Error"
grep -v Warning $O/dot_chain8b_20261226/log_job.txt 2>/dev/null | tail -n 14
cat $O/dot_postcap_20261226/log_job.txt 2>/dev/null
