#1 +30+a
#th2-o35g-dot-r71read-20260102-a01
printf 'o35g read-only: R71 P1prime B200 replication (queue, analyses s0-s2), R70 xB progress, R68 progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
b=$O/dot_o35g_r71p1b_20260102
cat $b/queue.log
grep -h "END" $b/worker_g*_*.log 2>/dev/null | wc -l
grep -h "rc [1-9]" $b/worker_g*_*.log 2>/dev/null | head -5
for f in $b/analysis_*_s012.txt; do [ -f $f ] && { echo "== $(basename $f)"; cut -c1-420 $f; }; done
p=$O/dot_o35g_r70xb_20260102
tail -n 4 $p/queue.log
for f in $p/direct_*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'END|Error|Traceback' $f | tr '\n' ' ' | cut -c1-200)"; done
for q in $p/run/s4/*/progress.json; do [ -f $q ] && echo "xB: $(tr -d '\n ' < $q | cut -c1-90)"; done
d=$O/dot_o35g_r68d2cap2_20260102
for q in $d/run/s6/*/progress.json; do [ -f $q ] && echo "$(basename $(dirname $q) | sed 's/.*parsched_//'): $(tr -d '\n ' < $q | cut -c1-80)"; done
tmux ls 2>/dev/null | grep -E "dot_r6|dot_r7"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
