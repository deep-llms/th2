#1 +20+a
#th2-o35g-dot-r69read-20260102-a01
printf 'o35g read-only: R69 P1c s1/s2 unit test + workers, R67 step C/D, R68 progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
b=$O/dot_o35g_r69p1c_20260102
cat $b/queue.log 2>/dev/null
tail -n 4 $b/unit_test.log 2>/dev/null
for f in $b/worker_g*_*.log; do [ -f $f ] && echo "$(basename $f): $(tail -n 2 $f | tr '\n' ' ' | cut -c1-200)"; done
ls $b/lock | wc -l
for f in $b/runs/log_train_*.txt; do [ -s $f ] && echo "$(basename $f): $(grep -E 'Error|Traceback' $f | tail -n 2 | cut -c1-200)"; done
p=$O/dot_o35g_r67lmcompose_20260102
tail -n 4 $p/queue.log
for f in $p/direct_compose_*.log; do echo "$(basename $f): $(grep -E 'END|Error|Traceback' $f | tr '\n' ' ' | cut -c1-160)"; done
d=$O/dot_o35g_r68d2cap2_20260102
for q in $d/run/s6/*/progress.json; do [ -f $q ] && echo "$(basename $(dirname $q) | sed 's/.*parsched_//'): $(tr -d '\n ' < $q | cut -c1-80)"; done
tmux ls 2>/dev/null | grep -E "dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
