#1 +40+a
#th2-o35g-dot-r67read-20260102-a01
printf 'o35g read-only: R66 ends, R67 queue (LM composition steps), R68 D2-Cap2 s6 progress + Cap2 s6 per-row NLL; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
r66=$O/dot_o35g_r66lmbase_20260102; p=$O/dot_o35g_r67lmcompose_20260102; d=$O/dot_o35g_r68d2cap2_20260102
for f in $r66/direct_*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'END|Error|Traceback' $f | tr '\n' ' ' | cut -c1-200)"; done
ls $r66/run/s4/*/terminal.pt 2>/dev/null | sed 's/.*parsched_//'
cat $p/queue.log 2>/dev/null
for f in $p/direct_*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'END|Error|Traceback' $f | tr '\n' ' ' | cut -c1-160)"; done
for f in $p/log_*.txt; do [ -f $f ] && echo "$(basename $f): $(grep -vE '^\s*$' $f | tail -n 1 | cut -c1-200)"; done
cat $d/queue.log 2>/dev/null
for f in $d/direct_*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'END|Error|Traceback' $f | tr '\n' ' ' | cut -c1-200)"; done
cat $d/rownll/cap2_s6/row_nll.json 2>/dev/null
for q in $d/run/s6/*/progress.json; do [ -f $q ] && echo "$(basename $(dirname $q) | sed 's/.*parsched_//'): $(tr -d '\n ' < $q | cut -c1-80)"; done
tmux ls 2>/dev/null | grep -E "dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
