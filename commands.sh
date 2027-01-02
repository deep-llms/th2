#1 +25+a
#th2-o35g-dot-r69read-20260102-a02
printf 'o35g read-only: R67 step C/D + compare_s4.json, R69 progress (train a2, heal parts), R68 progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
p=$O/dot_o35g_r67lmcompose_20260102
tail -n 4 $p/queue.log
for f in $p/direct_compose_*.log; do echo "$(basename $f): $(grep -E 'END|Error|Traceback' $f | tr '\n' ' ' | cut -c1-160)"; done
for f in $p/log_compose_*.txt; do echo "$(basename $f): $(grep -vE '^\s*$' $f | tail -n 2 | tr '\n' ' ' | cut -c1-300)"; done
[ -s $p/compare_s4.json ] && head -c 6000 $p/compare_s4.json
[ -s $p/compare_s4.err ] && tail -n 5 $p/compare_s4.err
b=$O/dot_o35g_r69p1c_20260102
ls $b/lock | wc -l
grep -h "END" $b/worker_g*_*.log 2>/dev/null | tail -n 12
for f in $b/runs/train_*_ft20k.json; do [ -f $f ] && python3 -c "import json; d=json.load(open('$f')); print('$(basename $f)', d.get('specialist_A_3step_single_em'), d.get('specialist_B_3step_single_em'), (d.get('joint_composed_d6_test') or {}).get('single_em'))"; done
d=$O/dot_o35g_r68d2cap2_20260102
for q in $d/run/s6/*/progress.json; do [ -f $q ] && echo "$(basename $(dirname $q) | sed 's/.*parsched_//'): $(tr -d '\n ' < $q | cut -c1-80)"; done
tmux ls 2>/dev/null | grep -E "dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
