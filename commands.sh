#1 +25+a
#th2-o35g-dot-r70read-20260102-a01
printf 'o35g read-only: R70 xB progress (base summary, queue, fine-tune logs), R68 D2-Cap2 s6 progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P0=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
p=$O/dot_o35g_r70xb_20260102
cat $p/queue.log
for f in $p/direct_*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'END|Error|Traceback' $f | tr '\n' ' ' | cut -c1-200)"; done
for d in $p/run/s4/*/; do [ -f $d/summary.json ] && python3 -c "import json; d=json.load(open('$d/summary.json')); print('SUM xB train_s', round(d.get('train_seconds',0)), {k: round(v,4) for k,v in sorted(d.get('nll',{}).items())})"; done
for q in $p/run/s4/*/progress.json; do [ -f $q ] && echo "xB: $(tr -d '\n ' < $q | cut -c1-90)"; done
for f in $p/log_*.txt; do [ -f $f ] && echo "$(basename $f): $(grep -vE '^\s*$' $f | tail -n 1 | cut -c1-160)"; done
d=$O/dot_o35g_r68d2cap2_20260102
for f in $d/direct_*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'END|Error|Traceback' $f | tr '\n' ' ' | cut -c1-200)"; done
for q in $d/run/s6/*/progress.json; do [ -f $q ] && echo "$(basename $(dirname $q) | sed 's/.*parsched_//'): $(tr -d '\n ' < $q | cut -c1-80)"; done
tmux ls 2>/dev/null | grep -E "dot_r6|dot_r7"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
