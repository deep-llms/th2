#1 +25+a
#th2-o35g-dot-r68read-20260102-a01
printf 'o35g read-only: R68 D2-Cap2 s6 (fit summary, downstream, per-row NLL tau1), R70 xB queue; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P0=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
d=$O/dot_o35g_r68d2cap2_20260102
for f in $d/direct_*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'END|Error|Traceback' $f | tr '\n' ' ' | cut -c1-400)"; done
for s in $d/run/s6/*/; do [ -f $s/summary.json ] && python3 -c "import json; d=json.load(open('$s/summary.json')); print('SUM', '$(basename $s)'.replace('$P0',''), round(d.get('train_seconds',0)), {k: round(v,4) for k,v in sorted(d.get('nll',{}).items())})"; done
cat $d/rownll/*/row_nll.json 2>/dev/null | tr -d '\n ' | cut -c1-900; echo
ls $d/ds 2>/dev/null | head; for f in $d/ds/log_*.txt; do [ -f $f ] && echo "$(basename $f): $(tail -n 2 $f | tr '\n' ' ' | cut -c1-200)"; done
p=$O/dot_o35g_r70xb_20260102
tail -n 6 $p/queue.log
tmux ls 2>/dev/null | grep -E "dot_r6|dot_r7"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
