#1 +45+a
#th2-o35g-dot-r58read-20260102-a01
printf 'o35g read-only: R58 C6 s5 results (summary, downstream, r39 diag, stationarity), R61/R62 progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P0=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
b=$O/dot_o35g_r58c6_20260101
for f in $b/direct_s*.log; do echo "$(basename $f): $(grep -E 'END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-400)"; done
for d in $b/run/s*/*/; do [ -f $d/summary.json ] && python3 -c "import json; d=json.load(open('$d/summary.json')); print('SUM $(basename $(dirname $d))/$(basename $d | sed s/$P0//) train_s', round(d.get('train_seconds',0)), {k: round(v,4) for k,v in sorted(d.get('nll',{}).items())})"; done
for d in $b/run/s5/*/; do for r in "" _r4 _r8; do [ -f $d/downstream_summary$r.json ] && echo "DS$r $(basename $d | sed s/$P0//) $(tr -d '\n ' < $d/downstream_summary$r.json | cut -c120-560)"; done; done
for f in $b/diag_s5_*.log $b/diag/s5/*/*.log; do [ -f $f ] && { echo "== $f"; grep -E "lip" $f | tail -3 | cut -c1-200; }; done 2>/dev/null
ls $b/diag/s5/* 2>/dev/null | head -20
for x in $b/stat/*.jsonl; do [ -s $x ] && { echo "-- $(basename $x)"; head -c 1500 $x; echo; }; done
for x in $b/stat/*.err; do [ -s $x ] && { echo "-- $(basename $x)"; grep -v Warn $x | grep -v "detach\|core_params" | tail -2 | cut -c1-200; }; done
o=$O/dot_o35g_r61dotwm_20260102
cat $o/queue.log 2>/dev/null; cat $O/dot_o35g_r62pbal_20260102/queue.log 2>/dev/null
for f in $o/runs/log_*_s*.txt; do [ -f $f ] && echo "$(basename $f): $(tail -n 1 $f | cut -c1-120)"; done
tmux ls 2>/dev/null | grep -E "dot_r5|dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
