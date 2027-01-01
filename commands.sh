#1 +20+a
#th2-o35g-dot-r50read-20260101-a04
printf 'o35g read-only: R49 d1536 s6 + C6 arm results, R50 eval job (stationarity, held gate, r44), R50 progress; never signals a process\n'
date -u
hostname
O=/mnt/local/_outputs/deep-llms_th2
P0=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
b=$O/dot_o35g_r49paper_20261231
for f in $b/direct_s*.log; do echo "$(basename $f): $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-400)"; done
for d in $b/run/s*/*/; do [ -f $d/summary.json ] && python3 -c "import json; d=json.load(open('$d/summary.json')); print('SUM $(basename $(dirname $d))/$(basename $d | sed s/$P0//) train_s', round(d.get('train_seconds',0)), {k: round(v,4) for k,v in sorted(d.get('nll',{}).items())})"; done
for d in $b/run/s6/*/; do for r in "" _r4 _r8; do [ -f $d/downstream_summary$r.json ] && echo "DS$r $(basename $d | sed s/$P0//) $(tr -d '\n ' < $d/downstream_summary$r.json | cut -c180-560)"; done; done
for t in d15m3 d15m7; do echo "== diag s6 $t"; grep -E "lip" $b/diag_s6_$t.log 2>/dev/null | cut -c1-160; echo "== gain s6 $t"; grep -v Warn $b/gain_s6_$t.log 2>/dev/null | grep -E "edu t4" | cut -c1-200; done
for x in $b/stat/*.jsonl; do [ -s $x ] && { echo "-- R49 $(basename $x)"; head -c 1200 $x; echo; }; done
c=$O/dot_o35g_r50paper_20261231
echo "== R50"; cat $c/queue.log | grep -v "^round\|ms / step"
cat $c/evjob.log 2>/dev/null
for x in $c/stat/*.jsonl; do [ -s $x ] && { echo "-- $(basename $x)"; head -c 2200 $x; echo; }; done
for x in $c/stat/*.err; do [ -s $x ] && { echo "-- $(basename $x)"; grep -v Warn $x | grep -v "detach\|core_params" | tail -2; }; done
for x in $c/ev/hold_*.log; do [ -f $x ] && { echo "-- $(basename $x)"; grep -v Warn $x | tail -3 | cut -c1-500; }; done
for x in $c/ev/gain_*.log; do [ -f $x ] && { echo "-- $(basename $x)"; grep -v Warn $x | grep -E "t4|Error" | cut -c1-200; }; done
for p in $c/run/s*/*/progress.json; do echo "$p: $(tr -d '\n ' < $p | cut -c1-120)"; done | sed "s|$c/run/||; s|$P0||"
for f in $c/direct_s*.log; do echo "$(basename $f): $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-300)"; done
tmux ls 2>/dev/null | grep -E "dot_r49|dot_r50"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
for d in $c/run/s*/*/; do [ -f $d/summary.json ] && python3 -c "import json; d=json.load(open('$d/summary.json')); print('R50SUM $(basename $(dirname $d))/$(basename $d | sed s/$P0//) train_s', round(d.get('train_seconds',0)), {k: round(v,4) for k,v in sorted(d.get('nll',{}).items())})"; done
r48=$O/dot_o35g_r48stat_20261231_a03
for d in $r48/run/s*/*/; do [ -f $d/summary.json ] && python3 -c "import json; d=json.load(open('$d/summary.json')); print('R48SUM $(basename $(dirname $d))/$(basename $d | sed s/$P0//) train_s', round(d.get('train_seconds',0)), {k: round(v,4) for k,v in sorted(d.get('nll',{}).items())})"; done
for d in $c/run/s*/*/; do for r in "" _r4 _r8; do [ -f $d/downstream_summary$r.json ] && echo "R50DS$r $(basename $(dirname $d))/$(basename $d | sed s/$P0//) $(tr -d '\n ' < $d/downstream_summary$r.json | cut -c120-560)"; done; done
