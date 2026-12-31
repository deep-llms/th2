#1 +20+a
#th2-o35g-dot-draread-20261231-a02
printf 'o35g read-only: DRA stage state, fit summaries (DCLM NLL, train time), r37_eval full + controls, loop dynamics, downstream summaries; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
b=$O/dot_o35g_dra_20261231_a02
for f in $b/direct_s*.log; do echo "$(basename $f): $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-500)"; done
for s in 4 5; do for t in drav0 drav1 drav2 drav4; do d=$b/run/s$s/${P}m2b2_sph1_${t}_cmpre_1x
  echo "progress s$s $t $(tr -d '\n ' < $d/progress.json 2>/dev/null | cut -c1-120)"
  [ -f $d/summary.json ] && python3 -c "import json; d=json.load(open('$d/summary.json')); print('DCLM s$s $t train_s', round(d.get('train_seconds',0)), {k: round(v,4) for k,v in sorted(d.get('nll',{}).items())})"
  echo "== eval s$s $t full"; grep -E "^R[0-9]+:" $b/eval_s${s}_${t}.log 2>/dev/null
  for m in off mean shuf; do [ -f $b/ctrl_s${s}_${t}_$m.log ] && { echo "== eval s$s $t $m"; grep -E "^R[0-9]+:" $b/ctrl_s${s}_${t}_$m.log; grep -E "Error|Traceback" $b/ctrl_s${s}_${t}_$m.log | head -2; }; done
  grep -E "Error|Traceback" $b/eval_s${s}_${t}.log 2>/dev/null | head -2
  echo "== diag s$s $t"; grep -E "lip" $b/diag_s${s}_${t}.log 2>/dev/null | cut -c1-160
  for r in "" _r4 _r8; do [ -f $d/downstream_summary$r.json ] && echo "downstream$r s$s $t $(tr -d '\n ' < $d/downstream_summary$r.json | cut -c180-560)"; done
done; done
tmux ls 2>/dev/null | grep -E "dot_dra"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
f=/mnt/local/_outputs/deep-llms_th2/dot_o35g_drafu_20261231
echo "== FU"; cat $f/worker.log 2>/dev/null
for x in $f/stat/*.jsonl; do [ -s $x ] && { echo "-- $(basename $x)"; head -c 1500 $x; echo; }; done
for x in $f/stat/*.err; do [ -s $x ] && { echo "-- $(basename $x)"; grep -v Warn $x | tail -3; }; done
for x in $f/tau_s*.log; do [ -f $x ] && { echo "-- $(basename $x)"; grep -v Warn $x | tail -5 | cut -c1-600; }; done
for x in $f/gain_s*.log; do [ -f $x ] && { echo "-- $(basename $x)"; grep -v Warn $x | grep -E "t4|t5|Error" | cut -c1-200; }; done
