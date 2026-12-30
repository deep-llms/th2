#1 +20+a
#th2-o35g-dot-r45read-20261230-a04
printf 'o35g read-only: R45 stage state, fit summaries, r37_eval (full + mechanism controls), loop dynamics, downstream summaries; H1 M3 downstream summaries for pairing; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
b=$O/dot_o35g_r45_20261230
for f in $b/direct_s*.log; do echo "$(basename $f): $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-500)"; done
for s in 4 5; do for t in mvr pdv; do d=$b/run/s$s/${P}m2b2_sph1_${t}_cmpre_1x
  echo "R45 s$s $t progress $(tr -d '\n ' < $d/progress.json 2>/dev/null | cut -c1-140)"
  [ -f $d/summary.json ] && python3 -c "import json; d=json.load(open('$d/summary.json')); print('R45 s$s $t train_s', round(d.get('train_seconds',0)), {k: round(v,4) for k,v in sorted(d.get('nll',{}).items())})"
  echo "== eval s$s $t full"; grep -E "^R[0-9]+:" $b/eval_s${s}_${t}.log 2>/dev/null
  for m in off self frz1 frz3 freeze source dest; do [ -f $b/ctrl_s${s}_${t}_$m.log ] && { echo "== eval s$s $t $m"; grep -E "^R[0-9]+:" $b/ctrl_s${s}_${t}_$m.log; }; done
  echo "== diag s$s $t"; grep -E "lip" $b/diag_s${s}_${t}.log 2>/dev/null | cut -c1-160
  for r in _r4 _r8; do [ -f $d/downstream_summary$r.json ] && echo "downstream$r s$s $t $(tr -d '\n ' < $d/downstream_summary$r.json | cut -c1-500)"; done
done; done
for s in 4 5; do h=$O/dot_o35g_r41h1_20261229/run/s$s/${P}m2b2_sph1_cmpre_1x; for r in _r4 _r8; do [ -f $h/downstream_summary$r.json ] && echo "H1M3 downstream$r s$s $(tr -d '\n ' < $h/downstream_summary$r.json | cut -c1-500)"; done; done
tmux ls 2>/dev/null | grep -E "dot_r45"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
