#1 +20+a
#th2-o35g-dot-r47read-20261231-a05
printf 'o35g read-only: R47 s6 H1 fit / r37_eval / diag / gain, d1536 progress; DRA and R48 progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
b=$O/dot_o35g_r47seeds_20261230
for f in $b/direct_s*.log; do echo "$(basename $f): $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-400)"; done
for p in $b/run/s*/*/progress.json; do echo "$p: $(tr -d '\n ' < $p | cut -c1-120)"; done | sed "s|$b/run/||; s|$P||"
for d in $b/run/s6/${P}m2b2_sph1_cmpre_1x $b/run/s6/${P}u38b2_sph1_cmpre_1x; do
  [ -f $d/summary.json ] && python3 -c "import json; d=json.load(open('$d/summary.json')); print('R47 $(basename $d | sed s/$P//) train_s', round(d.get('train_seconds',0)), {k: round(v,4) for k,v in sorted(d.get('nll',{}).items())})"
  for r in _r4 _r8; do [ -f $d/downstream_summary$r.json ] && echo "downstream$r $(basename $d | sed s/$P//) $(tr -d '\n ' < $d/downstream_summary$r.json | cut -c1-400)"; done
done
for t in h1m3 h1deep; do echo "== eval s6 $t"; grep -E "^R[0-9]+:" $b/eval_s6_$t.log 2>/dev/null | cut -c1-400; grep -E "Error|Traceback" $b/eval_s6_$t.log 2>/dev/null | head -2
  echo "== diag s6 $t"; grep -E "lip" $b/diag_s6_$t.log 2>/dev/null | cut -c1-160; echo "== gain s6 $t"; grep -v Warn $b/gain_s6_$t.log 2>/dev/null | tail -8 | cut -c1-200; done
d=$O/dot_o35g_dra_20261231_a02
echo "== DRA"; cat $d/queue.log
for p in $d/run/s*/*/progress.json; do echo "$p: $(tr -d '\n ' < $p | cut -c1-120)"; done | sed "s|$d/run/||; s|$P||"
for f in $d/direct_s*.log; do echo "$(basename $f): $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-300)"; done
c=$O/dot_o35g_r48stat_20261231_a03
echo "== R48"; for p in $c/run/s5/*/progress.json; do echo "$p: $(tr -d '\n ' < $p | cut -c1-120)"; done | sed "s|$c/run/||; s|dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_||"
tmux ls 2>/dev/null | grep -E "dot_dra|dot_r4[78]"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
