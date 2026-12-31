#1 +20+a
#th2-o35g-dot-r47read-20261231-a06
printf 'o35g read-only: DRA progress (step rates), R48 s5 stationarity, R47 d1536 s5 results; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
d=$O/dot_o35g_dra_20261231_a02
echo "== DRA"; cat $d/queue.log
for p in $d/run/s*/*/progress.json; do echo "$p: $(tr -d '\n ' < $p | cut -c1-120)"; done | sed "s|$d/run/||; s|$P||"
for f in $d/direct_s*.log; do echo "$(basename $f): $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-300)"; done
c=$O/dot_o35g_r48stat_20261231_a03
echo "== R48"; for f in $c/direct_s5*.log; do echo "$(basename $f): $(grep -E 'END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-300)"; done
for f in $c/stat/s5_eqw2.jsonl $c/stat/s5_mres_eqw2.jsonl $c/stat/s4_mres_eqw2.jsonl; do [ -s $f ] && { echo "-- $(basename $f)"; head -c 1500 $f; echo; }; done
for f in $c/stat/s5_mres_eqw2.err $c/stat/s5_eqw2.err; do [ -s $f ] && { echo "-- $(basename $f)"; grep -v Warn $f | tail -3; }; done
b=$O/dot_o35g_r47seeds_20261230
echo "== R47 d1536"; for f in $b/direct_s5*.log; do echo "$(basename $f): $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-400)"; done
for t in m2b2_sph1_d1536_eqt_2x m6b2_sph1_d1536_eqt_2x; do x=$b/run/s5/${P}$t
  [ -f $x/summary.json ] && python3 -c "import json; d=json.load(open('$x/summary.json')); print('R47 s5 $t train_s', round(d.get('train_seconds',0)), {k: round(v,4) for k,v in sorted(d.get('nll',{}).items())})"
  for r in "" _r4 _r8; do [ -f $x/downstream_summary$r.json ] && echo "downstream$r $t $(tr -d '\n ' < $x/downstream_summary$r.json | cut -c180-560)"; done; done
for t in d15m3 d15m7; do echo "== diag s5 $t"; grep -E "lip" $b/diag_s5_$t.log 2>/dev/null | cut -c1-160; echo "== gain s5 $t"; grep -v Warn $b/gain_s5_$t.log 2>/dev/null | grep -E "t4|t5" | cut -c1-200; done
tmux ls 2>/dev/null | grep -E "dot_dra|dot_r4[78]"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
