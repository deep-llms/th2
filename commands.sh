#1 +20+a
#th2-o35g-dot-r45read-20261230-a02
printf 'o35g read-only: R43 evaluations (r37_eval CMNLL / pairs / CRUXEval, loop dynamics, downstream summaries) and stage state; R45 locked steps, queue and progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
a=$O/dot_o35g_r43_20261230
for f in $a/direct_s*_m2b2.log; do echo "$(basename $f): $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-500)"; done
for s in 4 5; do echo "== eval s$s"; grep -E "^R[0-9]+:" $a/eval_s${s}_m2b2.log 2>/dev/null; echo "== diag s$s"; grep -E "lip" $a/diag_s${s}_m2b2.log 2>/dev/null | cut -c1-200; d=$a/run/s$s/${P}m2b2_sph1_dcfu_cmpre_1x; for r in "" _r4 _r8; do [ -f $d/downstream_summary$r.json ] && echo "downstream$r s$s $(head -c 600 $d/downstream_summary$r.json | tr -d '\n ')"; done; done
b=$O/dot_o35g_r45_20261230
cat $b/timing.log 2>/dev/null | tail -8; cat $b/queue.log 2>/dev/null
grep -o "r45='[a-z]*', steps=[0-9]*" $b/src/efficient_llm/warm_order/loop_screen.py
for s in 4 5; do for t in mvr pdv; do p=$b/run/s$s/${P}m2b2_sph1_${t}_cmpre_1x/progress.json; [ -f $p ] && echo "R45 s$s $t $(tr -d '\n ' < $p | cut -c1-160)"; done; done
for f in $b/direct_s*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-300)"; done
tmux ls 2>/dev/null | grep -E "dot_r43|dot_r45"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
