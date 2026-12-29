#1 +30+a
#th2-o35g-dot-r40read-20261229-a05
printf 'o35g read-only: R40 P1 CM-deep evaluations (r37_eval, loop dynamics, downstream), R41 H2 / R40 P2 progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
p1=$O/dot_o35g_r40p1_20261229; h2=$O/dot_o35g_r41h2_20261229; p2=$O/dot_o35g_r40p2_20261229
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
for s in 4 5 6; do echo "P1 s$s: $(tail -3 $p1/direct_s$s.log 2>/dev/null | tr '\n' ' ' | cut -c1-260)"; done
for f in $p1/eval_s*.log; do echo "== $(basename $f)"; grep -E "^R[0-9]|Error|Traceback" $f | sed 's/nll_arithmetic_/a/g' | cut -c1-260; done
for f in $p1/diag_s*.log; do echo "== $(basename $f)"; grep -E "^(edu|opc) |Error|Trace" $f | cut -c1-420; done
for s in 4 5 6; do d=$p1/run/s$s/${P}m2b2_sph1_r37CMdeep_ft; ls $d/downstream_items*.npz 2>/dev/null | sed "s#$d/##" | tr '\n' ' '; echo; done
echo "== H2 queue: $(cat $h2/queue.log | tr '\n' ' ')"
for s in 4 5; do for t in CMdeep_lr45_ft CM_lr45_ft; do f=$h2/run/s$s/${P}m2b2_sph1_r37$t/progress.json; [ -f $f ] && echo "H2 s$s $t: $(tr -d '\n ' < $f | cut -c1-140)"; done; done
for a in m2b2 m6b2; do f=$p2/run/s4/${P}${a}_sph1_d1536_eqt_2x/progress.json; [ -f $f ] && echo "P2 $a: $(tr -d '\n ' < $f | cut -c1-140)"; done
echo "== H1 prep: $(tail -3 $O/dot_o35g_r41prep_20261229/r41prep.log | tr "\n" " " | cut -c1-300)"
tmux ls | grep -E "dot_r4"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
