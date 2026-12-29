#1 +30+a
#th2-o35g-dot-r40read-20261229-a02
printf 'o35g read-only: R40 P3 SVL evaluations (full sets, momentum cut, loop dynamics), the R38-A full-set reference, P1 / P2 progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
b=$O/dot_o35g_r40b_20261229; p1=$O/dot_o35g_r40p1_20261229; p2=$O/dot_o35g_r40p2_20261229; r39=$O/dot_o35g_r39_20261229
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
for i in 5 6; do echo "SVL GPU $i: $(tail -4 $b/direct_$i.log | tr '\n' ' ' | cut -c1-260)"; done
for f in $b/eval_s*_svl*.log $r39/eval_s4_A.log $r39/eval_s5_A.log; do echo "== $(basename $f)"; grep -E "^R[0-9]|Error|Traceback" $f | cut -c1-200; done
for f in $b/diag_s*.log; do echo "== $(basename $f)"; grep -E "^(edu|opc|finemath) |Error|Trace" $f | cut -c1-700; done
for s in 4 5 6; do f=$p1/run/s$s/${P}m2b2_sph1_r37CMdeep_ft/progress.json; [ -f $f ] && echo "P1 s$s: $(tr -d '\n ' < $f | cut -c1-140)"; done
for a in m2b2 m6b2; do f=$p2/run/s4/${P}${a}_sph1_d1536_eqt_2x/progress.json; [ -f $f ] && echo "P2 $a: $(tr -d '\n ' < $f | cut -c1-140)"; done
tmux ls | grep -E "dot_r4"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
