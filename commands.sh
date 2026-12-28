#1 +30+a
#th2-o35g-dot-r37state-20261229-a01
printf 'o35g read-only state: R37 data preparation progress (log tail, outputs), R37 waiters, PTA DCLM progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
grep -E "^(DONE|PACKED|PAIRS|REPORT|PREP_EXIT)|Error|Traceback" $O/dot_o35g_r37prep_20261229/r37prep.log | tail -25 | cut -c1-220
ls -la /mnt/local/_data/deep-llms_th2/dot_r37_data_20261229/ | head -30 | cut -c30-
for i in 0 1 5 6 7; do echo "GPU $i: $(tail -2 $O/dot_o35g_r37_20261229/direct_$i.log 2>/dev/null | tr '\n' ' ' | sed "s/$P//g" | cut -c1-200)"; done
p=$O/dot_o35g_r34pta_20261228; for f in $p/run/s*/*/progress.json; do echo "$(echo $f | sed "s|$p/run/||; s|$P||") $(tr -d '\n ' < $f | cut -c1-150)"; done
tmux ls | grep -E "dot_r3"
