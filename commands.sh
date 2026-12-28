#1 +20+a
#th2-o35g-dot-r37state-20261229-a02
printf 'o35g read-only: R37 prep report / manifest and the CM failure logs; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
D=/mnt/local/_data/deep-llms_th2/dot_r37_data_20261229
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
cat $D/report.json; cat $D/manifest.json
grep -E "^(DONE|PACKED|PAIRS)" $O/dot_o35g_r37prep_20261229/r37prep.log | grep -v "^DONE opc\|^DONE codeio" | cut -c1-200
grep -E "^DONE (opc|codeio)" $O/dot_o35g_r37prep_20261229/r37prep.log | tail -2 | cut -c1-200
r=$O/dot_o35g_r37_20261229
cat $r/direct_0.log | sed "s/$P//g" | tail -12 | cut -c1-250
ls $r/run/s4/ $r/run/ 2>/dev/null | sed "s/$P//g"
tail -3 $r/run/s4/*r37CM*/fit*.log 2>/dev/null | cut -c1-300; ls $r/run/*.log 2>/dev/null | head; tail -5 $r/run/s4/fit*CM* 2>/dev/null
find $r -name "*.log" -newer $r/src.sha256 | sed "s/$P//g" | head -20
