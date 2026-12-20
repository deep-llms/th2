#1 +20+a
#th2-wbpa-dot-l258-ex1q-curve-20261221-a01
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l258_20261220
date -u
d=$out/run/s4/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_m4b2_ex1q_eqw2
ls $d | head -30
awk 'NR%8==1' $d/calibration.jsonl | cut -c1-140
tail -n 2 $d/calibration.jsonl | cut -c1-400
grep -c . $d/calibration.jsonl
ls $d/*.log 2>/dev/null | head; tail -n 5 $d/train.log 2>/dev/null | cut -c1-300
