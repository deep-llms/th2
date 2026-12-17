#1 +20+a
#th2-wbpa-dot-l249-progress-20261217-a02
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l249_l247s56_20261217
for f in "$out"/run/s*/*/progress.json; do echo "$f" | sed 's#.*/run/##; s#dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_##'; tr -d '\n ' < "$f"; echo; done
ls "$out"/run/s*/*/failure.json 2>/dev/null || echo NO_FAILURE
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader
