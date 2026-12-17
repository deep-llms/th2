#1 +20+a
#th2-wbpa-dot-batchb-health-20261217-a06
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l249_l247s56_20261217
grep -E "START fit|END fit|rc [1-9]" "$out/supervisor.log" | tail -n 12 | sed 's#dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_##g' | cut -c1-160
for d in "$out"/run/s*/*; do test -f "$d/summary.json" && continue; test -f "$d/progress.json" || continue; printf '%s ' "${d#$out/run/}" | sed 's#dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_##'; tr -d '\n ' < "$d/progress.json" | cut -c1-140; echo; done
ls "$out"/run/s*/*/failure.json "$out"/run/failure.json 2>/dev/null || echo NO_FAILURE
grep -l -E "Traceback" "$out"/run/logs/*.log 2>/dev/null || echo NO_TRACEBACK
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader
