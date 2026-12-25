#1 +20+a
#th2-wbpa-dot-scm-final-probe-20261225-p01
set -uo pipefail
printf 'READ-ONLY PROBE (never signals a process): SCM ablation log\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_scm_20261225/final
grep -E "^g|learned|DONE|Error|Traceback" "$out"/log_abl.txt 2>&1 | cut -c1-200 | tail -n 40
tail -n 2 "$out"/log_job.txt 2>&1
cat "$out"/scm2x_final_p1.sha256 2>/dev/null
grep -E '"(native|r1|r2|r4|r8|r16|r32)"' /mnt/local/_outputs/deep-llms_th2/dot_wbpa_scm_20261225/run/s4/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_r32b8_scm_2x/summary.json | head -n 12
grep -E '"train_seconds"|"tokens_per_s"' /mnt/local/_outputs/deep-llms_th2/dot_wbpa_scm_20261225/run/s4/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_r32b8_scm_2x/summary.json
