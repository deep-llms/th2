#1 +45+a
#th2-gepj-dot-l159-s1-downstream-pack-20261206-a01
set -uo pipefail
printf 'READ_ONLY_EXCEPT_ONE_NEW_TAR (never signals a process)\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l160_20261206
base=$out/run
test -e "$out/l159_s1_downstream.tar.gz" || tar -czf "$out/l159_s1_downstream.tar.gz" -C "$base" s1/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_sl_res_last_4x/downstream_scores.json s1/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_sl_res_last_4x/summary.json s1/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_sl_cont_last_4x/downstream_scores.json s1/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_sl_cont_last_4x/summary.json s1/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_sl_copy_all_4x/downstream_scores.json s1/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_sl_copy_all_4x/summary.json s1/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_sl_ffn25_last_4x/downstream_scores.json s1/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_sl_ffn25_last_4x/summary.json
ls -la "$out/l159_s1_downstream.tar.gz" && sha256sum "$out/l159_s1_downstream.tar.gz"
