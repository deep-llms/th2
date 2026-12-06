#1 +240+a
#th2-gepj-dot-l166-launch-20261207-a01
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
date -u
hostname
prev=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l163_20261206
out=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l166_20261207
src=$out/src
base=$out/run
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
receipt=$prev/inspection-a01.json
rsha=fc8f18ffe9eec9b0bcba04d0c0f6011e55daacd69a4141c5a275f835d78804da
if [ -e "$out" ]; then echo BATCH_ALREADY_LAUNCHED; cat "$base/jobs.json" 2>/dev/null || true; exit 0; fi
python3 -c "import json,sys;t=json.load(open(sys.argv[1]));sys.exit(0 if t.get('native_restored') else 1)" "$prev/run/terminal.json"
echo "$rsha  $receipt" | sha256sum -c -
test -x "$PY"
command -v tmux >/dev/null
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
jobs="0:parcae_dot_p2c4c2_mu2_lr2e3_pbatch_p1q50_d2048_eqt 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_p1q50_p1c6c1_d2048_eqw2 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_p1q50_p1c6c1_d2048_eqw2 2:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_eqw2 3:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_eqw2 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_eqw2 5:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_eqw2 6:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_eqw2 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_p1q50_p1c6c1_eqw2 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr1e3_p1q50_p1c6c1_eqw2 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_preall_eqw2 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_preall_eqw2 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_preff1024_eqw2 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_preff1024_eqw2 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_preh3hd64_eqw2 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_preh3hd64_eqw2 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_preh3_eqw2 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_preh3_eqw2 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_prehd64_eqw2 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_prehd64_eqw2 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p0c7c1_eqw2 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p0c7c1_eqw2 0:parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_eqw2 1:parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_eqw2 1:parcae_dotct_p2c4c2_mu2_lr2e3_pbatch_p1q50_eqw2 2:parcae_dotct_p2c4c2_mu2_lr2e3_pbatch_p1q50_eqw2"
cmd="DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/node_dot_queue.py --base $base --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --inspection $receipt --inspection-sha256 $rsha --jobs $jobs > $out/supervisor.log 2>&1"
tmux new-session -d -s dotl166_20261206 -c "$src" "$cmd"
tmux set-option -w -t dotl166_20261206 remain-on-exit on
echo LAUNCHED_TMUX dotl166_20261206
sleep 200
tmux ls 2>/dev/null || true
tail -n 30 "$out/supervisor.log" | cut -c1-300
cat "$base/jobs.json" 2>/dev/null | head -c 1500 || echo NO_JOBS_YET
ls -la /mnt/local/_gpu_guard/
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
