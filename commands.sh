#1 +240+a
#th2-gepj-dot-l185-launch-20261209-a01
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
date -u
hostname
prev=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l184_20261208
out=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l185_20261209
src=$out/src
base=$out/run
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
receipt=$prev/inspection-a01.json
rsha=1d9aba6a987623ff391093a1af52202481dee353736c2ccd6b1de17b751c2658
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
jobs="0:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d1536_eqt2x 0:parcae_gpt8_lr8e3_d1536_eqt2x 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d2048_eqt2x 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d2048_eqt2x 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d2048_eqt 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d2048_eqt 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr28e4_p1q50_p1c6c1_parsched_d2048_eqt 2:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d1536_eqt 3:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d1536_eqt 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_warmcool50_eqw2 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_warmcool50_eqw2 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_hwscalar_eqw2 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_hwtok_eqw2 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_lens_eqw2 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_hwlens_eqw2"
cmd="DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/node_dot_queue.py --base $base --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --inspection $receipt --inspection-sha256 $rsha --downstream-r1 --jobs $jobs > $out/supervisor.log 2>&1"
tmux new-session -d -s dotl185_20261206 -c "$src" "$cmd"
tmux set-option -w -t dotl185_20261206 remain-on-exit on
echo LAUNCHED_TMUX dotl185_20261206
sleep 200
tmux ls 2>/dev/null || true
tail -n 30 "$out/supervisor.log" | cut -c1-300
cat "$base/jobs.json" 2>/dev/null | head -c 1500 || echo NO_JOBS_YET
ls -la /mnt/local/_gpu_guard/
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
