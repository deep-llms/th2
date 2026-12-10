#1 +240+a
#th2-gepj-dot-l201-launch-20261210-a01
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
date -u
hostname
prev=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l200_20261210
out=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l201_20261210
src=$out/src
base=$out/run
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
receipt=$prev/inspection-a01.json
rsha=cc0be1d0055a324cf97fe4559b56f2c5763dc99f2b774f846bd08ccc64f81662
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
jobs="0:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tdecay_eqw2 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tdecay_eqw2 0:parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_exidentity_eqw2 0:parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_exskip_eqw2 0:parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_extout_eqw2 0:parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_extoutnonorm_eqw2 0:parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_extoutx0_eqw2 0:parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_eqw2 0:parcae_dotcomb_p1c6c1_mu2_lr14e4_pbatch_p1q50_eqw2 0:huginn_p2c4c2_r1_lr28_skip_eqw3 0:huginn_p2c4c2_r1_lr28_toutfull_eqw3 0:huginn_p2c4c2_r1_lr28_toutx0_eqw3 0:huginn_p2c4c2_r1_lr28_loopt_eqw3 1:parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_exidentity_eqw2 1:parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_exskip_eqw2 1:parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_extout_eqw2 1:parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_extoutnonorm_eqw2 1:parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_extoutx0_eqw2 1:parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_eqw2 1:parcae_dotcomb_p1c6c1_mu2_lr14e4_pbatch_p1q50_eqw2 1:huginn_p2c4c2_r1_lr28_skip_eqw3 1:huginn_p2c4c2_r1_lr28_toutfull_eqw3 1:huginn_p2c4c2_r1_lr28_toutx0_eqw3 1:huginn_p2c4c2_r1_lr28_loopt_eqw3"
cmd="DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/node_dot_queue.py --base $base --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --inspection $receipt --inspection-sha256 $rsha --downstream-r1 --jobs $jobs > $out/supervisor.log 2>&1"
tmux new-session -d -s dotl201_20261206 -c "$src" "$cmd"
tmux set-option -w -t dotl201_20261206 remain-on-exit on
echo LAUNCHED_TMUX dotl201_20261206
sleep 200
tmux ls 2>/dev/null || true
tail -n 30 "$out/supervisor.log" | cut -c1-300
cat "$base/jobs.json" 2>/dev/null | head -c 1500 || echo NO_JOBS_YET
ls -la /mnt/local/_gpu_guard/
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
