#1 +240+a
#th2-pq5r-dot-l76-l79-launch-20261129-a01
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
date -u
hostname
prev=/mnt/local/_outputs/deep-llms_th2/dot_l71_20261129
out=/mnt/local/_outputs/deep-llms_th2/dot_l76_20261129
src=$out/src
base=$out/run
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
receipt=$prev/inspection-a01.json
if [ -e "$out" ]; then echo L76_ALREADY_LAUNCHED; cat "$base/jobs.json" 2>/dev/null || true; exit 0; fi
python3 -c "import json,sys;t=json.load(open(sys.argv[1]));sys.exit(0 if t.get('native_restored') else 1)" "$prev/run/terminal.json"
echo "78263a4b6cc09b1d7d529319890c1b1e99e6cbd19196fbd788d96067660e0401  $receipt" | sha256sum -c -
test -x "$PY"
command -v tmux >/dev/null
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
jobs="0:dotpair_c4_r1_inj_lin_si_coda_we_lr14_4x 1:dotpair_c4_r1_inj_lin_si_coda_we_lr14_4x 0:dotpair_c4_r1_inj_lin_si_coda_we_tmid2_lr14_4x 1:dotpair_c4_r1_inj_lin_si_coda_we_tmid2_lr14_4x 0:dotpair_c4_r1_inj_lin_si_coda_we_tmid123_lr14_4x 1:dotpair_c4_r1_inj_lin_si_coda_we_tmid123_lr14_4x 0:huginn_c4_r1_lr28_4x 1:huginn_c4_r1_lr28_4x 0:huginn_c4_r1_lr28_fullbp_4x 1:huginn_c4_r1_lr28_fullbp_4x 0:dotpair_rand_inj_mlp768_si_coda_we_lr14_4x 1:dotpair_rand_inj_mlp768_si_coda_we_lr14_4x 0:dotpair_rand_inj_mlp2048_si_coda_we_lr14_4x 1:dotpair_rand_inj_mlp2048_si_coda_we_lr14_4x 0:dotpair_rand_inj_mlp768x2_si_coda_we_lr14_4x 1:dotpair_rand_inj_mlp768x2_si_coda_we_lr14_4x 0:dotpair_rand_inj_lin_si_coda_we_ellis_lr28_4x 1:dotpair_rand_inj_lin_si_coda_we_ellis_lr28_4x 0:dotpair_rand_inj_lin_si_coda_we_ellis_lr14_4x 1:dotpair_rand_inj_lin_si_coda_we_ellis_lr14_4x 0:dotpair_rand_inj_lin_si_coda_we_lr05_d2048_4x 1:dotpair_rand_inj_lin_si_coda_we_lr05_d2048_4x 0:huginn_r3_lr14_d2048_4x 1:huginn_r3_lr14_d2048_4x 0:huginn_r3_lr20_fullbp_d1536_4x 1:huginn_r3_lr20_fullbp_d1536_4x 0:huginn_r3_lr28_fullbp_d1536_4x 1:huginn_r3_lr28_fullbp_d1536_4x 0:huginn_r3_lr56_d1024_4x 1:huginn_r3_lr56_d1024_4x"
cmd="$PY -u scripts/node_dot_queue.py --base $base --rows $data/norm/local_rows --requests $data/downstream/requests.json --inspection $receipt --inspection-sha256 78263a4b6cc09b1d7d529319890c1b1e99e6cbd19196fbd788d96067660e0401 --jobs $jobs > $out/supervisor.log 2>&1"
tmux new-session -d -s dotl76_20261129 -c "$src" "$cmd"
tmux set-option -w -t dotl76_20261129 remain-on-exit on
echo LAUNCHED_TMUX dotl76_20261129
sleep 200
tmux ls 2>/dev/null || true
tail -n 30 "$out/supervisor.log" | cut -c1-300
cat "$base/jobs.json" 2>/dev/null || echo NO_JOBS_YET
ls -la /mnt/local/_gpu_guard/
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
