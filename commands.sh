#1 +240+a
#th2-pq5r-dot-l82-launch-20261129-a01
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
date -u
hostname
prev=/mnt/local/_outputs/deep-llms_th2/dot_l76_20261129
out=/mnt/local/_outputs/deep-llms_th2/dot_l82_20261129
src=$out/src
base=$out/run
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
receipt=$prev/inspection-a01.json
if [ -e "$out" ]; then echo L82_ALREADY_LAUNCHED; cat "$base/jobs.json" 2>/dev/null || true; exit 0; fi
python3 -c "import json,sys;t=json.load(open(sys.argv[1]));sys.exit(0 if t.get('native_restored') else 1)" "$prev/run/terminal.json"
echo "5e3754a9344c34678cd5ab676f4005a5a76d23ea9be5f76a0e51b9ee33cc9eab  $receipt" | sha256sum -c -
test -x "$PY"
command -v tmux >/dev/null
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
jobs="0:dotpair_c4_r1_inj_lin_si_coda_we_lr10_d1536_4x 1:dotpair_c4_r1_inj_lin_si_coda_we_lr10_d1536_4x 0:huginn_c4_r1_lr20_d1536_4x 1:huginn_c4_r1_lr20_d1536_4x 0:dotpair_rand_inj_mlp4096_si_coda_we_lr10_d1536_4x 1:dotpair_rand_inj_mlp4096_si_coda_we_lr10_d1536_4x 0:dotpair_c4_r1_inj_lin_si_coda_we_lr10_4x 1:dotpair_c4_r1_inj_lin_si_coda_we_lr10_4x 0:huginn_c4_r1_lr20_4x 1:huginn_c4_r1_lr20_4x"
cmd="DOT_NO_CKPT_MAX=12 $PY -u scripts/node_dot_queue.py --base $base --rows $data/norm/local_rows --requests $data/downstream/requests.json --inspection $receipt --inspection-sha256 5e3754a9344c34678cd5ab676f4005a5a76d23ea9be5f76a0e51b9ee33cc9eab --jobs $jobs > $out/supervisor.log 2>&1"
tmux new-session -d -s dotl82_20261129 -c "$src" "$cmd"
tmux set-option -w -t dotl82_20261129 remain-on-exit on
echo LAUNCHED_TMUX dotl82_20261129
sleep 200
tmux ls 2>/dev/null || true
tail -n 30 "$out/supervisor.log" | cut -c1-300
cat "$base/jobs.json" 2>/dev/null || echo NO_JOBS_YET
ls -la /mnt/local/_gpu_guard/
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
