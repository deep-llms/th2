#1 +240+a
#th2-gepj-dot-lrsweep-launch-20261203-a01
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
date -u
hostname
prev=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l126_l125_20261202
out=/mnt/local/_outputs/deep-llms_th2/dot_gepj_lrsweep_20261203
src=$out/src
base=$out/run
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
receipt=$prev/inspection-a01.json
rsha=018a5a2956be3b84f0d3124a4a394ea7ad3879e30a934bce4d17e5ef42eca42b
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
jobs="0:parcae_off_p2c4c2_mu2_lr2e3_d1536 0:parcae_off_p2c4c2_mu2_lr4e3_d1536 0:parcae_off_p2c4c2_mu2_lr8e3_d1536 0:parcae_gpt8_lr2e3_d1536 0:parcae_gpt8_lr4e3_d1536 0:parcae_gpt8_lr8e3_d1536 0:dense8_sq_lr05_fa_d1536 0:dense8_sq_lr07_fa_d1536 0:dense8_sq_lr10_fa_d1536 0:parcae_off_p2c4c2_mu2_lr2e3 0:parcae_off_p2c4c2_mu2_lr4e3 0:parcae_off_p2c4c2_mu2_lr8e3 0:parcae_gpt8_lr2e3 0:parcae_gpt8_lr4e3 0:parcae_gpt8_lr8e3 0:dense8_sq_lr07_fa 0:dense8_sq_lr10_fa 0:dense8_sq_lr14_fa"
cmd="DOT_NO_CKPT_MAX=8 $PY -u scripts/node_dot_queue.py --base $base --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --inspection $receipt --inspection-sha256 $rsha --jobs $jobs > $out/supervisor.log 2>&1"
tmux new-session -d -s dotlrsweep_20261203 -c "$src" "$cmd"
tmux set-option -w -t dotlrsweep_20261203 remain-on-exit on
echo LAUNCHED_TMUX dotlrsweep_20261203
sleep 200
tmux ls 2>/dev/null || true
tail -n 30 "$out/supervisor.log" | cut -c1-300
cat "$base/jobs.json" 2>/dev/null | head -c 1500 || echo NO_JOBS_YET
ls -la /mnt/local/_gpu_guard/
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
