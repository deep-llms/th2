#1 +240+a
#th2-gepj-dot-l139-launch-20261204-a01
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
date -u
hostname
prev=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l137_20261204
out=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l139_20261204
src=$out/src
base=$out/run
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
receipt=$prev/inspection-a01.json
rsha=3766217816d6fa5e585b14d4bedd4c5f0c8d66ebcd0560fcf769010908b694e7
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
jobs="0:parcae_dotrot_sign_ffn_p2c4c2_mu2_lr4e3_4x 0:parcae_dotrot_blk64_ffn_p2c4c2_mu2_lr4e3_4x 0:parcae_dotrot_part25_ffn_p2c4c2_mu2_lr4e3_4x 0:parcae_dotrot_givens_ffn_p2c4c2_mu2_lr4e3_4x 0:parcae_dotrot_hd_ffn_p2c4c2_mu2_lr4e3_4x 0:parcae_dotrot_hdpow_ffn_p2c4c2_mu2_lr4e3_4x 0:parcae_dotrot_haar_ffn_p2c4c2_mu2_lr4e3_4x 0:parcae_dotrot_hd_qk_p2c4c2_mu2_lr4e3_4x 0:parcae_dot_p2c4c2_mu2_adamw_lr8p4e4_4x 0:parcae_dot_p2c4c2_mu2_adamw_lr2e3_4x 0:parcae_dot_p2c4c2_mu2_lr4e3_ourblk_4x 0:parcae_dotrot_hd_q_p2c4c2_mu2_lr4e3_4x 0:parcae_dotrot_hd_ffnqk_p2c4c2_mu2_lr4e3_4x 0:parcae_dotrot_haar_qk_p2c4c2_mu2_lr4e3_4x"
cmd="DOT_NO_CKPT_MAX=8 $PY -u scripts/node_dot_queue.py --base $base --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --inspection $receipt --inspection-sha256 $rsha --jobs $jobs > $out/supervisor.log 2>&1"
tmux new-session -d -s dotl139_20261204 -c "$src" "$cmd"
tmux set-option -w -t dotl139_20261204 remain-on-exit on
echo LAUNCHED_TMUX dotl139_20261204
sleep 200
tmux ls 2>/dev/null || true
tail -n 30 "$out/supervisor.log" | cut -c1-300
cat "$base/jobs.json" 2>/dev/null | head -c 1500 || echo NO_JOBS_YET
ls -la /mnt/local/_gpu_guard/
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
