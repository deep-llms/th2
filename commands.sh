#1 +60+a
#th2-pq5r-dot-e2x-prep-20261201-a01
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
date -u
hostname
out=/mnt/local/_outputs/deep-llms_th2
src=$out/dot_e2x_src_20261201
prep=$out/dot_e2x_prep_20261201
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
if [ -e "$src" ] || [ -e "$prep" ]; then echo E2X_PREP_ALREADY_LAUNCHED; cat "$prep/status.json" 2>/dev/null || true; exit 0; fi
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
test -x "$PY"
test -f "$data/norm/shards/00019/complete.json"
test -f "$data/norm/dot/e2_local_rebuild.json"
test -f "$data/norm/local_rows/manifest.json"
df -h /mnt/local | tail -1
ls "$data/raw/dclm" | wc -l
mkdir -p "$src" "$prep"
cp -r efficient_llm scripts resources "$src/"
(cd "$src" && find efficient_llm scripts resources -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$prep/src.sha256")
wc -l "$prep/src.sha256"
cmd="CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false $PY -u scripts/node_dot_e2x_prep.py --root $data --out $prep --workers 24 --python $PY > $prep/driver.log 2>&1"
tmux new-session -d -s dote2x20261201 -c "$src" "$cmd"
tmux set-option -w -t dote2x20261201 remain-on-exit on
echo LAUNCHED_TMUX dote2x20261201
sleep 45
tmux ls 2>/dev/null || true
cat "$prep/status.json" 2>/dev/null || echo NO_STATUS_YET
tail -5 "$prep/driver.log" 2>/dev/null || true
