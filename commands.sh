#1 +60+a
#th2-wbpa-dot-p12-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'Council R13 (agreed after cross-review): chain12 cap-4 s4 pilots P1 Async-DOT (sphere T_in + per-token pass skipping 0.4) and P2 GRR-DOT (gated register overwrite) on the two small GPUs, then their post-cap evaluation (base / past-cap hard freeze 0.1 / 0.15); and evaluation-only Codex projection (proj / projlen) on the chain12 base; prints the chain12 D2 and cap-8 results; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
c12b=$O/dot_c12b_20261226
echo '=== chain12 D2 / cap 8'; for t in cap4_cac cap8; do grep -v Warning $c12b/log_$t.txt 2>/dev/null | grep -E "^R(4|8|16|32) |DONE"; done
pout=$O/dot_p12_20261226
psrc=$pout/src
if [ -e "$pout" ]; then echo P12_ALREADY_STARTED; exit 0; fi
qlen=1; "$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | grep -q '"queue": \[\]' && qlen=0
gpus=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1024 {print $1}' | head -n 2 | tr '\n' ' ')
set -- $gpus
[ $# -ge 1 ] && [ "$qlen" = "0" ] || { echo "NO_IDLE_GPU ($gpus, queue $qlen)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 0; }
ga=$1; gb=${2:-$1}; echo "P1 + projection on GPU $ga, P2 on GPU $gb"
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
grep -q _recur_p12 "$psrc/efficient_llm/warm_order/dot_recurrent.py" && grep -q projlen "$psrc/scripts/chain_post_cap_eval.py" && grep -q hfzm "$psrc/scripts/chain_post_cap_eval.py" || { echo OLD_CODE; exit 0; }
for which in a b; do
  if [ $which = a ]; then g=$ga; arm=chain24_async; else g=$gb; arm=chain24_grr; fi
  cat > "$pout/job_$arm.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
CUDA_VISIBLE_DEVICES=$g "$PY" -u -m scripts.dot_chain_pilot --arm $arm --seed 4 --r-train 2 4 --queries 8 --batch 512 --optim muon --chain-len 12 --depths 1 2 3 4 5 6 7 8 10 12 16 24 32 --device cuda --out "$pout/$arm/s4" > "$pout/log_$arm.txt" 2>&1
CUDA_VISIBLE_DEVICES=$g "$PY" -u -m scripts.chain_post_cap_eval --arm-name $arm --run "$pout/$arm/s4" --chain-len 12 --queries 8 --cap 4 --configs base hfzm0.1 hfzm0.15 --depths 4 8 16 32 --device cuda --output "$pout/$arm/post" > "$pout/log_post_$arm.txt" 2>&1
JOB
  tmux new-session -d -s dot_p12_$arm "bash $pout/job_$arm.sh"
done
cat > "$pout/job_proj.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
CUDA_VISIBLE_DEVICES=$ga "$PY" -u -m scripts.chain_post_cap_eval --run $O/dot_chain12_20261226/cap4/chain24_dot/s4 --chain-len 12 --queries 8 --cap 4 --configs base proj projlen hfzm0.1 hfzm0.15 --depths 4 5 6 8 12 16 32 --device cuda --output "$pout/proj" > "$pout/log_proj.txt" 2>&1
JOB
tmux new-session -d -s dot_p12_proj "bash $pout/job_proj.sh"
sleep 25; tmux ls | grep dot_p12
