#1 +60+a
#th2-wbpa-dot-chain12-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'Council R12 (Codex agreed; Gemini proposed the 12-node milestone in R09): chain12 cap-4 base on the idle GPU - 4 x 12 nodes, k 1-4 in training, R 2-4, backprop 2, Muon, v2 scoring, measured at every k 1-11 (main group k 9-11, about 5 loops at 2 edges per loop) and R up to 32, seed 4; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
pout=$O/dot_chain12_20261226
psrc=$pout/src
if [ -e "$pout" ]; then echo CHAIN12_ALREADY_STARTED; tail -n 6 "$pout"/log_job.txt 2>/dev/null; exit 0; fi
qlen=1; "$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | grep -q '"queue": \[\]' && qlen=0
g=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1024 {print $1}' | head -n 1)
[ -n "$g" ] && [ "$qlen" = "0" ] || { echo "NO_IDLE_GPU (gpu '$g' queue $qlen)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 0; }
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
grep -q "every k from 1 to chain length" "$psrc/scripts/dot_chain_pilot.py" || { echo OLD_PILOT; exit 0; }
echo "chain12 base on idle GPU $g"
cat > "$pout/job.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
echo "START chain12 cap4 \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=$g "$PY" -u -m scripts.dot_chain_pilot --arm chain24_dot --seed 4 --r-train 2 4 --queries 8 --batch 512 --optim muon --chain-len 12 --depths 1 2 3 4 5 6 7 8 10 12 16 24 32 --device cuda --out "$pout/cap4/chain24_dot/s4" > "$pout/log_cap4.txt" 2>&1
echo "END chain12 cap4 \$(date -u +%H:%M)"; grep -v Warning "$pout/log_cap4.txt" | grep -E "^R|DONE" | tail -n 14
JOB
tmux new-session -d -s dot_chain12 "bash $pout/job.sh > $pout/log_job.txt 2>&1"
sleep 20; cat "$pout"/log_job.txt
