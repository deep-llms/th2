#1 +60+a
#th2-wbpa-dot-chain8b-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'Council R09 / R11 (D1 / D2 on the synthetic base that learns): the chain8 base learned (k 1-7 at R4 >= 98.9%%) and collapses past its cap (R32 k1 38%%) - on the idle GPU (memory < 1 GiB, pool queue empty): chain8 cap 8 base, D1 (APR) cap 4, D2 (CAC) cap 4, seed 4, Muon, v2 scoring; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
pout=$O/dot_chain8b_20261226
psrc=$O/dot_wbpa_r11_20261226/src
if [ -e "$pout" ]; then echo CHAIN8B_ALREADY_STARTED; tail -n 6 "$pout"/log_job.txt 2>/dev/null; exit 0; fi
grep -q "chain-len" "$psrc/scripts/dot_chain_pilot.py" || { echo OLD_PILOT; exit 0; }
qlen=1; "$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | grep -q '"queue": \[\]' && qlen=0
g=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1024 {print $1}' | head -n 1)
[ -n "$g" ] && [ "$qlen" = "0" ] || { echo "NO_IDLE_GPU (gpu '$g' queue $qlen)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 0; }
mkdir -p "$pout"; echo "chain8 follow-ups on idle GPU $g"
cat > "$pout/job.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
for spec in "chain24_dot 2 8 cap8" "chain24_apr 2 4 cap4" "chain24_cac4 2 4 cap4"; do
  set -- \$spec
  echo "START \$1 \$4 \$(date -u +%H:%M)"
  CUDA_VISIBLE_DEVICES=$g "$PY" -u -m scripts.dot_chain_pilot --arm \$1 --seed 4 --r-train \$2 \$3 --queries 8 --batch 512 --optim muon --chain-len 8 --depths 1 2 3 4 5 6 7 8 12 16 24 32 --device cuda --out "$pout/\$4/\$1/s4" > "$pout/log_\$4_\$1.txt" 2>&1
  echo "END \$1 \$4 \$(date -u +%H:%M)"; grep -v Warning "$pout/log_\$4_\$1.txt" | grep -E "^R|DONE" | tail -n 13
done
JOB
tmux new-session -d -s dot_chain8b "bash $pout/job.sh > $pout/log_job.txt 2>&1"
sleep 20; cat "$pout"/log_job.txt
