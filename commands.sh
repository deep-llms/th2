#1 +60+a
#th2-wbpa-dot-c12b-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'Council R09 / R12 plan (a mechanism on the learnable base; the deeper-trained reference): on the two GPUs of the finished evaluations - D2 (CAC) on chain12 cap 4, and the chain12 cap-8 base, seed 4, Muon, v2 scoring, k 1-11, R up to 32; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
pout=$O/dot_c12b_20261226
psrc=$O/dot_hfz_20261226/src
if [ -e "$pout" ]; then echo C12B_ALREADY_STARTED; tail -n 6 "$pout"/log_*.txt 2>/dev/null; exit 0; fi
qlen=1; "$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | grep -q '"queue": \[\]' && qlen=0
gpus=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1024 {print $1}' | head -n 2 | tr '\n' ' ')
set -- $gpus
[ $# -ge 1 ] && [ "$qlen" = "0" ] || { echo "NO_IDLE_GPU ($gpus, queue $qlen)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 0; }
ga=$1; gb=${2:-$1}; mkdir -p "$pout"; echo "D2 chain12 on GPU $ga, cap-8 base on GPU $gb"
for which in a b; do
  if [ $which = a ]; then g=$ga; arm=chain24_cac4; rt="2 4"; tag=cap4_cac; else g=$gb; arm=chain24_dot; rt="2 8"; tag=cap8; fi
  cat > "$pout/job_$tag.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
CUDA_VISIBLE_DEVICES=$g "$PY" -u -m scripts.dot_chain_pilot --arm $arm --seed 4 --r-train $rt --queries 8 --batch 512 --optim muon --chain-len 12 --depths 1 2 3 4 5 6 7 8 10 12 16 24 32 --device cuda --out "$pout/$tag/s4" > "$pout/log_$tag.txt" 2>&1
JOB
  tmux new-session -d -s dot_c12b_$tag "bash $pout/job_$tag.sh"
done
sleep 20; tmux ls | grep dot_c12b
