#1 +60+a
#th2-wbpa-dot-p1x-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'Council R13 follow-ups for P1 (Async-DOT passed the chain12 gate at R8 on s4): GPU A - P1 s5, then the sphere-only control (no pass skipping, Gemini) s4; GPU B - the row-shared mask control (Codex) s4; each with the past-cap hard-freeze evaluation; also prints the P1 s4 hard-freeze results; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
grep -v Warning $O/dot_p12_20261226/log_post_chain24_async.txt 2>/dev/null | grep -E "R(4|8|16|32) " | cut -c1-70
pout=$O/dot_p1x_20261226
psrc=$pout/src
if [ -e "$pout" ]; then echo P1X_ALREADY_STARTED; exit 0; fi
qlen=1; "$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | grep -q '"queue": \[\]' && qlen=0
gpus=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1024 {print $1}' | head -n 2 | tr '\n' ' ')
set -- $gpus
[ $# -ge 1 ] && [ "$qlen" = "0" ] || { echo "NO_IDLE_GPU ($gpus, queue $qlen)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 0; }
ga=$1; gb=${2:-$1}; echo "P1 s5 + sphere on GPU $ga, row-mask on GPU $gb"
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
grep -q chain24_asyrow "$psrc/scripts/dot_chain_pilot.py" || { echo OLD_PILOT; exit 0; }
run_one='CUDA_VISIBLE_DEVICES=$G "$PY" -u -m scripts.dot_chain_pilot --arm $ARM --seed $SEED --r-train 2 4 --queries 8 --batch 512 --optim muon --chain-len 12 --depths 1 2 3 4 5 6 7 8 10 12 16 24 32 --device cuda --out "$OUT" > "$OUT.log" 2>&1; CUDA_VISIBLE_DEVICES=$G "$PY" -u -m scripts.chain_post_cap_eval --arm-name $ARM --run "$OUT" --chain-len 12 --queries 8 --cap 4 --configs base hfzm0.1 hfzm0.15 --depths 4 8 16 32 --device cuda --output "$OUT/post" > "$OUT.post.log" 2>&1'
cat > "$pout/job_a.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
PY="$PY"
for spec in "chain24_async 5" "chain24_sphere 4"; do set -- \$spec; G=$ga; ARM=\$1; SEED=\$2; OUT=$pout/\$1_s\$2; $run_one; echo "END \$1 s\$2 \$(date -u +%H:%M)"; done
JOB
cat > "$pout/job_b.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
PY="$PY"
G=$gb; ARM=chain24_asyrow; SEED=4; OUT=$pout/chain24_asyrow_s4; $run_one; echo "END asyrow s4 \$(date -u +%H:%M)"
JOB
tmux new-session -d -s dot_p1x_a "bash $pout/job_a.sh > $pout/log_a.txt 2>&1"
tmux new-session -d -s dot_p1x_b "bash $pout/job_b.sh > $pout/log_b.txt 2>&1"
sleep 10; tmux ls | grep dot_p1x
