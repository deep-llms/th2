#1 +60+a
#th2-wbpa-dot-r16c-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'Council R16 chain12 batch (agreed by Codex, Gemini and Claude): confirm where the sphere normalisation acts - pass 1 only (sph1) and passes >= 2 only (sph2) on s5 / s6 - and the chain version of the DCLM (B) arm, Chen at T_in only with DOT T_out kept (s4); each with the past-cap hard freeze; only on free GPUs not used by the pool; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
pout=$O/dot_r16c_20261226
psrc=$pout/src
if [ -e "$pout" ]; then echo R16C_ALREADY_STARTED; exit 0; fi  # more GPUs: wbpa_r14c_addworker
qlen=$("$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | "$PY" -c "import json,sys
try:
    print(len(json.JSONDecoder().raw_decode(sys.stdin.read().lstrip())[0].get('queue', [])))
except Exception:
    print(99)" || echo 99)
# idle GPUs for out-of-pool jobs: < 1 GB used AND not in the pool's "running" map (a pool job between its fit and its
# downstream stages shows < 1 GB); prints a space-separated list
pool_free_gpus() {
  local busy
  busy=$("$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | "$PY" -c "import json,sys
try:
    d = json.JSONDecoder().raw_decode(sys.stdin.read().lstrip())[0]; print(' '.join(str(k) for k in d.get('running', {})))
except Exception:
    print('ALL')" || echo ALL)
  [ "$busy" = ALL ] && return 0
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v busy=" $busy " '$2 < 1024 && index(busy, " " $1 " ") == 0 {print $1}' | tr '\n' ' '
}
gpus=$(pool_free_gpus | tr ' ' '\n' | sed '/^$/d' | tail -n +$((qlen + 1)) | head -n 3 | tr '\n' ' ')
set -- $gpus
[ $# -ge 1 ] && [ "$qlen" -lt 99 ] || { echo "NO_IDLE_GPU ($gpus, queue $qlen)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 0; }
G=("$@"); echo "chain12 R14 batch on GPU(s) ${G[*]}"
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
grep -q chain24_botin "$psrc/scripts/dot_chain_pilot.py" || { echo OLD_PILOT; exit 0; }
grep -q "cfg.startswith('tau')" "$psrc/scripts/chain_post_cap_eval.py" || { echo OLD_POST; exit 0; }
TRAIN='CUDA_VISIBLE_DEVICES=$GPU "$PY" -u -m scripts.dot_chain_pilot --arm $ARM --seed $SEED --r-train 2 4 --queries 8 --batch 512 --optim muon --chain-len 12 --depths 1 2 3 4 5 6 7 8 10 12 16 24 32 --device cuda --out "$OUT" > "$OUT.log" 2>&1'
POST='CUDA_VISIBLE_DEVICES=$GPU "$PY" -u -m scripts.chain_post_cap_eval --arm-name $EARM --run "$RUN" --chain-len 12 --queries 8 --cap 4 --configs $CFGS --depths 4 8 16 32 --device cuda --output "$POUT" > "$POUT.log" 2>&1'
# job lines: train ARM SEED POSTCFGS  |  eval EARM RUN TAG CFGS
TAUS="base tau1 tau0.675 tau0.707 hfzm0.15"
cat > "$pout/jobs.txt" <<JOBS
train chain24_sph1 5 base hfzm0.1 hfzm0.15
train chain24_sph2 5 base hfzm0.1 hfzm0.15
train chain24_botin 4 base hfzm0.1 hfzm0.15
train chain24_sph1 6 base hfzm0.1 hfzm0.15
train chain24_sph2 6 base hfzm0.1 hfzm0.15
JOBS
sed -i '/^$/d' "$pout/jobs.txt"
mkdir -p "$pout/claim"
cat > "$pout/worker.sh" <<WORKER
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
GPU=\$1; PY="$PY"; pout="$pout"
N=\$(wc -l < "\$pout/jobs.txt")
for i in \$(seq 1 \$N); do
  mkdir "\$pout/claim/\$i" 2>/dev/null || continue
  set -- \$(sed -n "\${i}p" "\$pout/jobs.txt")
  kind=\$1; a1=\$2; a2=\$3; shift 3
  if [ "\$kind" = train ]; then
    ARM=\$a1; SEED=\$a2; OUT=\$pout/\${a1}_s\${a2}
    CUDA_VISIBLE_DEVICES=\$GPU "\$PY" -u -m scripts.dot_chain_pilot --arm \$ARM --seed \$SEED --r-train 2 4 --queries 8 --batch 512 --optim muon --chain-len 12 --depths 1 2 3 4 5 6 7 8 10 12 16 24 32 --device cuda --out "\$OUT" > "\$OUT.log" 2>&1
    EARM=\$ARM; RUN=\$OUT; POUT=\$OUT/post
  else
    EARM=\$a1; RUN=\$a2; tag=\$1; shift; POUT=\$pout/eval_\$tag
  fi
  CUDA_VISIBLE_DEVICES=\$GPU "\$PY" -u -m scripts.chain_post_cap_eval --arm-name \$EARM --run "\$RUN" --chain-len 12 --queries 8 --cap 4 --configs \$* --depths 4 8 16 32 --device cuda --output "\$POUT" > "\$POUT.log" 2>&1
  echo "END \$i \$kind \$a1 \$a2 GPU \$GPU \$(date -u +%H:%M)"
done
echo "WORKER_DONE GPU \$GPU \$(date -u +%H:%M)"
WORKER
for g in "${G[@]}"; do tmux new-session -d -s dot_r16c_$g "bash $pout/worker.sh $g > $pout/log_$g.txt 2>&1"; done
sleep 10; tmux ls | grep dot_r16c; cat -n "$pout/jobs.txt" | cut -c1-120; ls "$pout/claim"
