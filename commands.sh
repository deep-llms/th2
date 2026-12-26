#1 +40+a
#th2-wbpa-dot-r22c-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 DOT_NO_CKPT_MAX=8
printf 'Council R22 (Gemini and Claude agree; Codex is at its usage limit until about 22:44 SGT, its review follows): carry16 pilots on the sph1 base, s4 - carry16_linked (per-row random column labels, linked quadruples: no fixed-name shortcut) standard / depth-k (R = k + 1, full backprop) / B-Retain (read at every pass t >= k + 1) / B-perm control / Cap8, and plain carry16 sph1 standard / Cap8; shared claim queue with a tmux waiter on free GPUs the pool does not need; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
pout=$O/dot_r22c_20261226
if [ -e "$pout" ]; then echo R22C_ALREADY_STARTED; exit 0; fi
src=$pout/src
mkdir -p "$src/docs/results/local_rows_20261126" "$pout/claim"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "retainperm" "$src/scripts/dot_carry_pilot.py" && grep -q "carry_width" "$src/efficient_llm/warm_order/dot_synth.py" || { echo OLD_SRC; exit 0; }
J=$pout/jobs.txt
C="\$PY -u -m scripts.dot_carry_pilot --arm chain24_sph1 --seed 4 --device cuda"
echo "$C --r-train 2 4 --linked --out $pout/carryL_sph1_std_s4 > $pout/carryL_sph1_std_s4.log 2>&1" >> $J
echo "$C --r-train 2 4 --linked --mode retain --out $pout/carryL_sph1_retain_s4 > $pout/carryL_sph1_retain_s4.log 2>&1" >> $J
echo "$C --r-train 2 4 --linked --mode depthk --out $pout/carryL_sph1_depthk_s4 > $pout/carryL_sph1_depthk_s4.log 2>&1" >> $J
echo "$C --r-train 2 4 --linked --mode retainperm --out $pout/carryL_sph1_retainperm_s4 > $pout/carryL_sph1_retainperm_s4.log 2>&1" >> $J
echo "$C --r-train 2 8 --linked --out $pout/carryL_sph1_cap8_s4 > $pout/carryL_sph1_cap8_s4.log 2>&1" >> $J
echo "$C --r-train 2 4 --out $pout/carry_sph1_std_s4 > $pout/carry_sph1_std_s4.log 2>&1" >> $J
echo "$C --r-train 2 8 --out $pout/carry_sph1_cap8_s4 > $pout/carry_sph1_cap8_s4.log 2>&1" >> $J
wc -l < $J
cat > "$pout/worker.sh" <<WORKER
export CUBLAS_WORKSPACE_CONFIG=:4096:8 DOT_NO_CKPT_MAX=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
cd "$src"
GPU=\$1; N=\$(wc -l < "$J"); PY="$PY"
for i in \$(seq 1 \$N); do
  mkdir "$pout/claim/\$i" 2>/dev/null || continue
  line=\$(sed -n "\${i}p" "$J")
  CUDA_VISIBLE_DEVICES=\$GPU bash -c "PY=\$PY; \$line"
  echo "END \$i rc \$? GPU \$GPU \$(date -u +%H:%M) \$(echo \$line | cut -c1-90)"
done
echo "WORKER_DONE GPU \$GPU \$(date -u +%H:%M)"
WORKER
# waiter: every 60 s, start one worker per GPU that is free (< 1 GB, not in the pool's running map) beyond the pool's own
# queued jobs, up to 4 workers; ends when 4 run or every job is claimed (at most 6 h)
cat > "$pout/waiter.sh" <<WAITER
pout="$pout"; PY="$PY"; POOL="$POOL"
WAITER
cat >> "$pout/waiter.sh" <<'WAITER'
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
started=""
for it in $(seq 1 360); do
  N=$(wc -l < "$pout/jobs.txt"); C=$(ls "$pout/claim" | wc -l)
  [ "$C" -ge "$N" ] && { echo "ALL_CLAIMED $(date -u +%H:%M)"; break; }
  qlen=$("$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | "$PY" -c "import json,sys
try:
    print(len(json.JSONDecoder().raw_decode(sys.stdin.read().lstrip())[0].get('queue', [])))
except Exception:
    print(99)" || echo 99)
  if [ "$qlen" -lt 99 ]; then
    for g in $(pool_free_gpus | tr ' ' '\n' | sed '/^$/d' | tail -n +$((qlen + 1))); do
      case " $started " in *" $g "*) continue;; esac
      [ $(echo $started | wc -w) -ge 4 ] && break
      tmux new-session -d -s dot_r22c_$g "bash $pout/worker.sh $g > $pout/log_w$g.txt 2>&1"
      started="$started $g"; echo "STARTED worker GPU $g $(date -u +%H:%M)"
      sleep 50  # let the started job claim memory before the next free-GPU read
    done
  fi
  [ $(echo $started | wc -w) -ge 4 ] && { echo "FOUR_WORKERS $(date -u +%H:%M)"; break; }
  sleep 60
done
WAITER
tmux new-session -d -s dot_r22c_wait "bash $pout/waiter.sh > $pout/log_waiter.txt 2>&1"
sleep 3; tmux ls | grep dot_r22c; wc -l < $J; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
