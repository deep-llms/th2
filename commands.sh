#1 +40+a
#th2-wbpa-dot-r24-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 DOT_NO_CKPT_MAX=8
printf 'R24 on carry16_linked (sph1 base, council-agreed): randR_fullbp (R ~ U{2..6}, full backprop, last-pass loss) s4 / s5, DASH-BP (passes 1-2 and n+1..n+2 with gradient around a no-grad bridge, n = 2 w.p. 1/3 else U{3..14}, L = 0.2 L2 + 0.8 L(n+2)) s4 / s5, and the evaluation-only prefix replay (pcycle / pfix5 past R6) on lastread s4, B-Retain s4 and B-Retain s5; shared claim queue with a tmux waiter on free GPUs the pool does not need; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
pout=$O/dot_r24_20261226
if [ -e "$pout" ]; then echo R24_ALREADY_STARTED; exit 0; fi
src=$pout/src
mkdir -p "$src/docs/results/local_rows_20261126" "$pout/claim"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "install_prefix_replay" "$src/scripts/dot_carry_pilot.py" && grep -q "pairbits" "$src/scripts/dot_carry_pilot.py" && grep -q "carry_width" "$src/efficient_llm/warm_order/dot_synth.py" || { echo OLD_SRC; exit 0; }
J=$pout/jobs.txt
C="\$PY -u -m scripts.dot_carry_pilot --arm chain24_sph1 --device cuda --linked --depths 1 2 3 4 5 6 8 10 12 16 24 32"
r22c=$O/dot_r22c_20261226; r22d=$O/dot_r22d_20261226
for r in $r22d/carryL_lastread_s4 $r22c/carryL_sph1_retain_s4 $r22d/carryL_retain_s5; do [ -s $r/terminal.pt ] || echo "MISSING $r"; done
echo "$C --post pcycle pfix5 --cap 6 --eval-run $r22d/carryL_lastread_s4 --out $pout/replay_lastread_s4 > $pout/replay_lastread_s4.log 2>&1" >> $J
echo "$C --post pcycle pfix5 --cap 6 --eval-run $r22c/carryL_sph1_retain_s4 --out $pout/replay_retain_s4 > $pout/replay_retain_s4.log 2>&1" >> $J
echo "$C --post pcycle pfix5 --cap 6 --eval-run $r22d/carryL_retain_s5 --out $pout/replay_retain_s5 > $pout/replay_retain_s5.log 2>&1" >> $J
echo "$C --r-train 2 6 --mode standard --full-bp --post hfzm0.15 --seed 4 --out $pout/carryL_randRfbp_s4 > $pout/carryL_randRfbp_s4.log 2>&1" >> $J
echo "$C --r-train 2 4 --mode dash --dash-nmax 14 --post hfzm0.15 --seed 4 --out $pout/carryL_dash_s4 > $pout/carryL_dash_s4.log 2>&1" >> $J
echo "$C --r-train 2 6 --mode standard --full-bp --post hfzm0.15 --seed 5 --out $pout/carryL_randRfbp_s5 > $pout/carryL_randRfbp_s5.log 2>&1" >> $J
echo "$C --r-train 2 4 --mode dash --dash-nmax 14 --post hfzm0.15 --seed 5 --out $pout/carryL_dash_s5 > $pout/carryL_dash_s5.log 2>&1" >> $J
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
      tmux new-session -d -s dot_r24_$g "bash $pout/worker.sh $g > $pout/log_w$g.txt 2>&1"
      started="$started $g"; echo "STARTED worker GPU $g $(date -u +%H:%M)"
      sleep 50  # let the started job claim memory before the next free-GPU read
    done
  fi
  [ $(echo $started | wc -w) -ge 4 ] && { echo "FOUR_WORKERS $(date -u +%H:%M)"; break; }
  sleep 60
done
WAITER
tmux new-session -d -s dot_r24_wait "bash $pout/waiter.sh > $pout/log_waiter.txt 2>&1"
sleep 3; tmux ls | grep dot_r24; wc -l < $J; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
