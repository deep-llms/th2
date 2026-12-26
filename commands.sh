#1 +40+a
#th2-wbpa-dot-r20b-20261226-a03
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 DOT_NO_CKPT_MAX=8
printf 'Council R20 (agreed by all three; user: extra loops must raise performance on hard tasks): one shared claim queue; a tmux waiter starts a worker on each GPU that becomes free (not used or needed by the pool), up to 4 - first the user RAM-DOT phase 1 (evaluation only: core keys held past the cap on chain12 base / sph1 s4-s6 and DCLM r2fix / Cap2), then carry16 base pilots (s4, s5), DAC test-time evaluation on chain12 sph1 (s4-s6), the RAS chain12 pilot (s4), then the math suite at 2 / 4 / 8 / 16 / 1 / 32 loops on six DCLM s4 checkpoints; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
pout=$O/dot_r20b_20261226
if [ -e "$pout" ]; then echo R20B_ALREADY_STARTED; exit 0; fi
src=$pout/src
mkdir -p "$src/docs/results/local_rows_20261126" "$pout/claim"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q chain24_ras "$src/scripts/dot_chain_pilot.py" && grep -q "dacg" "$src/scripts/chain_post_cap_eval.py" && grep -q "kvhold" "$src/scripts/chain_post_cap_eval.py" && test -f "$src/scripts/dot_carry_pilot.py" || { echo OLD_SRC; exit 0; }
gunzip -c "$src/resources/downstream_math_20261216/requests_math.json.gz" > "$pout/requests_math.json"
echo "31531ca345d7e144bbab935edb79f63991b11e1438394b5ff3fc658fd741310b  $pout/requests_math.json" | sha256sum -c - || { echo MATH_REQ_SHA_FAIL; exit 0; }
J=$pout/jobs.txt
CH="--chain-len 12 --queries 8 --cap 4"
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
# RAM-DOT phase 1 first (docs/DOT_STATIONARY_KEYS_DYNAMIC_VALUES_20261226.md; evaluation only, minutes): core keys held
for spec in "chain24_dot $O/dot_chain12_20261226/cap4/chain24_dot/s4 base_s4" "chain24_dot $O/dot_d2s5_20261226/chain24_dot_s5 base_s5" "chain24_dot $O/dot_sph3_20261226/chain24_dot_s6 base_s6" "chain24_sph1 $O/dot_r14c_20261226/chain24_sph1_s4 sph1_s4" "chain24_sph1 $O/dot_r16c_20261226/chain24_sph1_s5 sph1_s5" "chain24_sph1 $O/dot_r16c_20261226/chain24_sph1_s6 sph1_s6"; do
  set -- $spec
  echo "\$PY -u -m scripts.chain_post_cap_eval --arm-name $1 --run $2 $CH --configs base vhold khold khold1 khold2 kvhold --depths 2 4 6 8 12 16 24 32 --device cuda --output $pout/ram_$3 > $pout/ram_$3.log 2>&1" >> $J
done
for spec in "r2fix_s4 $O/dot_wbpa_l250_20261217/run/s4/${P}r2fix_eqw2 ${P}r2fix_eqw2" "cap2_s4 $O/dot_wbpa_cap2_20261226/run/s4/${P}tr_cap2_eqtx_2x ${P}tr_cap2_eqtx_2x"; do
  set -- $spec
  echo "\$PY -u -m scripts.lm_post_cap_eval --rows $data/norm/local_rows_e2x --run $2 --arm $3 --seed 4 --cap 2 --configs base vhold khold khold1 kvhold --depths 1 2 3 4 6 8 16 --device cuda --output $pout/ram_lm_$1 > $pout/ram_lm_$1.log 2>&1" >> $J
done
echo "\$PY -u -m scripts.dot_carry_pilot --arm chain24_dot --seed 4 --r-train 2 4 --device cuda --out $pout/carry_dot_s4 > $pout/carry_dot_s4.log 2>&1" >> $J
for sd in 4 5 6; do
  run=$O/dot_r14c_20261226/chain24_sph1_s4; [ $sd != 4 ] && run=$O/dot_r16c_20261226/chain24_sph1_s$sd
  echo "\$PY -u -m scripts.chain_post_cap_eval --arm-name chain24_sph1cac --run $run $CH --configs tau1 dac0.15 dacg0.15 tau1+hfzm0.15 dac0.15+hfzm0.15 --depths 4 6 8 12 16 32 --device cuda --output $pout/dac_sph1_s$sd > $pout/dac_sph1_s$sd.log 2>&1" >> $J
done
echo "\$PY -u -m scripts.dot_chain_pilot --arm chain24_ras --seed 4 --r-train 2 4 --queries 8 --batch 512 --optim muon --chain-len 12 --depths 1 2 3 4 5 6 7 8 10 12 16 24 32 --device cuda --out $pout/chain24_ras_s4 > $pout/chain24_ras_s4.log 2>&1 && \$PY -u -m scripts.chain_post_cap_eval --arm-name chain24_ras --run $pout/chain24_ras_s4 $CH --configs base hfzm0.1 hfzm0.15 --depths 4 8 16 32 --device cuda --output $pout/chain24_ras_s4/post > $pout/chain24_ras_s4/post.log 2>&1" >> $J
echo "\$PY -u -m scripts.dot_carry_pilot --arm chain24_dot --seed 5 --r-train 2 4 --device cuda --out $pout/carry_dot_s5 > $pout/carry_dot_s5.log 2>&1" >> $J
find_run() { ls -d $O/dot_wbpa_*/run/s4/${P}$1 2>/dev/null | head -n 1; }
for R in 2 4 8 16 1 32; do
  for spec in "tr_cap2_eqtx_2x -" "tr_cap2_sph1_eqtx_2x -" "tr_cap2_sph_eqtx_2x -" "tr_cap2_cac_eqtx_2x ev:cac_tau=1" "eqw2_eqtx_2x -" "tr_m2b2_eqt_2x -" "tr_m4b2_eqtx_2x -"; do
    set -- $spec; d=$(find_run $1); [ -n "$d" ] || { echo "MISSING $1"; continue; }
    cfg=""; [ "$2" != "-" ] && cfg="--cfg $2"
    echo "\$PY -u scripts/math_suite.py node-score --base $(dirname $(dirname $d)) --seed 4 --arm ${P}$1 --requests $pout/requests_math.json --meta $src/resources/downstream_math_20261216/requests_math_meta.npz --steps $R $cfg > $pout/math_$1_r$R.log 2>&1" >> $J
  done
done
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
      tmux new-session -d -s dot_r20b_$g "bash $pout/worker.sh $g > $pout/log_w$g.txt 2>&1"
      started="$started $g"; echo "STARTED worker GPU $g $(date -u +%H:%M)"
      sleep 50  # let the started job claim memory before the next free-GPU read
    done
  fi
  [ $(echo $started | wc -w) -ge 4 ] && { echo "FOUR_WORKERS $(date -u +%H:%M)"; break; }
  sleep 60
done
WAITER
tmux new-session -d -s dot_r20b_wait "bash $pout/waiter.sh > $pout/log_waiter.txt 2>&1"
sleep 3; tmux ls | grep dot_r20b; wc -l < $J; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
