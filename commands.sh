#1 +300+a
#th2-wbpa-dot-mathdepth-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'EVALUATION ONLY (council R09, Codex proposal; no training, never signals a process): the math suite (10 arithmetic tasks, ASDiv, MathQA, GSM8K gold NLL) at 1 / 2 / 4 / 8 / 16 / 32 loops on two finished fits - E3 exact s4 and plain r32 2x s4 - on the two idle GPUs (memory < 1 GiB, pool queue empty); stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
pooldir=$O/dot_pool_20261223
pool=$pooldir/state
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
pout=$O/dot_mathdepth_20261226
psrc=$pout/src
if [ -e "$pout" ]; then echo MATHDEPTH_ALREADY_STARTED; tail -n 8 "$pout"/log_*.txt 2>/dev/null; exit 0; fi
e3=$O/dot_wbpa_e3x_20261225/run
pl=$O/dot_wbpa_l284_20261224/run
test -f "$e3/s4/${P}tr_m4b2_eqtx_2x/terminal.pt" && test -f "$pl/s4/${P}tr_r32b8_eqw2_2x/terminal.pt" && echo found_both || { echo CHECKPOINT_MISSING; ls "$e3/s4" "$pl/s4" 2>&1 | head; exit 0; }
qlen=1; "$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" 2>/dev/null | grep -q '"queue": \[\]' && qlen=0
[ "$qlen" = "0" ] || { echo POOL_QUEUE_NOT_EMPTY; exit 0; }
gpus=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1024 {print $1}' | head -n 2 | tr '\n' ' ')
set -- $gpus
[ $# -ge 2 ] || { echo "NOT_TWO_IDLE_GPUS ($gpus)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 0; }
ga=$1; gb=$2; echo "math depth on idle GPUs $ga (E3) and $gb (plain r32)"
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
gunzip -c "$psrc/resources/downstream_math_20261216/requests_math.json.gz" > "$pout/requests_math.json"
echo "31531ca345d7e144bbab935edb79f63991b11e1438394b5ff3fc658fd741310b  $pout/requests_math.json" | sha256sum -c - || { echo MATH_REQUESTS_SHA_MISMATCH; exit 0; }
meta=$psrc/resources/downstream_math_20261216/requests_math_meta.npz
for which in a b; do
  if [ $which = a ]; then g=$ga; base=$e3; arm=${P}tr_m4b2_eqtx_2x; tag=e3; else g=$gb; base=$pl; arm=${P}tr_r32b8_eqw2_2x; tag=plain; fi
  cat > "$pout/job_$tag.sh" <<JOB
cd "$psrc"
for K in 8 32 4 16 2 1; do
  CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=$g "$PY" -u scripts/math_suite.py node-score --base "$base" --seed 4 --arm $arm --requests "$pout/requests_math.json" --meta "$meta" --steps \$K >> "$pout/log_$tag.txt" 2>&1
  mkdir -p "$pout/items_$tag" && cp "$base/s4/$arm/downstream_items_r\${K}_math.npz" "$base/s4/$arm/downstream_summary_r\${K}_math.json" "$pout/items_$tag/" 2>/dev/null
  echo "END r\$K \$(date -u +%H:%M)" >> "$pout/log_$tag.txt"
done
echo MATH_DONE_$tag >> "$pout/log_$tag.txt"
JOB
  tmux new-session -d -s dot_math_$tag "bash $pout/job_$tag.sh > $pout/log_job_$tag.txt 2>&1"
done
sleep 270
tail -n 6 "$pout"/log_e3.txt "$pout"/log_plain.txt 2>/dev/null
grep -E 'Error|Traceback' "$pout"/log_*.txt 2>/dev/null | head -5
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
