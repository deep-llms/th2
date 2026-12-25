#1 +300+a
#th2-wbpa-dot-chainpilot2-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'R09 (council-agreed; rerun of a01, which stopped at start for a missing CUBLAS_WORKSPACE_CONFIG): chain24 pilots of the small DOT (d256, (1,2,1), one query per row, k 1-4 in training, k up to 20 and R up to 32 at test), seed 4, backprop 2, on the two idle GPUs - GPU A: plain cap 4 (R 2-4), then D1 (APR register) cap 4, then D2 (CAC anchor cooling) cap 4; GPU B: plain cap 8 (R 2-8), then evaluation-only per-token L8 - L32 on E3 s4 and plain r32 s4; also prints the finished math-depth scores; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
m=$O/dot_mathdepth_20261226
pout=$O/dot_chainpilot2_20261226
psrc=$pout/src
if [ -e "$pout" ]; then echo CHAINPILOT_ALREADY_STARTED; tail -n 5 "$pout"/log_*.txt 2>/dev/null; exit 0; fi
grep -h MATH_ITEMS $m/log_e3.txt $m/log_plain.txt 2>/dev/null | sed "s/$P//"
gpus=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1024 {print $1}' | head -n 2 | tr '\n' ' ')
set -- $gpus
[ $# -ge 2 ] || { echo "NOT_TWO_IDLE_GPUS ($gpus)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 0; }
ga=$1; gb=$2; echo "pilots on idle GPUs $ga (cap 4 + D1 + D2) and $gb (cap 8 + token analysis)"
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
test -f "$psrc/scripts/dot_chain_pilot.py" && test -f "$psrc/scripts/node_token_depth.py" || { echo SCRIPTS_MISSING; exit 0; }
cat > "$pout/job_a.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
for arm in chain24_dot chain24_apr chain24_cac4; do
  echo "START \$arm \$(date -u +%H:%M)"
  CUDA_VISIBLE_DEVICES=$ga "$PY" -u -m scripts.dot_chain_pilot --arm \$arm --seed 4 --r-train 2 4 --device cuda --out "$pout/cap4/\$arm/s4" > "$pout/log_cap4_\$arm.txt" 2>&1
  echo "END \$arm \$(date -u +%H:%M)"; tail -n 14 "$pout/log_cap4_\$arm.txt"
done
JOB
cat > "$pout/job_b.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
echo "START chain24_dot cap8 \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=$gb "$PY" -u -m scripts.dot_chain_pilot --arm chain24_dot --seed 4 --r-train 2 8 --device cuda --out "$pout/cap8/chain24_dot/s4" > "$pout/log_cap8.txt" 2>&1
echo "END cap8 \$(date -u +%H:%M)"; tail -n 14 "$pout/log_cap8.txt"
CUDA_VISIBLE_DEVICES=$gb "$PY" -u -m scripts.node_token_depth --rows "$data/norm/local_rows_e2x" --run "$O/dot_wbpa_e3x_20261225/run/s4/${P}tr_m4b2_eqtx_2x" --arm ${P}tr_m4b2_eqtx_2x --seed 4 --steps 2 4 8 16 32 --device cuda --output "$pout/token_e3" > "$pout/log_token_e3.txt" 2>&1
echo "END token e3 \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=$gb "$PY" -u -m scripts.node_token_depth --rows "$data/norm/local_rows_e2x" --run "$O/dot_wbpa_l284_20261224/run/s4/${P}tr_r32b8_eqw2_2x" --arm ${P}tr_r32b8_eqw2_2x --seed 4 --steps 2 4 8 16 32 --device cuda --output "$pout/token_plain" > "$pout/log_token_plain.txt" 2>&1
echo "END token plain \$(date -u +%H:%M)"
JOB
tmux new-session -d -s dot_chain2_a "bash $pout/job_a.sh > $pout/log_job_a.txt 2>&1"
tmux new-session -d -s dot_chain2_b "bash $pout/job_b.sh > $pout/log_job_b.txt 2>&1"
sleep 240
cat $pout/log_job_a.txt $pout/log_job_b.txt 2>/dev/null
tail -n 3 $pout/log_cap4_chain24_dot.txt $pout/log_cap8.txt 2>/dev/null
cat $pout/cap4/chain24_dot/s4/progress.json $pout/cap8/chain24_dot/s4/progress.json 2>/dev/null
grep -E 'Error|Traceback' $pout/log_*.txt 2>/dev/null | head -5
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
