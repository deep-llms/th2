#1 +200+a
#th2-wbpa-dot-chainv2-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'Council R09 (06 / 07 / 08, all three agreed): chain24 v2 pilots - 8 distinct (chain, k) queries per training row (4 while only k = 1 is open), batch 512, the DOT MuonAdamW + schedule (Gemini), measurement on one-query rows (first answer only, no copy shortcut) - plain cap 4 (R 2-4), plain cap 8 (R 2-8), then D1 / D2 on cap 4, seed 4, backprop 2; on the GPU of the v1 pilots once D2 v1 ends; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
c1=$O/dot_chainpilot2_20261226
pout=$O/dot_chainv2_20261226
psrc=$pout/src
if [ -e "$pout" ]; then echo CHAINV2_ALREADY_STARTED; tail -n 8 "$pout"/log_job.txt 2>/dev/null; exit 0; fi
g=$(grep -o 'CUDA_VISIBLE_DEVICES=[0-9]*' $c1/job_a.sh 2>/dev/null | head -n 1 | cut -d= -f2)
test -n "$g" || { echo NO_V1_GPU; exit 0; }
echo "v2 pilots on GPU $g after the v1 D2 run"
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
grep -q "optim', default='adamw'" "$psrc/scripts/dot_chain_pilot.py" || { echo OLD_PILOT_IN_SRC; exit 0; }
cat > "$pout/job.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
n=0; until grep -q "END chain24_cac4" $c1/log_job_a.txt 2>/dev/null; do n=\$((n+1)); [ \$n -gt 120 ] && { echo V1_WAIT_TIMEOUT; break; }; sleep 30; done
for spec in "chain24_dot 2 4 cap4" "chain24_dot 2 8 cap8" "chain24_apr 2 4 cap4" "chain24_cac4 2 4 cap4"; do
  set -- \$spec
  echo "START \$1 \$4 \$(date -u +%H:%M)"
  CUDA_VISIBLE_DEVICES=$g "$PY" -u -m scripts.dot_chain_pilot --arm \$1 --seed 4 --r-train \$2 \$3 --queries 8 --batch 512 --optim muon --device cuda --out "$pout/\$4/\$1/s4" > "$pout/log_\$4_\$1.txt" 2>&1
  echo "END \$1 \$4 \$(date -u +%H:%M)"; grep -v Warning "$pout/log_\$4_\$1.txt" | tail -n 14
done
JOB
tmux new-session -d -s dot_chainv2 "bash $pout/job.sh > $pout/log_job.txt 2>&1"
sleep 150
cat $c1/log_job_a.txt 2>/dev/null | grep -E "START|END"
cat "$pout"/log_job.txt 2>/dev/null | tail -n 5
cat $pout/cap4/chain24_dot/s4/progress.json 2>/dev/null; echo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
