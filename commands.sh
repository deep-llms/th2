#1 +240+a
#th2-wbpa-dot-chainpilot-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'R09 (the part common to the Codex and Gemini proposals): two chain24 pilots of the plain small DOT (d256, (1,2,1), one query per row, k 1-4 in training, tested k up to 20 at R up to 32), seed 4 - hard cap R <= 4 (R 2-4) and R <= 8 (R 2-8), backprop 2 - each on the GPU of a math-depth evaluation once that one ends; then evaluation-only per-token L8 - L32 on E3 s4 and plain r32 s4 (DCLM measurement rows); stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
m=$O/dot_mathdepth_20261226
pout=$O/dot_chainpilot_20261226
psrc=$pout/src
if [ -e "$pout" ]; then echo CHAINPILOT_ALREADY_STARTED; tail -n 5 "$pout"/log_*.txt 2>/dev/null; exit 0; fi
ga=$(grep -o 'CUDA_VISIBLE_DEVICES=[0-9]*' $m/job_e3.sh 2>/dev/null | head -n 1 | cut -d= -f2)
gb=$(grep -o 'CUDA_VISIBLE_DEVICES=[0-9]*' $m/job_plain.sh 2>/dev/null | head -n 1 | cut -d= -f2)
[ -n "$ga" ] && [ -n "$gb" ] || { echo NO_MATH_GPUS; exit 0; }
echo "pilots on GPU $ga (cap 4, after the E3 math) and GPU $gb (cap 8, after the plain math)"
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
test -f "$psrc/scripts/dot_chain_pilot.py" && test -f "$psrc/scripts/node_token_depth.py" || { echo SCRIPTS_MISSING; exit 0; }
for which in a b; do
  if [ $which = a ]; then g=$ga; tag=cap4; rt="2 4"; wait=MATH_DONE_e3; wl=$m/log_e3.txt; run=$O/dot_wbpa_e3x_20261225/run/s4/${P}tr_m4b2_eqtx_2x; arm=${P}tr_m4b2_eqtx_2x; tt=e3
  else g=$gb; tag=cap8; rt="2 8"; wait=MATH_DONE_plain; wl=$m/log_plain.txt; run=$O/dot_wbpa_l284_20261224/run/s4/${P}tr_r32b8_eqw2_2x; arm=${P}tr_r32b8_eqw2_2x; tt=plain; fi
  cat > "$pout/job_$tag.sh" <<JOB
cd "$psrc"
n=0; until grep -q $wait $wl 2>/dev/null; do n=\$((n+1)); [ \$n -gt 240 ] && { echo MATH_WAIT_TIMEOUT; break; }; sleep 30; done
echo "START pilot \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=$g "$PY" -u -m scripts.dot_chain_pilot --arm chain24_dot --seed 4 --r-train $rt --device cuda --out "$pout/$tag/s4" > "$pout/log_$tag.txt" 2>&1
echo "END pilot \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=$g "$PY" -u -m scripts.node_token_depth --rows "$data/norm/local_rows_e2x" --run "$run" --arm $arm --seed 4 --steps 2 4 8 16 32 --device cuda --output "$pout/token_$tt" > "$pout/log_token_$tt.txt" 2>&1
echo "END token \$(date -u +%H:%M)"
JOB
  tmux new-session -d -s dot_chain_$tag "bash $pout/job_$tag.sh > $pout/log_job_$tag.txt 2>&1"
done
sleep 200
tail -n 3 $m/log_e3.txt $m/log_plain.txt 2>/dev/null
cat $pout/log_job_cap4.txt $pout/log_job_cap8.txt 2>/dev/null
tail -n 4 $pout/log_cap4.txt $pout/log_cap8.txt 2>/dev/null
grep -E 'Error|Traceback' $pout/log_*.txt 2>/dev/null | head -5
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
