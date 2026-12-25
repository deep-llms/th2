#1 +420+a
#th2-wbpa-dot-snbpcheck-20261225-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'GRADIENT CHECK ONLY (council gate for the G5 SN-BP2 job; no training, never signals a process): full backprop vs backprop 2 vs SN-BP2 gradients on the E3 exact fits s4 / s5 at R = 3 / 5 / 8, 16 calibration batches; on a GPU with room; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
pout=$O/dot_snbpcheck_20261225
psrc=$pout/src
if [ -e "$pout" ]; then echo ALREADY_STARTED; tail -n 8 "$pout"/log_s*.txt 2>/dev/null; exit 0; fi
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
test -f "$psrc/scripts/node_snbp_check.py" || { echo NO_SCRIPT_IN_SRC; exit 0; }
r4=$O/dot_wbpa_e3x_20261225/run/s4/${P}tr_m4b2_eqtx_2x
r5=$O/dot_wbpa_seeds_20261225/run/s5/${P}tr_m4b2_eqtx_2x
test -f "$r4/terminal.pt" && test -f "$r5/terminal.pt" && echo found_both || { echo MISSING; exit 0; }
gpu=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '$2 > 1024 && ($3 - $2) >= 61440 {print $3 - $2, $1}' | sort -n -r | head -n 1 | awk '{print $2}')
test -n "$gpu" || { echo NO_GPU_WITH_ROOM; exit 0; }
echo "check on GPU $gpu (next to its job)"
cat > "$pout/job.sh" <<JOB
cd "$psrc"
CUDA_VISIBLE_DEVICES=$gpu "$PY" -u scripts/node_snbp_check.py --rows "$data/norm/local_rows_e2x" --run "$r4" --seed 4 --device cuda --output "$pout/e3x_s4" > "$pout/log_s4.txt" 2>&1
CUDA_VISIBLE_DEVICES=$gpu "$PY" -u scripts/node_snbp_check.py --rows "$data/norm/local_rows_e2x" --run "$r5" --seed 5 --device cuda --output "$pout/e3x_s5" > "$pout/log_s5.txt" 2>&1
echo SNBP_JOB_DONE
JOB
tmux new-session -d -s dot_snbpcheck "bash $pout/job.sh > $pout/log_job.txt 2>&1"
for i in $(seq 1 26); do
  grep -q SNBP_JOB_DONE "$pout/log_job.txt" 2>/dev/null && break
  grep -q -E 'Error|Traceback' "$pout"/log_s*.txt 2>/dev/null && break
  sleep 15
done
tail -n 6 "$pout"/log_s4.txt "$pout"/log_s5.txt 2>/dev/null
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
