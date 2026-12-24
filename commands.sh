#1 +40+a
#th2-wbpa-dot-dtrprobe-20261225-a01
set -uo pipefail
printf 'EVALUATION ONLY (gradient replay at fixed weights, no training, never signals a process): DTR check (c) on the finished p1q05 and plain r32 2x s4 fits, on a GPU that already runs a pool job\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
out=$O/dot_dtrprobe_20261225
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then echo ALREADY_STARTED; tail -n 8 "$out"/log_*.txt 2>/dev/null; exit 0; fi
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
test -f "$src/scripts/node_dtr_probe.py" || { echo NO_SCRIPT_IN_SRC; exit 0; }
B4=$O/dot_wbpa_l284_20261224/run/s4
test -f "$B4/${P}tr_r32b8_p1q05_eqt_2x/terminal.pt" && test -f "$B4/${P}tr_r32b8_eqw2_2x/terminal.pt" && echo found_both || { echo MISSING; exit 0; }
gpu=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '$2 > 1024 && ($3 - $2) >= 40960 {print $3 - $2, $1}' | sort -n -r | head -n 1 | awk '{print $2}')
test -n "$gpu" || { echo NO_GPU_WITH_ROOM; exit 0; }
echo "on GPU $gpu"
cat > "$out/job.sh" <<JOB
cd "$src"
for t in tr_r32b8_p1q05_eqt_2x tr_r32b8_eqw2_2x; do CUDA_VISIBLE_DEVICES=$gpu "$PY" -u scripts/node_dtr_probe.py --rows "$data/norm/local_rows_e2x" --run "$B4/${P}\$t" --arm ${P}\$t --seed 4 --depth 32 --fit 64 --hold 64 --device cuda --output "$out/dtr_\$t.json" >> "$out/log_dtr.txt" 2>&1; done
echo DTR_JOB_END
JOB
tmux new-session -d -s dot_dtrprobe "bash $out/job.sh > $out/log_job.txt 2>&1"
sleep 25
tail -n 5 "$out"/log_dtr.txt 2>/dev/null
