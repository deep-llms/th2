#1 +90+a
#th2-wbpa-dot-grad-align-20261224-a01
set -uo pipefail
printf 'CPU-ONLY DIAGNOSTIC (no GPU, no training, never signals a process): gradient alignment between depths 1 / 8 / 32 of finished 4x fits\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
out=/mnt/local/_outputs/deep-llms_th2/dot_grad_align_20261224
if [ -e "$out" ]; then echo ALREADY_STARTED; tail -n 20 "$out/log.txt" 2>/dev/null; exit 0; fi
mkdir -p "$out/src"
cp -r efficient_llm scripts eval resources run_experiments.py "$out/src/"
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
O=/mnt/local/_outputs/deep-llms_th2
R0=$O/dot_wbpa_l260_20261221/run/s4/${P}tr_r32b8_eqw2
R1=$O/dot_wbpa_l278_20261223/run/s4/${P}tr_r32b8_p1q1_eqt
R5=$O/dot_wbpa_l275_20261223/run/s4/${P}tr_r32b8_p1q5_eqt
for r in "$R0" "$R1" "$R5"; do test -f "$r/terminal.pt" && echo "found $(basename $r)" || echo "MISSING $r"; done
cat > "$out/job.sh" <<JOB
cd "$out/src"
for spec in "plain:$R0:tr_r32b8_eqw2" "p1q1:$R1:tr_r32b8_p1q1_eqt" "p1q5:$R5:tr_r32b8_p1q5_eqt"; do
  tag=\${spec%%:*}; rest=\${spec#*:}; run=\${rest%%:*}; arm=\${rest##*:}
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 nice -n 10 "$PY" -u scripts/node_grad_align.py --rows "$data/norm/local_rows_e2x" \
    --run "\$run" --arm ${P}\$arm --seed 4 --batches 8 --rows-per-batch 4 --threads 16 --output "$out/\${tag}_s4.json"
done
echo GRAD_ALIGN_ALL_DONE
JOB
tmux new-session -d -s gradalign_20261224 "bash $out/job.sh > $out/log.txt 2>&1"
sleep 75
tmux ls 2>&1 | grep gradalign
tail -n 8 "$out/log.txt"
