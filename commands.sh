#1 +90+a
#th2-wbpa-dot-eval-extrap-l276-20261223-a01
set -uo pipefail
printf 'CPU-ONLY EVALUATION (no GPU, no training, never signals a process): L260 plain r32 4x s4/s5 at r2/r4/r8 with last-step extrapolation\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
out=/mnt/local/_outputs/deep-llms_th2/dot_eval_extrap_l276_20261223
if [ -e "$out" ]; then echo ALREADY_STARTED; tail -n 20 "$out/log.txt" 2>/dev/null; exit 0; fi
mkdir -p "$out/src"
cp -r efficient_llm scripts eval resources run_experiments.py "$out/src/"
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
B=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l260_20261221/run
for s in 4 5; do test -f "$B/s$s/${P}tr_r32b8_eqw2/terminal.pt" && echo "found s$s" || echo "MISSING s$s"; done
cat > "$out/job.sh" <<JOB
cd "$out/src"
for s in 4 5; do
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 nice -n 10 "$PY" -u scripts/node_eval_override.py --rows "$data/norm/local_rows_e2x" \
    --run "$B/s\$s/${P}tr_r32b8_eqw2" --arm ${P}tr_r32b8_eqw2 --seed \$s --steps 2 4 8 --extrap 0.5 1 --device cpu --threads 16 \
    --output "$out/plain4x_s\$s.json"
done
echo EVAL_EXTRAP_ALL_DONE
JOB
tmux new-session -d -s evalex_20261223 "bash $out/job.sh > $out/log.txt 2>&1"
sleep 60
tmux ls 2>&1 | grep evalex
tail -n 8 "$out/log.txt"
