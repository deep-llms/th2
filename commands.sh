#1 +60+a
#th2-o35g-dot-r28asos-20261228-a01
printf 'o35g, council R28: ASOS with per-sample weight deviations halved toward the batch mean (Codex R28, the one registered fix) on carry28_linked (sphere T_in, R = 5 fixed, full backprop, CE at every pass; per-query soft completion time from detached suffix CE, mu 0.08, T 0.15) for seeds 4 / 5 / 6 on GPUs 5-7; each GPU then runs the replay control (the same seed replays the ASOS run per-step, per-query-slot mean weights for every row); evaluation sets 877 / 878 and the new fresh set 880; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
pout=$O/dot_r28asos_20261228
if [ -e "$pout" ]; then echo R28ASOS_ALREADY_STARTED; tmux ls | grep dot_r25asos; exit 0; fi
src=$pout/src
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "ASOS_SHRINK" "$src/scripts/dot_carry_pilot.py" && grep -q "def asos_loss" "$src/scripts/dot_carry_pilot.py" && grep -q "margin = 5 if CARRY_COLS >= 28" "$src/efficient_llm/warm_order/dot_synth.py" || { echo OLD_SRC; exit 0; }
C="$PY -u -m scripts.dot_carry_pilot --arm chain24_sphere --device cuda --linked --cols 28 --asos-shrink 0.5 --fresh-seed 880 --depths 1 2 3 4 5 6 8 10 12 16 24 32"
g=5
for s in 4 5 6; do
  cat > "$pout/run_s$s.sh" <<RUN
cd $src
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES=$g
$C --mode asos --seed $s --out $pout/carry28_asos_s$s > $pout/carry28_asos_s$s.log 2>&1
echo "END asos s$s rc \$? \$(date -u +%H:%M)"
$C --mode asosreplay --replay-from $pout/carry28_asos_s$s --seed $s --out $pout/carry28_asosrep_s$s > $pout/carry28_asosrep_s$s.log 2>&1
echo "END asosreplay s$s rc \$? \$(date -u +%H:%M)"
RUN
  tmux new-session -d -s dot_r25asosb_$s "bash $pout/run_s$s.sh > $pout/log_s$s.txt 2>&1"
  echo "STARTED s$s GPU $g"
  g=$((g+1))
done
sleep 40
tmux ls | grep dot_r25asos
tail -3 $pout/carry28_asos_s4.log 2>/dev/null | cut -c1-200
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
