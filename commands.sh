#1 +90+a
#th2-o35g-dot-r29ldac-20261228-a01
printf 'o35g, council R29: LDAC vs C0-Sphere on carry28_linked (chain24_sphere d256, R ~ U{2..5}, full backprop, last-pass CE, 8000 steps; LDAC adds sphere input noise sigma 0.02 at passes >= 2 and the Lorentz penalty delta0 0.05 on every token, lambda 0 -> 0.03 over 2000 steps; noise off at evaluation) for seeds 4 / 5 / 6 on GPUs 5-7, the two arms of a seed side by side on one GPU; fresh set 881; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
pout=$O/dot_r29ldac_20261228
if [ -e "$pout" ]; then echo R29LDAC_ALREADY_STARTED; tmux ls | grep dot_r29ldac; exit 0; fi
src=$pout/src
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "def ldac_forward" "$src/scripts/dot_carry_pilot.py" && grep -q "quadbits" "$src/scripts/dot_carry_pilot.py" && grep -q "margin = 5 if CARRY_COLS >= 28" "$src/efficient_llm/warm_order/dot_synth.py" || { echo OLD_SRC; exit 0; }
C="$PY -u -m scripts.dot_carry_pilot --arm chain24_sphere --device cuda --linked --cols 28 --mode standard --full-bp --r-train 2 5 --fresh-seed 881 --depths 1 2 3 4 5 6 8 10 12 16 24 32"
L="--ldac-sigma 0.02 --ldac-delta 0.05 --ldac-lambda 0.03 --ldac-warm 2000"
g=5
for s in 4 5 6; do
  for arm in c0sph ldac; do
    X=""; [ $arm = ldac ] && X="$L"
    cat > "$pout/run_${arm}_s$s.sh" <<RUN
cd $src
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES=$g
$C $X --seed $s --out $pout/carry28_${arm}_s$s > $pout/carry28_${arm}_s$s.log 2>&1
echo "END $arm s$s rc \$? \$(date -u +%H:%M)"
RUN
    tmux new-session -d -s dot_r29ldac_${arm}_$s "bash $pout/run_${arm}_s$s.sh > $pout/log_${arm}_s$s.txt 2>&1"
    echo "STARTED $arm s$s GPU $g"
  done
  g=$((g+1))
done
# R29 (c) step 1, evaluation only (Gemini 02 / Codex 04): quad(k, R) at R 1..16 and the post-cap hooks pfix5 / vhold with
# cap 5 on the R27 ASOS / replay checkpoints (s4-s6) and the R28 ASOS-1/2 s5 checkpoint, one after another on GPU 5
cat > "$pout/run_c1.sh" <<RUN
cd $src
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES=5
for d in $O/dot_r27asos_20261227/carry28_asos_s4 $O/dot_r27asos_20261227/carry28_asos_s5 $O/dot_r27asos_20261227/carry28_asos_s6 $O/dot_r27asos_20261227/carry28_asosrep_s4 $O/dot_r27asos_20261227/carry28_asosrep_s5 $O/dot_r27asos_20261227/carry28_asosrep_s6 $O/dot_r28asos_20261228/carry28_asos_s5; do
  n=\$(basename \$(dirname \$d))_\$(basename \$d)
  $PY -u -m scripts.dot_carry_pilot --arm chain24_sphere --device cuda --linked --cols 28 --eval-run \$d --post pfix5 vhold --cap 5 --depths 1 2 3 4 5 6 8 10 12 16 --eval-sets measurement --out $pout/c1/\$n > $pout/c1_\$n.log 2>&1
  echo "END c1 \$n rc \$? \$(date -u +%H:%M)"
done
RUN
tmux new-session -d -s dot_r29c1 "bash $pout/run_c1.sh > $pout/log_c1.txt 2>&1"
echo "STARTED c1 GPU 5"
sleep 60
tmux ls | grep -E "dot_r29ldac|dot_r29c1"
tail -2 $pout/log_c1.txt 2>/dev/null; ls $pout/c1_*.log 2>/dev/null | head -2
tail -3 $pout/carry28_ldac_s4.log 2>/dev/null | cut -c1-200
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
