#1 +60+a
#th2-o35g-dot-r34carrypost-20261228-a01
printf 'o35g (council R34 agreed controls, evaluation only): PTA carry28 checkpoints s4 / s5 (s6 once its training has written summary.json), test-time controls ptaoff (kappa 0), ptafrz4 (trace frozen from pass 4) and ptamean (calibration-mean trace per pass, block, neuron: the hidden-clock control) on the fresh set 883 at R 1-16, one after another on GPU 1 (free, 3 minutes under 8 GB first); stops nothing\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
p=$O/dot_o35g_r34pta_20261228
out=$O/dot_o35g_r34carrypost_20261228
src=$out/src
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r34cp; exit 0; fi
mkdir -p "$src"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
grep -q "def pta_means" "$src/scripts/dot_carry_pilot.py" || { echo OLD_SRC; exit 0; }
C="$PY -u -m scripts.dot_carry_pilot --arm chain24_sph1_pta --device cuda --linked --cols 28 --fresh-seed 883 --post ptaoff ptafrz4 ptamean --depths 1 2 3 4 5 6 8 10 12 16 --eval-sets fresh"
cat > "$out/run_1.sh" <<RUN
n=0
while [ \$n -lt 3 ]; do
  if [ "\$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 60
done
cd $src
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
for s in 4 5 6; do
  until [ -f $p/carry/pta_s\$s/summary.json ]; do sleep 60; done
  echo "start s\$s \$(date -u +%H:%M)"
  $C --eval-run $p/carry/pta_s\$s --out $out/pta_s\$s > $out/pta_s\$s.log 2>&1
  echo "END s\$s rc \$? \$(date -u +%H:%M)"
done
RUN
tmux new-session -d -s dot_r34cp_1 -c "$src" "bash $out/run_1.sh > $out/log_1.txt 2>&1" && echo "WAITING GPU 1 carry PTA controls"
sleep 10
tmux ls | grep -E "dot_r34"
for i in 5 6 7; do echo "timing2 GPU $i: $(tail -3 $O/dot_o35g_r34ptatime_20261228/log2_$i.txt 2>/dev/null | tr '\n' ' ' | sed 's/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_//g' | cut -c1-300)"; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
