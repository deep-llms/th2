#1 +60+a
#th2-o35g-dot-r34ptatime-20261228-a03
printf 'o35g (council R34 speed gate): in a02 the base and the fused PTA ran alike (~237-238 ms / step) but both far slower than the clean a01 base (151 ms) because the burn on GPUs 5-7 ran in its heavy mode; calibrate: time base, fused PTA and eager PTA together on each of GPUs 5 / 6 / 7 (arm order rotated) after the a02 run on that GPU has ended; new source copy; also prints the a02 results; stops nothing\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
t2=$O/dot_o35g_r34ptatime_20261228
out=$O/dot_o35g_r34ptatime3_20261228
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
B=${P}tr_m2b2_sph1_eqt_2x; F=${P}tr_m2b2_sph1_pta_eqt_2x; E=${P}tr_m2b2_sph1_ptaeager_eqt_2x
for i in 5 6 7; do echo "== a02 GPU $i"; sed "s/$P//g" $t2/log2_$i.txt | cut -c1-160; done
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r34t3; exit 0; fi
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "tr_m2b2_sph1_ptaeager_eqt_2x" "$src/efficient_llm/warm_order/loop_screen.py" || { echo OLD_SRC; exit 0; }
for gs in "5 $B $F $E" "6 $F $E $B" "7 $E $B $F"; do
  set -- $gs; i=$1; a1=$2; a2=$3; a3=$4
  cat > "$out/wait_$i.sh" <<RUN
until grep -q "END timing" $t2/log2_$i.txt 2>/dev/null; do sleep 30; done
sleep 30
echo "GPU $i start \$(date -u +%H:%M)"
cd $src
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$i DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
nvidia-smi --id=$i --query-gpu=memory.used --format=csv,noheader
$PY -u scripts/r33_timing.py --arms $a1 $a2 $a3 --steps 600 --warm 100 --out $out/timing3_gpu$i.json
echo "END timing GPU $i rc \$? \$(date -u +%H:%M)"
RUN
  tmux new-session -d -s dot_r34t3_$i -c "$src" "bash $out/wait_$i.sh > $out/log3_$i.txt 2>&1"
  echo "WAITING GPU $i timing3"
done
sleep 5
tmux ls | grep -E "dot_r34"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
