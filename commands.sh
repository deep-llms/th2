#1 +60+a
#th2-o35g-dot-r34ptatime-20261228-a01
printf 'o35g (council R34 speed gate): the eager PTA was 5.9-6.0%% slower than the base on GPUs 0 / 1; retime with the fused PTA (training runs the element-wise part as one compiled kernel per pass kind, same function) against the base on GPUs 5 / 6 once the DC-full diagnostic there ends (5 free minutes under 8 GB); new source copy, the running PTA jobs keep theirs; stops nothing\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
out=$O/dot_o35g_r34ptatime_20261228
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
B=${P}tr_m2b2_sph1_eqt_2x; T=${P}tr_m2b2_sph1_pta_eqt_2x
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r34t; exit 0; fi
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "_pta_compiled" "$src/efficient_llm/warm_order/dot_recurrent.py" || { echo OLD_SRC; exit 0; }
for gs in "5 $B $T" "6 $T $B"; do
  set -- $gs; i=$1; a1=$2; a2=$3
  cat > "$out/wait_$i.sh" <<RUN
n=0
while [ \$n -lt 5 ]; do
  if [ "\$(nvidia-smi --id=$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 60
done
echo "GPU $i free at \$(date -u +%H:%M), timing"
cd $src
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$i DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
$PY -u scripts/r33_timing.py --arms $a1 $a2 --steps 600 --warm 100 --out $out/timing_gpu$i.json
echo "END timing GPU $i rc \$? \$(date -u +%H:%M)"
RUN
  tmux new-session -d -s dot_r34t_$i -c "$src" "bash $out/wait_$i.sh > $out/log_$i.txt 2>&1"
  echo "WAITING GPU $i timing ($a1 first)" | sed "s/$P//"
done
sleep 20
tmux ls | grep -E "dot_r34"
for i in 5 6 7; do echo "diag GPU $i: $(tail -1 $O/dot_o35g_r34diag_20261228/log_$i.txt | cut -c1-100)"; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
