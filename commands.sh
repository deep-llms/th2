#1 +60+a
#th2-o35g-dot-r34ptatime-20261228-a02
printf 'o35g (council R34 speed gate): the a01 fused-PTA timing overlapped the DC-full diagnostic on the same GPUs (even the base ran 192 instead of 151 ms / step), so retime base vs fused PTA on the now free GPUs 5 / 6 / 7 (3 free minutes under 8 GB first; arm order alternated); also print the finished carry28 pairs (scripts/r34_carry_read.py); stops nothing\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
out=$O/dot_o35g_r34ptatime_20261228
src=$out/src
p=$O/dot_o35g_r34pta_20261228
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
B=${P}tr_m2b2_sph1_eqt_2x; T=${P}tr_m2b2_sph1_pta_eqt_2x
cp scripts/r34_carry_read.py "$src/scripts/"
for gs in "5 $B $T" "6 $T $B" "7 $B $T"; do
  set -- $gs; i=$1; a1=$2; a2=$3
  if tmux has-session -t dot_r34t2_$i 2>/dev/null; then echo "dot_r34t2_$i exists"; continue; fi
  cat > "$out/wait2_$i.sh" <<RUN
n=0
while [ \$n -lt 3 ]; do
  if [ "\$(nvidia-smi --id=$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 60
done
echo "GPU $i free at \$(date -u +%H:%M), timing"
cd $src
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$i DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
$PY -u scripts/r33_timing.py --arms $a1 $a2 --steps 600 --warm 100 --out $out/timing2_gpu$i.json
echo "END timing GPU $i rc \$? \$(date -u +%H:%M)"
RUN
  tmux new-session -d -s dot_r34t2_$i -c "$src" "bash $out/wait2_$i.sh > $out/log2_$i.txt 2>&1"
  echo "WAITING GPU $i timing" 
done
(cd $src && $PY -I scripts/r34_carry_read.py $p/carry/c0sph1_s4 $p/carry/pta_s4 $p/carry/c0sph1_s5 $p/carry/pta_s5 $p/carry/c0sph1_s6 $p/carry/pta_s6)
sleep 10
tmux ls | grep -E "dot_r34"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
