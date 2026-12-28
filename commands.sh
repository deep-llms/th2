#1 +60+a
#th2-o35g-dot-r34carrypost-20261228-a02
printf 'o35g (council R34 agreed controls, evaluation only): a01 stopped on an argument error (--eval-sets did not accept fresh); copy the fixed scripts/dot_carry_pilot.py into the a01 source copy and run the PTA carry28 test-time controls (ptaoff, ptafrz4, ptamean) for s4 / s5 / s6 on the free GPUs 0 / 1 / 5 in parallel (2 free minutes under 8 GB first); stops nothing\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
p=$O/dot_o35g_r34pta_20261228
out=$O/dot_o35g_r34carrypost_20261228
src=$out/src
cp scripts/dot_carry_pilot.py "$src/scripts/" && grep -c "'calibration', 'fresh')" "$src/scripts/dot_carry_pilot.py"
C="$PY -u -m scripts.dot_carry_pilot --arm chain24_sph1_pta --device cuda --linked --cols 28 --fresh-seed 883 --post ptaoff ptafrz4 ptamean --depths 1 2 3 4 5 6 8 10 12 16 --eval-sets fresh"
for gs in "0 4" "1 5" "5 6"; do
  set -- $gs; i=$1; s=$2
  if tmux has-session -t dot_r34cp2_$i 2>/dev/null; then echo "dot_r34cp2_$i exists"; continue; fi
  cat > "$out/run2_$i.sh" <<RUN
n=0
while [ \$n -lt 2 ]; do
  if [ "\$(nvidia-smi --id=$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 60
done
cd $src
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$i CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
echo "start s$s \$(date -u +%H:%M)"
$C --eval-run $p/carry/pta_s$s --out $out/pta_s$s > $out/pta2_s$s.log 2>&1
echo "END s$s rc \$? \$(date -u +%H:%M)"
RUN
  tmux new-session -d -s dot_r34cp2_$i -c "$src" "bash $out/run2_$i.sh > $out/log2_$i.txt 2>&1" && echo "WAITING GPU $i PTA controls s$s"
done
sleep 5
tmux ls | grep -E "dot_r34"
tail -3 $out/pta_s4.log | cut -c1-200
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
