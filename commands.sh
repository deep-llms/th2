#1 +60+a
#th2-o35g-dot-r33timing-20261228-a01
printf 'o35g (council R33): same-GPU training step time of the M3 + sph1 base, DC-full, DC-shared, DC-exit and DBF (scripts/r33_timing.py: random batches of the training shape, 500 steps, first 100 dropped, two rounds in alternating order), on GPUs 0 / 1 / 2 with the arm order rotated per GPU; each GPU waits for its R30 base job to end and five free minutes; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
r30=$O/dot_o35g_r30dc_20261228
src=$O/dot_o35g_r31dbf_20261228/src
out=$O/dot_o35g_r33timing_20261228
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
[ -e "$out" ] && { echo ALREADY; tmux ls | grep dot_r33t; exit 0; }
mkdir -p "$out"
cp scripts/r33_timing.py "$src/scripts/"
B=${P}tr_m2b2_sph1_eqt_2x; D=${P}tr_m2b2_sph1_dc_eqt_2x; F=${P}tr_m2b2_sph1_dbf_eqt_2x; S=${P}tr_m2b2_sph1_dcsh_eqt_2x; X=${P}tr_m2b2_sph1_dcex_eqt_2x
for gj in "0 4 $B $D $S $X $F" "1 5 $D $S $X $F $B" "2 6 $S $X $F $B $D"; do
  set -- $gj; i=$1; s=$2; a1=$3; a2=$4; a3=$5; a4=$6; a5=$7
  cat > "$out/wait_$i.sh" <<RUN
until grep -q '"ended"' "$r30/run/direct_s${s}_${B}.json" 2>/dev/null; do sleep 60; done
n=0
while [ \$n -lt 5 ]; do
  if [ "\$(nvidia-smi --id=$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 60
done
echo "GPU $i free at \$(date -u +%H:%M), timing"
cd $src
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$i DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
$PY -u scripts/r33_timing.py --arms $a1 $a2 $a3 $a4 $a5 --steps 500 --warm 100 --out $out/timing_gpu$i.json
echo "END timing GPU $i rc \$? \$(date -u +%H:%M)"
RUN
  tmux new-session -d -s dot_r33t_$i -c "$src" "bash $out/wait_$i.sh > $out/log_$i.txt 2>&1"
  echo "WAITING GPU $i (after base s$s)"
done
sleep 3
tmux ls | grep -E "dot_r33t"
