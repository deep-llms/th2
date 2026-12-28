#1 +60+a
#th2-o35g-dot-r31stop-20261228-a01
printf 'o35g (council R31 rule; cancel-offgoal-runs pre-authorised): DBF-DOT fails its registered rule on s4 / s5 (s4 worse than the base at every depth, so neither GO gate can pass on all three seeds); stop ONLY my own two DBF jobs, the tmux sessions dot_r31w_5 (DBF s6) and dot_r31w_6 (DBF-shared s4), check that no DBF process is left (read-only listing), then run the council R33 same-GPU timing of the five arms on the freed GPUs 5 / 6 at once; nothing else is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
src=$O/dot_o35g_r31dbf_20261228/src
out=$O/dot_o35g_r33timing_20261228
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
for s in dot_r31w_5 dot_r31w_6; do
  if tmux has-session -t $s 2>/dev/null; then tmux kill-session -t $s && echo "stopped my session $s"; else echo "no session $s"; fi
done
sleep 20
echo "DBF processes left (should be none):"; ps -eo pid,etime,args | grep -E "tr_m2b2_sph1_dbf(sh)?_eqt_2x" | grep -v grep | cut -c1-160
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
B=${P}tr_m2b2_sph1_eqt_2x; D=${P}tr_m2b2_sph1_dc_eqt_2x; F=${P}tr_m2b2_sph1_dbf_eqt_2x; S=${P}tr_m2b2_sph1_dcsh_eqt_2x; X=${P}tr_m2b2_sph1_dcex_eqt_2x
mkdir -p "$out"
for gj in "5 $X $F $B $D $S" "6 $F $B $D $S $X"; do
  set -- $gj; i=$1; shift
  cat > "$out/now_$i.sh" <<RUN
n=0
while [ \$n -lt 3 ]; do
  if [ "\$(nvidia-smi --id=$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 30
done
echo "GPU $i free at \$(date -u +%H:%M), timing"
cd $src
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$i DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
$PY -u scripts/r33_timing.py --arms $* --steps 500 --warm 100 --out $out/timing_gpu$i.json
echo "END timing GPU $i rc \$? \$(date -u +%H:%M)"
RUN
  tmux new-session -d -s dot_r33t_$i -c "$src" "bash $out/now_$i.sh > $out/log_$i.txt 2>&1"
  echo "TIMING GPU $i started"
done
sleep 3
tmux ls | grep -E "dot_r33t|dot_r31w|dot_r25dclm|dot_r30w"
