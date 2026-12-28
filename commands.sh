#1 +40+a
#th2-o35g-dot-state-r30-20261228-a04
printf 'READ-ONLY (o35g): progress and the last calibration NLL lines of every R30 / R31 run (monitoring only, no decision); GPUs; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
R=$O/dot_o35g_r30dc_20261228/run
for d in $R/s*/*/; do n=${d#$R/}; [ -s "$d/progress.json" ] || continue
  echo "$n $(tr -d '\n ' < $d/progress.json | grep -o '"elapsed":[0-9]*\|"step":[0-9]*' | tr '\n' ' ')" | sed "s/$P//"
  tail -n 3 "$d/calibration.jsonl" 2>/dev/null | cut -c1-330 | sed "s/^/    /"
done
for i in 3 4 5 6; do echo "R31 GPU $i: $(tail -1 $O/dot_o35g_r31dbf_20261228/direct_$i.log 2>/dev/null | cut -c1-110 | sed "s/$P//")"; done
