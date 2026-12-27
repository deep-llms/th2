#1 +40+a
#th2-o35g-dot-state-r30-20261228-a02
printf 'READ-ONLY (o35g): R30 DC-full progress and speed (progress.json), the five DCLM direct runs (stage rc, fit progress), the R30 waiters; GPUs; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
for d in $O/dot_o35g_r30dc_20261228 $O/dot_o35g_r19c_20261227 $O/dot_o35g_sph1_20261227; do
  echo "== $(basename $d)"
  for f in $d/run/direct_*.json; do [ -s "$f" ] && echo "$(basename $f | sed 's/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_//') $(grep -o '"[a-z_0-9]*": {"rc": [0-9-]*' $f | tr '\n' ' ') $(grep -c '"ended"' $f)"; done
  find $d/run -name progress.json -mmin -30 2>/dev/null | while read f; do echo "${f#$d/run/} $(tr -d '\n ' < $f | cut -c1-160)" | sed 's/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_//'; done
done
for i in 3 4; do echo "R31 GPU $i: $(tail -1 $O/dot_o35g_r31dbf_20261228/direct_$i.log 2>/dev/null | cut -c1-120 | sed "s/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_//")"; done
for i in 0 1 2 3 4 5 6 7; do echo "R30 GPU $i: $(tail -1 $O/dot_o35g_r30dc_20261228/direct_$i.log 2>/dev/null | cut -c1-120 | sed 's/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_//')"; done
