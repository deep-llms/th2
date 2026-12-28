#1 +40+a
#th2-o35g-dot-r34state-20261228-a02
printf 'o35g read-only state (council R34): a03 three-arm timing (base / fused PTA / eager PTA, GPUs 5-7), carry28 s6 pair and the PTA carry controls (GPU 1), PTA DCLM progress (GPUs 2-4); never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
t3=$O/dot_o35g_r34ptatime3_20261228; p=$O/dot_o35g_r34pta_20261228; cpo=$O/dot_o35g_r34carrypost_20261228
for i in 5 6 7; do echo "== a03 GPU $i"; sed "s/$P//g" $t3/log3_$i.txt | cut -c1-160; done
echo "== carry s6"; (cd $O/dot_o35g_r34ptatime_20261228/src && $PY -I scripts/r34_carry_read.py $p/carry/c0sph1_s6 $p/carry/pta_s6)
echo "== carry controls"; cat $cpo/log_1.txt; for s in 4 5 6; do [ -f $cpo/pta_s$s.log ] && { echo "-- s$s"; grep -E "^(base|ptaoff|ptafrz4|ptamean) " $cpo/pta_s$s.log | cut -c1-400; }; done
echo "== PTA progress"; for f in $p/run/s*/*/progress.json; do echo "$(echo $f | sed "s|$p/run/||; s|$P||") $(tr -d '\n ' < $f | cut -c1-150)"; done
tmux ls | grep -E "dot_r34"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
