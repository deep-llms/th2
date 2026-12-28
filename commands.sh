#1 +30+a
#th2-o35g-dot-r34state-20261228-a03
printf 'o35g read-only state (council R34): PTA carry28 test-time controls (GPUs 0 / 1 / 5) and PTA DCLM progress (GPUs 2-4); never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
p=$O/dot_o35g_r34pta_20261228; cpo=$O/dot_o35g_r34carrypost_20261228
for i in 0 1 5; do echo "GPU $i: $(cat $cpo/log2_$i.txt | tr '\n' ' ')"; done
for s in 4 5 6; do echo "-- s$s"; grep -E "^(base|ptaoff|ptafrz4|ptamean) " $cpo/pta2_s$s.log | sed 's/ | /\n    /g' | grep -E "^(base|ptaoff|ptafrz4|ptamean)|R(1|2|3|4|5|6|8|12|16) " | cut -c1-120; tail -2 $cpo/pta2_s$s.log | cut -c1-200; done
echo "== PTA progress"; for f in $p/run/s*/*/progress.json; do echo "$(echo $f | sed "s|$p/run/||; s|$P||") $(tr -d '\n ' < $f | cut -c1-150)"; done
tmux ls | grep -E "dot_r34"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
