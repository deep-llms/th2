#1 +30+a
#th2-o35g-dot-r35state-20261228-a01
printf 'o35g read-only state (council R35 / R34): R35 fit progress and logs (GPUs 0 / 1 / 5 / 6), the source-checkpoint table evaluation (GPU 7), PTA DCLM progress (GPUs 2-4); never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
r=$O/dot_o35g_r35_20261228; p=$O/dot_o35g_r34pta_20261228
for i in 0 1 5 6 7; do echo "== GPU $i: $(tail -3 $r/direct_$i.log | tr '\n' ' ' | sed "s/$P//g" | cut -c1-300)"; done
for f in $r/run/s*/*/progress.json; do echo "$(echo $f | sed "s|$r/run/||; s|$P||") $(tr -d '\n ' < $f | cut -c1-160)"; done
for f in $r/run/direct_*.json; do echo "$(basename $f | sed "s/$P//") $(tr -d '\n ' < $f | cut -c1-200)"; done
for s in 4 5; do echo "-- base eval s$s"; grep -E "^R[0-9]" $r/eval_s${s}_base.log 2>/dev/null; tail -2 $r/eval_s${s}_base.log 2>/dev/null | cut -c1-200; done
ls $r/run/s4/*/ 2>/dev/null | head -20
echo "== PTA progress"; for f in $p/run/s*/*/progress.json; do echo "$(echo $f | sed "s|$p/run/||; s|$P||") $(tr -d '\n ' < $f | cut -c1-150)"; done
tmux ls | grep -E "dot_r3"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
