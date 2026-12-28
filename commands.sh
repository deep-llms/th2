#1 +30+a
#th2-o35g-dot-r35state-20261228-a02
printf 'o35g read-only state: free disk for the council R36 download (about 12.3 GB to /mnt/local/_data), R35 fit progress (GPUs 0 / 1 / 5 / 6), source-checkpoint table evaluation s5 (GPU 7), PTA DCLM progress (GPUs 2-4); never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
r=$O/dot_o35g_r35_20261228; p=$O/dot_o35g_r34pta_20261228
df -h /mnt/local /mnt/local/_data 2>/dev/null | sort -u
du -sh /mnt/local/_data/deep-llms_th2 /mnt/local/_outputs/deep-llms_th2 2>/dev/null
ls /mnt/local/_data/deep-llms_th2/
for f in $r/run/s*/*/progress.json; do echo "$(echo $f | sed "s|$r/run/||; s|$P||") $(tr -d '\n ' < $f | cut -c1-160)"; done
for i in 0 1 5 6 7; do echo "GPU $i: $(tail -2 $r/direct_$i.log | tr '\n' ' ' | sed "s/$P//g" | cut -c1-200)"; done
grep -E "^R[0-9]" $r/eval_s5_base.log 2>/dev/null | tail -3
echo "== PTA progress"; for f in $p/run/s*/*/progress.json; do echo "$(echo $f | sed "s|$p/run/||; s|$P||") $(tr -d '\n ' < $f | cut -c1-150)"; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
