#1 +60+a
#th2-o35g-dot-r37-20261229-a03
printf 'o35g (council R37): the a02 CM reruns stopped at once on the old stage logs (run/logs/*r37CM*: FileExistsError); move every remaining a01 CM file aside (mv, nothing deleted) and rerun CM s4 / s5 on GPUs 0 / 5 with the a02 wait scripts; stops nothing\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
out=$O/dot_o35g_r37_20261229
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
A=${P}tr_m2b2_sph1_r37CM_ft
for f in $out/run/logs/*r37CM_ft*; do case "$f" in *_a01_failed*) continue;; esac; [ -e "$f" ] && mv "$f" "${f}_a01_failed" && echo "moved $(basename $f | sed "s/$P//")"; done
for s in 4 5; do
  for d in $out/run/s$s/$A $out/run/s$s/qualification-$A $out/run/direct_s${s}_$A.json; do [ -e "$d" ] && mv "$d" "${d}_a02_failed" && echo "moved $(basename $d | sed "s/$P//") (a02)"; done
done
for i in 0 5; do mv $out/direct2_$i.log $out/direct2_${i}_a02_failed.log 2>/dev/null; done
for s in 4 5; do mv $out/eval_s${s}_CM.log $out/eval_s${s}_CM_a02_failed.log 2>/dev/null; done
ls $out/run/logs/ | sed "s/$P//" | grep CM
for i in 0 5; do
  if tmux has-session -t dot_r37b_$i 2>/dev/null; then echo "dot_r37b_$i still exists, not restarted"; continue; fi
  tmux new-session -d -s dot_r37b_$i -c "$out/src" "bash $out/wait2_$i.sh > $out/direct2_$i.log 2>&1" && echo "RESTARTED GPU $i CM"
done
sleep 30
for i in 0 5; do echo "GPU $i: $(tail -2 $out/direct2_$i.log | tr '\n' ' ' | cut -c1-200)"; done
tmux ls | grep -E "dot_r37"
