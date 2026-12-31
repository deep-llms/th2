#1 +20+a
#th2-o35g-dot-drachk-20261231-a01
printf 'o35g read-only: DRA a02 steps / dispatch check; never signals a process\n'
date -u
d=/mnt/local/_outputs/deep-llms_th2/dot_o35g_dra_20261231_a02
cat $d/timing.log $d/queue.log 2>/dev/null
for p in $d/run/s*/*/progress.json; do [ -f $p ] && echo "$p: $(tr -d '\n ' < $p | cut -c1-140)"; done | sed "s|$d/run/||; s|dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_||"
for f in $d/direct_s*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-300) | $(tail -c 250 $f | tr '\n' ' ')"; done
tmux ls 2>/dev/null | grep -E "dot_dra|dot_r4[78]"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
