#1 +20+a
#th2-o35g-dot-r47read-20261231-a02
printf 'o35g read-only: R47 paper-seed and R48 stationarity-seed queues and progress; never signals a process\n'
date -u
b=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r47seeds_20261230
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
cat $b/queue.log 2>/dev/null
for f in $b/direct_s*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-300) | $(tail -c 300 $f | tr '\n' ' ')"; done
for p in $b/run/s*/*/progress.json; do [ -f $p ] && echo "$p: $(tr -d '\n ' < $p | cut -c1-140)"; done | sed "s|$b/run/||; s|$P||"
c=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r48stat_20261231_a03
cat $c/queue.log 2>/dev/null
for p in $c/run/s*/*/progress.json; do [ -f $p ] && echo "R48 $p: $(tr -d '\n ' < $p | cut -c1-140)"; done | sed "s|$c/run/||; s|dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_||"
tmux ls 2>/dev/null | grep -E "dot_r4[78]"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
