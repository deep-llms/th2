#1 +40+a
#th2-o35g-dot-r61read-20260102-a02
printf 'o35g read-only: R58 end state, R61 (DOT-WM s3/s4) and R62 (P_bal s3/s4) queues; never signals a process\n'
date -u
o=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r61dotwm_20260102
q=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r62pbal_20260102
r=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r58c6_20260101
cat $o/queue.log 2>/dev/null; cat $q/queue.log 2>/dev/null
for f in $o/direct_*.log $q/direct_*.log; do [ -f $f ] && echo "$(basename $f): $(tr '\n' ' ' < $f | cut -c1-160)"; done
for f in $o/runs/log_*_s*.txt; do [ -f $f ] && echo "$(basename $f): $(tail -n 1 $f | cut -c1-150)"; done
for f in $r/direct_*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'END|Error|Traceback' $f | tr '\n' ' ' | cut -c1-300)"; done
for p in $r/run/s*/*/progress.json; do echo "$(basename $(dirname $p)): $(tr -d '\n ' < $p | cut -c1-80)"; done | sed 's|dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_||'
tmux ls 2>/dev/null | grep -E "dot_r5|dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
