#1 +20+a
#th2-o35g-dot-r52chk-20260101-a02
printf 'o35g read-only: R52 progress and crash check; never signals a process\n'
date -u
d=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r52wca_20260101
tail -n 12 $d/queue.log 2>/dev/null
for p in $d/run/s*/*/progress.json; do echo "$p: $(tr -d '\n ' < $p | cut -c1-150)"; done | sed "s|$d/run/||; s|dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_||"
grep -rlE "Traceback|CUDA error|Killed|out of memory" $d --include=*.log 2>/dev/null | head -5
for f in $(grep -rlE "Traceback|CUDA error|out of memory" $d --include=*.log 2>/dev/null | head -2); do echo "== $f"; grep -E -A3 "Traceback|Error" $f | tail -8 | cut -c1-200; done
tmux ls 2>/dev/null | grep -E "dot_r52"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
