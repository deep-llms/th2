#1 +20+a
#th2-o35g-dot-r43read-20261230-a01
printf 'o35g read-only: R43 timing ratio, locked step count, queue and fit progress; never signals a process\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r43_20261230
cat $out/timing.log 2>/dev/null | tail -8
cat $out/queue.log 2>/dev/null
grep -o "dcfu_cmpre_1x'\] = dict(_DCF2, steps=[0-9]*" $out/src/efficient_llm/warm_order/loop_screen.py
for f in $out/direct_s*_m2b2.log; do echo "$f: $(grep -E 'STAGE|END|Error|Traceback' $f | tr '\n' ' ' | cut -c1-300)"; done
for s in 4 5; do p=$(ls $out/run/s$s/*/progress.json 2>/dev/null | head -1); [ -n "$p" ] && echo "s$s $(head -c 200 $p)"; done
tmux ls 2>/dev/null | grep dot_r43
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
