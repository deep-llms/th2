#1 +40+a
#th2-o35g-dot-progress-20261227-1735
printf 'READ-ONLY progress check on o35g: carry16 R25 / R24 workers, data rebuild, GPUs; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
B=$O/dot_r25_20261227
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
tail -4 $B/log_waiter2.txt 2>&1
cat $B/log_w*.txt 2>/dev/null | grep -E "END|WORKER_DONE" | cut -c1-120
ls $B/claim | wc -l
for d in $B/carryL_*; do [ -d "$d" ] || continue; p=$d/progress.json; [ -s "$p" ] && printf '%s %s\n' "$(basename $d)" "$(head -c 160 $p)"; [ -s $d/summary.json ] && echo "$(basename $d) DONE"; done 2>/dev/null | cut -c1-200
for f in $B/*.log; do tail -c 400 $f | grep -q "Error\|Traceback" && { echo "ERR $f"; tail -4 $f | cut -c1-200; }; done
P=$O/dot_rebuild_prep_20261227_o35g_a01
tail -3 $P/wait.log 2>&1; cat $P/exit.txt 2>/dev/null; tail -2 $P/e2/driver.log 2>/dev/null | cut -c1-160
ls /mnt/local/_data/deep-llms_th2/dot_data_20261128/raw/dclm/ 2>/dev/null | wc -l
