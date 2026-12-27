#1 +60+a
#th2-o35g-dot-r25read-20261227-p01
printf 'READ-ONLY (o35g, partial: s4 done, s5 running): R25 phase 1 (DC-DOT, VPub on carry16_linked) with the registered rules (scripts/r25_analysis.py); pool health lines; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
B=$O/dot_r25_20261227
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
cat $B/log_waiter.txt; cat $B/log_w*.txt 2>/dev/null | grep -E "END|WORKER_DONE" | cut -c1-140
for f in $B/*.log; do tail -c 400 $f | grep -q "Error\|Traceback" && { echo "ERR $f"; tail -6 $f | cut -c1-220; }; done
cd $B/src && "$PY" -I scripts/r25_analysis.py $B 2>&1 | cut -c1-260
