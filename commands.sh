#1 +60+a
#th2-o35g-dot-r25read-20261227-1825
printf 'READ-ONLY (o35g): R25 phase 1 + R24 training jobs with the registered rules (scripts/r25_analysis.py from this sync), R24 tables, vhold evaluations, data rebuild state; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
B=$O/dot_r25_20261227
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
cat $B/log_w*.txt 2>/dev/null | grep -E "END|WORKER_DONE" | cut -c1-110 | tail -25
ls $B/claim | wc -l
for f in $B/*.log; do tail -c 400 $f | grep -q "Error\|Traceback" && { echo "ERR $f"; tail -4 $f | cut -c1-200; }; done
"$PY" -I scripts/r25_analysis.py $B 2>&1 | cut -c1-260
P=$O/dot_rebuild_prep_20261227_o35g_a01
cat $P/exit.txt 2>/dev/null; tail -2 $P/e2/driver.log 2>/dev/null | cut -c1-160; tail -2 $P/e2x/driver.log 2>/dev/null | cut -c1-160
