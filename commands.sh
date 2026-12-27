#1 +90+a
#th2-o35g-dot-r28read-20261228-a00
printf 'READ-ONLY (o35g): R28 read - ASOS (per-sample deviations halved) vs its replay control on carry28_linked with the locked rule (scripts/r28_analysis.py, R* = 8, fresh set 880), training curves; GPUs; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
B=$O/dot_r28asos_20261228
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
cat $B/log_s*.txt 2>/dev/null
for f in $B/*.log; do tail -c 600 "$f" | grep -q "Error\|Traceback" && { echo "ERR $f"; tail -4 "$f" | cut -c1-200; }; done
"$PY" -I scripts/r28_analysis.py $B 2>&1 | cut -c1-400
"$PY" -I scripts/r27_analysis.py $B 2>&1 | grep -v "^   ASOS s" | cut -c1-300
"$PY" -I scripts/r27_curves.py $B 2>&1 | cut -c1-200
