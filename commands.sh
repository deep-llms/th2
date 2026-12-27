#1 +40+a
#th2-o35g-dot-r28prog-20261228-a01
printf 'READ-ONLY (o35g): R28 ASOS progress (progress.json loss and quick calibration read, END lines, errors); GPUs; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
B=$O/dot_r28asos_20261228
cat $B/log_s*.txt 2>/dev/null
for f in $B/carry28_*/progress.json; do [ -s "$f" ] && echo "$(basename $(dirname $f)) $(tr -d '\n ' < $f | cut -c1-900)"; done
for f in $B/*.log; do tail -c 600 "$f" | grep -q "Error\|Traceback" && { echo "ERR $f"; tail -4 "$f" | cut -c1-200; }; done
