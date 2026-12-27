#1 +40+a
#th2-o35g-dot-state-r28-20261228-a01
printf 'READ-ONLY (o35g): R28 ASOS progress (progress.json, END lines, errors) and the five DCLM direct runs (stage rc, fit progress.json); GPUs; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
tmux ls 2>/dev/null | grep -E "dot_r25asosb|dot_r25dclm"
B=$O/dot_r28asos_20261228
cat $B/log_s*.txt 2>/dev/null
for f in $B/carry28_*/progress.json; do [ -s "$f" ] && echo "$(basename $(dirname $f)) $(cut -c1-160 $f)"; done
for f in $B/*.log; do tail -c 600 "$f" | grep -q "Error\|Traceback" && { echo "ERR $f"; tail -4 "$f" | cut -c1-200; }; done
for d in $O/dot_o35g_r19c_20261227 $O/dot_o35g_sph1_20261227; do
  for f in $d/run/direct_*.json; do [ -s "$f" ] && echo "$(basename $f) $(grep -o '"[a-z_0-9]*": {"rc": [0-9-]*' $f | tr '\n' ' ')"; done
  find $d/run -name progress.json -mmin -60 2>/dev/null | while read f; do echo "${f#$d/run/} $(cut -c1-120 $f)"; done
done
