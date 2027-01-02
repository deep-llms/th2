#1 +40+a
#th2-o35g-dot-r65stop-20260102-a01
printf 'o35g R65 partial stop (council R57/59: the P5prime workspace bus is overwritten every turn, |alpha*delta| 12-87x |w|; old-version workspace runs are wasted). Stops ONLY the R65 tmux sessions running dot_router s2 / lookup_2sched s2 and the R65 queue (so fixed_single s1/s2 never start). Keeps R65 early_fusion s2, all of R64, R63 and the gpu guard. Also reads R64 s0 progress.\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r65p5c_20260102
p=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r64p5c_20260102
cat $out/queue.log 2>/dev/null
tmux has-session -t dot_r65_q 2>/dev/null && tmux kill-session -t dot_r65_q && echo "stopped dot_r65_q (queue)"
for tag in dot_router lookup_2sched; do
  g=$(grep -E "^$tag s2 -> GPU [0-9]" $out/queue.log 2>/dev/null | tail -n 1 | sed -E 's/.*GPU ([0-9]).*/\1/')
  if [ -n "$g" ] && tmux has-session -t dot_r65_g$g 2>/dev/null; then tmux kill-session -t dot_r65_g$g && echo "stopped dot_r65_g$g ($tag s2)"; else echo "no running session for $tag s2"; fi
done
sleep 5
tmux ls 2>/dev/null | grep -E "dot_r6"
for f in $p/direct_*.log $out/direct_*.log; do [ -f $f ] && echo "$(basename $(dirname $f))/$(basename $f): $(grep -E 'END|Error|Traceback' $f | tr '\n' ' ' | cut -c1-160)"; done
ls $p/runs/*.json $out/runs/*.json 2>/dev/null
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
