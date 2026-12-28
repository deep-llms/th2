#1 +60+a
#th2-o35g-dot-r33timing-20261228-a02
printf 'o35g (council R33): the a01 timing runs failed on import (scripts/r33_timing.py run as a file did not see the repo root); copy the fixed script into the timing source copy and rerun the five-arm same-GPU timing on GPUs 5 / 6 now, and on any of GPUs 0-2 whose waiter already ran and failed (the others pick up the fixed file when they start); stops nothing\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
src=$O/dot_o35g_r31dbf_20261228/src
out=$O/dot_o35g_r33timing_20261228
cp scripts/r33_timing.py "$src/scripts/" && grep -c "make the repo root importable" "$src/scripts/r33_timing.py"
for i in 5 6; do
  if tmux has-session -t dot_r33t_$i 2>/dev/null; then echo "dot_r33t_$i still running, kept"; continue; fi
  mv "$out/log_$i.txt" "$out/log_${i}_a01_failed.txt" 2>/dev/null
  tmux new-session -d -s dot_r33t_$i -c "$src" "bash $out/now_$i.sh > $out/log_$i.txt 2>&1" && echo "TIMING GPU $i restarted"
done
for i in 0 1 2; do
  if tmux has-session -t dot_r33t_$i 2>/dev/null; then echo "dot_r33t_$i waiting or running, kept (it reads the fixed file when it starts)"; continue; fi
  if grep -q "END timing" "$out/log_$i.txt" 2>/dev/null; then
    mv "$out/log_$i.txt" "$out/log_${i}_a01_failed.txt"
    tmux new-session -d -s dot_r33t_$i -c "$src" "bash $out/wait_$i.sh > $out/log_$i.txt 2>&1" && echo "TIMING GPU $i restarted"
  fi
done
sleep 60
tmux ls | grep dot_r33t
for i in 0 1 2 5 6; do echo "GPU $i: $(tail -2 $out/log_$i.txt 2>/dev/null | tr '\n' ' ' | cut -c1-200)"; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
