#1 +40+a
#th2-o35g-dot-backupcheck-20260102-a01
printf 'o35g read-only: look for a _backup folder (user question), plus R66 progress; never signals a process, writes nothing\n'
date -u; hostname; echo "pwd: $(pwd)"; echo "HOME: $HOME"
for d in "$(pwd)" "$(pwd)/.." "$HOME" /mnt/local /mnt/local/_outputs /mnt/local/_outputs/deep-llms_th2 /mnt/local/_data /mnt /workspace /data; do
  [ -d "$d" ] && ls -ld "$d"/_backup* 2>/dev/null
done
echo "--- find _backup* (depth <= 4, 60 s cap)"
timeout 60 find "$HOME" /mnt/local -maxdepth 4 -name '_backup*' 2>/dev/null | head -20
echo "--- top of /mnt/local and HOME"
ls -la /mnt/local 2>/dev/null | head -25
ls -la "$HOME" 2>/dev/null | head -25
df -h /mnt/local 2>/dev/null | tail -1
echo "--- R66"
cat /mnt/local/_outputs/deep-llms_th2/dot_o35g_r66lmbase_20260102/queue.log 2>/dev/null
for p in /mnt/local/_outputs/deep-llms_th2/dot_o35g_r66lmbase_20260102/run/s*/*/progress.json; do [ -f $p ] && echo "$(basename $(dirname $p) | sed 's/.*parsched_//'): $(tr -d '\n ' < $p | cut -c1-80)"; done
tmux ls 2>/dev/null | grep -E "dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
