#1 +30+a
#th2-pq5r-dot-data-rebuild-status-20261201-a01
printf 'READ_ONLY_REBUILD_STATUS (never signals a process)\n'
date -u
p=/mnt/local/_outputs/deep-llms_th2/dot_rebuild_prep_20261201_a02
tail -2 $p/wait.log 2>&1
for s in e2 e2x; do echo "== $s"; cat $p/$s/status.json 2>/dev/null | tr -d '\n' | cut -c1-600; echo; tail -3 $p/$s/driver.log 2>/dev/null | cut -c1-200; done
cat $p/exit.txt 2>/dev/null
ls /mnt/local/conda-py311/envs 2>&1
tmux ls 2>&1
df -h /mnt/local | tail -1
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
