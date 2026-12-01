#1 +30+a
#th2-pq5r-dot-data-rebuild-status-20261201-a02
printf 'READ_ONLY_REBUILD_STATUS (never signals a process)\n'
date -u
p=/mnt/local/_outputs/deep-llms_th2/dot_rebuild_prep_20261201_a02
tail -2 $p/wait.log 2>&1
for s in e2 e2x; do echo "== $s"; cat $p/$s/status.json 2>/dev/null | python3 -c "import sys,json;d=json.load(sys.stdin);print({k:(v.get('ok'),v.get('utc'),str(v.get('error',''))[:200]) for k,v in d['stages'].items()})" 2>/dev/null; tail -2 $p/$s/driver.log 2>/dev/null | cut -c1-200; ls $p/$s 2>/dev/null | tr '\n' ' '; echo; done
cat $p/exit.txt 2>/dev/null
o=/mnt/local/_outputs/deep-llms_th2/dot_l108_20261201
tail -3 $o/supervisor.log 2>/dev/null | cut -c1-200
tmux ls 2>&1
uptime
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
ls -la /mnt/local/_gpu_guard/
