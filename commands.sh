#1 +30+a
#th2-pq5r-dot-rebuild-and-l108-status-20261201-a01
printf 'READ_ONLY_STATUS (never signals a process)\n'
date -u
p=/mnt/local/_outputs/deep-llms_th2/dot_rebuild_prep_20261201_a02
cat $p/e2x/status.json 2>/dev/null | python3 -c "import sys,json;d=json.load(sys.stdin);print({k:(v.get('ok'),v.get('utc'),str(v.get('error',''))[:200]) for k,v in d['stages'].items()})" 2>/dev/null
tail -2 $p/e2x/driver.log 2>/dev/null | cut -c1-200
tail -2 $p/e2x/e2x.log 2>/dev/null | cut -c1-200
cat $p/exit.txt 2>/dev/null
o=/mnt/local/_outputs/deep-llms_th2/dot_l108_20261201
tail -n 12 $o/supervisor.log 2>/dev/null | cut -c1-240
cat $o/run/jobs.json 2>/dev/null | head -c 600; echo
for f in $o/run/s*/*/progress.json; do [ -f "$f" ] && echo "$f $(cat $f | head -c 150)"; done 2>/dev/null
cat $o/run/failure.json 2>/dev/null
tmux ls 2>&1
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
ls -la /mnt/local/_gpu_guard/
