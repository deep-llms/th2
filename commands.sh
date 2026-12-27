#1 +30+a
#th2-o35g-dot-r25-waiter2-20261227-a01
printf 'R25 on o35g: every GPU shows about 2.5 GB in use at idle, so the first waiter (free = under 1 GB) never starts a worker. Start a second waiter on the same claim queue with free = under 8 GB (no job can run twice: claims are atomic). Read-only look at the GPU processes; stops nothing\n'
date -u
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader 2>&1 | head -12
ps -eo pid,etime,args | grep -E "burn|guard" | grep -v grep | cut -c1-160 | head -8
pout=/mnt/local/_outputs/deep-llms_th2/dot_r25_20261227
test -s $pout/waiter.sh || { echo NO_WAITER_SCRIPT; exit 0; }
sed 's/\$2 < 1024/$2 < 8192/g' $pout/waiter.sh > $pout/waiter2.sh
grep -c '< 8192' $pout/waiter2.sh
tmux has-session -t dot_r25_wait2 2>/dev/null || tmux new-session -d -s dot_r25_wait2 "bash $pout/waiter2.sh > $pout/log_waiter2.txt 2>&1"
sleep 3
tmux ls 2>&1 | grep dot_r25
cat $pout/log_waiter.txt $pout/log_waiter2.txt 2>/dev/null | tail -6
ls /mnt/local/conda-py311/envs/ 2>&1
