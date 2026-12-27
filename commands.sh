#1 +30+a
#th2-o35g-dot-gpuapps-20261227-a01
printf 'o35g: read-only look at the GPU processes (15 compute apps after my sessions ended; the pool helper waits for exactly 8); no process is touched\n'
date -u
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory,process_name --format=csv,noheader 2>&1 | cut -c1-120
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o pid=,ppid=,etime=,args= -p $p 2>/dev/null | cut -c1-150; done
ps -eo pid,ppid,etime,args | grep -E "burn|guard|dot_carry|node_gpu" | grep -v grep | cut -c1-150 | head -20
tail -5 /mnt/local/_outputs/deep-llms_th2/dot_o35g_poolstart_a02_20261227/helper.log 2>/dev/null
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
