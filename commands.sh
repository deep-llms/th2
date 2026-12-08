#1 +10+a
#th2-gepj-uptime-20261209-a01
set -uo pipefail
printf 'READ_ONLY_UPTIME (never writes, never signals a process)\n'
date -u
uptime 2>&1
cat /proc/uptime 2>&1
ps -o lstart= -p 1 2>&1
ls -ld --time-style=full-iso /mnt/local /mnt/local/deep-llms_th2 /mnt/local/_conda_install 2>&1
