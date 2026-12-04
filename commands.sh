#1 +45+a
#th2-gepj-backup-find-20261204-a01
set -uo pipefail
printf 'READ_ONLY_BACKUP_FIND (ls/du/find only; never writes, never signals a process)\n'
date -u
ls -la / /mnt /mnt/local 2>&1 | head -80
printf '== dirs named *backup* (depth <= 5, local filesystems)\n'
timeout 300 find / -xdev -maxdepth 5 -type d -iname '*backup*' 2>/dev/null | grep -v -E '^/(proc|sys|usr|lib|snap)' | head -60
timeout 300 find /mnt/local -maxdepth 5 -type d -iname '*backup*' 2>/dev/null | head -60
for h in /root /home/*; do timeout 120 find "$h" -maxdepth 3 -type d -iname '*backup*' 2>/dev/null | head -20; done
printf '== A2-like dirs under /mnt/local (depth <= 4)\n'
timeout 300 find /mnt/local -maxdepth 4 -type d \( -iname '*a2_*' -o -iname '*a2-*' -o -iname '*wc69*' \) 2>/dev/null | head -80
printf '== sizes of /mnt/local top level\n'
timeout 400 du -sh /mnt/local/* 2>/dev/null | sort -h | tail -30
printf '== uptime\n'
uptime
