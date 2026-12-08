#1 +45+a
#th2-gepj-backup-listing-20261209-a03
set -uo pipefail
printf 'READ_ONLY_BACKUP_LISTING a03 (ls/find only, bounded; never writes, never signals a process)\n'
date -u
for m in /checkpoint-fsx /data-fsx /code-fsx; do
  printf '== %s (depth 1)\n' "$m"; timeout 60 ls -la "$m" 2>&1 | head -40
  printf '== *backup* under %s (depth <= 3)\n' "$m"; timeout 180 find "$m" -maxdepth 3 -iname '*backup*' 2>/dev/null | head -30
done
printf '== /mnt/local/_outputs\n'; ls -la /mnt/local/_outputs 2>&1 | head; ls /mnt/local/_outputs/* 2>&1 | head -40
