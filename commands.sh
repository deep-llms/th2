#1 +45+a
#th2-gepj-backup-find-20261204-a02
set -uo pipefail
printf 'READ_ONLY_BACKUP_FIND_SHARED (ls/find names only; never writes, never signals a process)\n'
date -u
df -h /workspace /checkpoint-fsx /code-fsx /data-fsx 2>&1
ls -la /workspace 2>&1 | head -30
for m in /workspace /checkpoint-fsx /code-fsx /data-fsx /home /root; do
  printf '== %s: *backup* or deep-llms* (depth <= 3)\n' "$m"
  timeout 180 find "$m" -maxdepth 3 -type d \( -iname '*backup*' -o -iname 'deep-llms*' -o -iname '*efficient_llm*' \) 2>/dev/null | head -40
done
