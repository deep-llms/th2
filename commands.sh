#1 +45+a
#th2-gepj-backup-listing-20261204-a01
set -uo pipefail
printf 'READ_ONLY_BACKUP_LISTING (ls/du/find only; never writes, never signals a process)\n'
date -u
B=/mnt/local/_backup
ls -la "$B" 2>&1
df -h /mnt/local 2>&1 | tail -1
for d in "$B"/*/; do
  printf '== %s\n' "$d"
  timeout 240 du -sh "$d" 2>&1 | tail -1
  ls -la "$d" 2>&1 | head -60
done
printf '== A2-like names (depth <= 4)\n'
timeout 240 find "$B" -maxdepth 4 \( -iname '*a2*' -o -iname '*wc69*' \) 2>/dev/null | head -150
printf '== per-dir sizes under deep-llms_th2 (depth 1)\n'
[ -d "$B/deep-llms_th2" ] && timeout 400 du -sh "$B"/deep-llms_th2/* 2>/dev/null | sort -h | tail -60
printf '== .pt count per backup root\n'
for d in "$B"/*/; do printf '%s ' "$d"; timeout 240 find "$d" -name '*.pt' 2>/dev/null | wc -l; done
