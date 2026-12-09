#1 +15+a
#th2-gepj-backup-listing-20261210-a04
set -uo pipefail
printf 'READ_ONLY_BACKUP_LISTING a04 (ls/du/df only; never writes, never signals a process)\n'
date -u
df -h /mnt/local 2>&1 | tail -1
printf '== /mnt\n'; ls -la /mnt 2>&1 | head -20
printf '== /mnt/local\n'; ls -la /mnt/local 2>&1 | head -40
for B in /mnt/local/_backup /mnt/_backup /_backup; do
  if [ -d "$B" ]; then
    printf '== FOUND %s\n' "$B"; ls -la "$B" 2>&1 | head -40
    for d in "$B"/*/; do printf '== %s ' "$d"; timeout 180 du -sh "$d" 2>&1 | tail -1; done
  else printf 'absent %s\n' "$B"; fi
done
timeout 120 find /mnt -maxdepth 3 -iname '*backup*' 2>/dev/null | head -20
