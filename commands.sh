#1 +15+a
#th2-gepj-backup-listing-20261211-a07
set -uo pipefail
printf 'READ_ONLY_BACKUP_LISTING a07 (ls/du/df/find only; never writes, never signals a process)\n'
date -u
df -h /mnt/local 2>&1 | tail -1
printf '== /mnt\n'; ls -la /mnt 2>&1 | head -20
printf '== /mnt/local\n'; ls -la /mnt/local 2>&1 | head -40
printf '== /\n'; ls -la / 2>&1 | head -40
for B in /mnt/local/_b200 /mnt/_b200 /_b200 /mnt/local/_backup /mnt/_backup /_backup "$HOME/_b200"; do
  if [ -d "$B" ]; then
    printf '== FOUND %s\n' "$B"; ls -la "$B" 2>&1 | head -40
    for d in "$B"/*/; do [ -d "$d" ] && { printf '== %s ' "$d"; timeout 180 du -sh "$d" 2>&1 | tail -1; }; done
  else printf 'absent %s\n' "$B"; fi
done
printf '== find _b200 / backup (depth 4)\n'
timeout 180 find / -maxdepth 4 \( -iname '_b200*' -o -iname '*b200_backup*' -o -iname '_backup*' \) -not -path '/proc/*' 2>/dev/null | head -20
