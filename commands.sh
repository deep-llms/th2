#1 +45+a
#th2-gepj-backup-listing-20261209-a02
set -uo pipefail
printf 'READ_ONLY_BACKUP_LISTING (ls/du/find/df only; never writes, never signals a process)\n'
date -u
printf '== mounts\n'; df -h 2>&1 | grep -v -E '^(tmpfs|overlay|shm|udev)' | head -30
findmnt -rn -o TARGET,SOURCE,FSTYPE,SIZE 2>/dev/null | grep -v -E '^/(proc|sys|dev|run)' | head -40
printf '== /mnt\n'; ls -la /mnt 2>&1 | head -40
printf '== /mnt/local\n'; ls -la /mnt/local 2>&1 | head -40
printf '== *backup* names under /mnt (depth <= 3) and /\n'
timeout 240 find /mnt -maxdepth 3 -iname '*backup*' 2>/dev/null | head -50
ls -d /*backup* /data*/*backup* /home/*/*backup* 2>/dev/null | head -20
B=/mnt/local/_backup
if [ -d "$B" ]; then
  printf '== %s\n' "$B"; ls -la "$B" 2>&1 | head -60
  for d in "$B"/*/; do printf '== %s ' "$d"; timeout 240 du -sh "$d" 2>&1 | tail -1; ls "$d" 2>&1 | head -30; done
  for d in "$B"/*/; do printf '.pt %s ' "$d"; timeout 240 find "$d" -name '*.pt' 2>/dev/null | wc -l; done
fi
