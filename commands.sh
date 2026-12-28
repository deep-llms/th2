#1 +20+a
#th2-o35g-dot-disk-20261229-a02
printf 'o35g read-only: free space of the data and output paths (os.statvfs on each path only; df gave no output in a01) before the council R36 download of about 12.3 GB; never signals a process\n'
date -u
for d in /mnt/local/_data/deep-llms_th2 /mnt/local/_outputs/deep-llms_th2 /mnt/local; do timeout 10 python3 -c "
import os, sys
s = os.statvfs(sys.argv[1])
print(sys.argv[1], 'free GB %.1f of %.1f' % (s.f_bavail * s.f_frsize / 1e9, s.f_blocks * s.f_frsize / 1e9))
" $d || echo "$d statvfs timed out"; done
