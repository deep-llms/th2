#1 +20+a
#th2-gepj-a2-level1-probe-20261213-a01
set -uo pipefail
printf 'READ_ONLY_A2_INPUT_PROBE (lists files only; never signals a process, writes nothing)\n'
date -u; hostname
for r in /mnt/local/_outputs/deep-llms_th2 /mnt/local/_backup/deep-llms_th2 /mnt/local/_backup; do
  printf '== %s\n' "$r"; ls -1 "$r" 2>&1 | grep -i -E "a2|6y3o|wc69|backup|inputs" | head -60
done
df -h /mnt/local 2>&1 | tail -n 2
for r in /mnt/local/_outputs/deep-llms_th2 /mnt/local/_backup; do
  printf '== find %s\n' "$r"
  timeout 600 find "$r" -maxdepth 9 \( -path '*shuffle2030*' -o -path '*a2_stage1*manifests*' -o -path '*a2_family_20261107*f11*' -o -path '*a2_mech_20261031/config*' \) \
    \( -name 'heal.bin' -o -name 'heal.starts' -o -name 'manifest.json' -o -name '*calib*' -o -name '*temperature*' -o -name '*.json' \) -printf '%s %p\n' 2>/dev/null | head -80
  timeout 600 find "$r" -maxdepth 9 \( -iname '*final*token*' -o -iname 'final.bin' -o -iname 'final*.npy' -o -iname '*culturax*final*' \) -printf '%s %p\n' 2>/dev/null | head -20
done
printf 'PROBE_DONE\n'
