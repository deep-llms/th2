#1 +20+a
#th2-gepj-a2-level1-slim-20261213-a04
set -uo pipefail
printf 'A2_LEVEL1_SLIM (reads the wc69 backup; writes only into a2_level1_20261213; never signals a process)\n'
date -u
B=/mnt/local/_backup/deep-llms_th2/wc69-bak
O=/mnt/local/_outputs/deep-llms_th2/a2_level1_20261213
DATA=$B/6y3o-a2-inputs-20261028-a01/run/inputs/data
cd "$O" || exit 3
L=$O/slim_list.txt
printf '%s\n' "$DATA/final.bin" "$DATA/final.starts" "$DATA/manifest.json" \
  $B/6y3o-a2-stage1-heals-20261029-a01/supervised/run/results/a2_stage1/manifests/heal.json \
  $B/6y3o-a2-stage1b-fwe-part2-20261030-a01/supervised/run/results/a2_stage1_fwe/manifests/heal.json \
  $B/wc69-preservation-20261111-a01/data_metadata/a2_dclm_shuffle2030_rebuild_20261103/manifest.json \
  $B/wc69-preservation-20261111-a01/data_metadata/a2_why_fwe_shuffle2030_20261104/manifest.json \
  $B/6y3o-a2-mech-20261031-a01/results/a2_mech_20261031/config/plan.json > "$L"
test -e a2_level1_slim.tar.gz || tar -czf a2_level1_slim.tar.gz -T "$L" 2>&1 | tail -3
test -e a2_level1_slim.tar.gz.part000 || split -b 15000000 -d -a 3 a2_level1_slim.tar.gz a2_level1_slim.tar.gz.part
sha256sum "$DATA/final.bin" "$DATA/final.starts" a2_level1_slim.tar.gz a2_level1_slim.tar.gz.part*
ls -la a2_level1_slim.tar.gz*
printf 'SLIM_DONE\n'
