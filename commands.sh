#1 +40+a
#th2-gepj-a2-level1-probe-20261213-a03
set -uo pipefail
printf 'A2_LEVEL1_PROBE_3 (reads the wc69 backup; writes only into a2_level1_20261213; never signals a process)\n'
date -u
B=/mnt/local/_backup/deep-llms_th2/wc69-bak
O=/mnt/local/_outputs/deep-llms_th2/a2_level1_20261213
DATA=$B/6y3o-a2-inputs-20261028-a01/run/inputs/data
ls -la "$DATA" | head -40
head -c 4000 "$DATA/manifest.json"; printf '\n'
for f in $B/6y3o-a2-stage1-heals-20261029-a01/supervised/run/results/a2_stage1/manifests/heal.json \
         $B/6y3o-a2-stage1b-fwe-part2-20261030-a01/supervised/run/results/a2_stage1_fwe/manifests/heal.json; do
  printf '== %s\n' "$f"; head -c 2200 "$f"; printf '\n'
done
for d in a2_dclm_shuffle2030_rebuild_20261103 a2_why_fwe_shuffle2030_20261104; do
  printf '== %s\n' "$d"; head -c 2200 "$B/wc69-preservation-20261111-a01/data_metadata/$d/manifest.json"; printf '\n'
done
cd "$O" || exit 3
L=$O/inputs_list.txt
: > "$L"
find "$DATA" -maxdepth 1 -type f -size -300M ! -name 'heal.*' -printf '%p\n' >> "$L"
for f in $B/6y3o-a2-stage1-heals-20261029-a01/supervised/run/results/a2_stage1/manifests/heal.json \
         $B/6y3o-a2-stage1-heals-20261029-a01/supervised/run/results/a2_stage1/manifests/source_plan.json \
         $B/6y3o-a2-stage1b-fwe-part2-20261030-a01/supervised/run/results/a2_stage1_fwe/manifests/heal.json \
         $B/6y3o-a2-stage1b-fwe-part2-20261030-a01/supervised/run/results/a2_stage1_fwe/manifests/source_plan.json \
         $B/6y3o-a2-mech-20261031-a01/results/a2_mech_20261031/config/plan.json; do echo "$f" >> "$L"; done
for d in a2_dclm_shuffle2030_rebuild_20261103 a2_why_fwe_shuffle2030_20261104; do
  find "$B/wc69-preservation-20261111-a01/data_metadata/$d" -maxdepth 1 -type f -name '*.json' -printf '%p\n' >> "$L"
done
cat "$L"
test -e a2_level1_inputs.tar.gz || tar -czf a2_level1_inputs.tar.gz -T "$L" 2>&1 | tail -3
for t in f11_calibration.tar.gz a2_level1_inputs.tar.gz; do
  test -e "$t.part000" || split -b 15000000 -d -a 3 "$t" "$t.part"
done
ls -la "$O"; sha256sum "$O"/*.tar.gz "$O"/*.part*
printf 'PROBE3_DONE\n'
