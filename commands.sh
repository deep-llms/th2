#1 +40+a
#th2-wbpa-dot-helixlog-20261225-p01
set -uo pipefail
printf 'READ-ONLY: the failed G2 helix fit log (no process is touched)\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
L=$O/dot_wbpa_helix_20261225/run/logs/fit-s4-tr_m4b2_helix_eqtx_2x.log
wc -l "$L"
grep -n -E "Error|Traceback|error|File \"" "$L" | tail -n 30 | cut -c1-300
tail -n 25 "$L" | cut -c1-300
head -c 1500 $O/dot_wbpa_helix_20261225/run/failure.json 2>/dev/null; echo
