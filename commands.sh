#1 +40+a
#th2-wbpa-dot-l262c-traj-diag-20261222-a01
set -uo pipefail
printf 'READ_ONLY: tails of the failed L262c trajectory-readout fit logs (never signals a process)\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l262c_20261222
for s in s4 s5; do
  f=$(ls "$out"/run/logs/fit-$s-*traj*.log)
  printf '== %s (%s bytes)\n' "$f" "$(stat -c %s "$f")"
  grep -n -E "Traceback|Error|error|CUDA|memory" "$f" | head -n 20 | cut -c1-300
  tail -n 40 "$f" | cut -c1-300
done
grep -E "traj" "$out/supervisor.log" | cut -c1-250
ls "$out"/run/s4/*traj*/ 2>&1 | head -n 20
