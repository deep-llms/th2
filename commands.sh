#1 +60+a
#th2-gepj-dot-l232-stop-nonstandard-fits-20261214-a01
set -uo pipefail
printf 'L232: stop only the running NON-STANDARD fits (user 14 Dec: rerun everything as standard MoE): SIGTERM to the exact local_screen.py fit PIDs of smoeE4 s4/s5/s6, smoeB4 s6, smoeB8 s4; the supervisor then starts the pending standard smoeA8 fits. No other process is touched.\n'
date -u
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
base=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l232_20261214/run
for sa in 4:smoeE4 5:smoeE4 6:smoeE4 6:smoeB4 4:smoeB8; do
  s=${sa%%:*}; a=${P}${sa#*:}_eqw2
  for pid in $(pgrep -u "$(id -u)" -f "scripts/local_screen.py run" || true); do
    cmd=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null) || continue
    case "$cmd" in *"--base $base --seed $s --arm $a "*|*"--base $base --seed $s --arm $a") echo "STOP pid $pid s$s ${sa#*:}"; kill -TERM "$pid";; esac
  done
done
sleep 45
cat "$base/jobs.json" | python3 -c "import json,sys;j=json.load(sys.stdin);print('RUNNING', j['running']);print('PENDING', j['pending'])" | sed "s/$P//g" | cut -c1-900
tail -n 12 /mnt/local/_outputs/deep-llms_th2/dot_gepj_l232_20261214/supervisor.log | sed "s/$P//g" | cut -c1-160
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
printf 'DONE\n'
