#1 +40+a
#th2-wbpa-dot-l266-cancel-20261222-a01
set -uo pipefail
printf 'CANCEL the not-yet-started L266 jobs (wrong base: the 50%% tilt); signals no process: the pool records START_FAILED when it reaches them\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l266_20261222
if python3 -c "import json,sys;j=json.load(open(sys.argv[1]));print('pending',len(j['pending']),'running',j['running']);sys.exit(0 if not j['running'] else 3)" "$out/run/jobs.json"; then
  test -d "$out/src" && mv "$out/src" "$out/src.cancelled_20261222" && printf 'L266 cancelled on 22 Dec (base = 50%% one-loop tilt, which loses the deep-loop gain); jobs end with START_FAILED\n' > "$out/CANCELLED.txt"
  ls -la "$out"
else
  echo NOT_CANCELLED_A_JOB_ALREADY_RUNS
fi
