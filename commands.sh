#1 +20+a
#th2-wbpa-dot-muonreplay-probe-20261225-p01
set -uo pipefail
printf 'READ-ONLY PROBE (never signals a process): Muon replay log\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_muonreplay_20261225
grep -v Warning "$out"/log_replay.txt 2>&1 | grep -v "^Consider\|for g in groups" | tail -n 8
tail -n 2 "$out"/log_job.txt 2>&1
cat "$out"/muon_replay_s4.json 2>/dev/null | head -c 300
