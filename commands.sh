#1 +20+a
#th2-wbpa-dot-read-l276-20261223-a01
set -uo pipefail
printf 'READ-ONLY: L276 result files\n'
date -u
for s in 4 5; do printf 's%s ' "$s"; python3 -c "import json,sys;print(json.dumps(json.load(open(sys.argv[1]))['nll']))" /mnt/local/_outputs/deep-llms_th2/dot_eval_extrap_l276_20261223/plain4x_s$s.json; done
tmux ls 2>&1 | grep evalex
