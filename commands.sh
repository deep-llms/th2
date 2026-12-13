#1 +240+a
#th2-gepj-dot-l232-stop-20261214-a01
set -uo pipefail
printf 'L232 STOP (user 14 Dec: rerun everything as standard MoE; the remaining A4 / A8 use the pre-review recipe): Ctrl-C to the L231 supervisor tmux only; its finally block stops its own children and restores the native burn\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l232_20261214
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
tmux has-session -t dotl232_20261214 2>/dev/null || { echo NO_L232_SESSION; tmux ls; exit 0; }
test -f "$out/run/terminal.json" && { echo ALREADY_TERMINAL; cat "$out/run/terminal.json" | head -c 400; exit 0; }
tmux send-keys -t dotl232_20261214 C-c
for i in $(seq 1 36); do test -f "$out/run/terminal.json" && break; sleep 5; done
printf 'TERMINAL '; cat "$out/run/terminal.json" 2>/dev/null | head -c 300; printf '\n'
tail -n 12 "$out/supervisor.log" | cut -c1-200
if python3 -c "import json,sys;t=json.load(open(sys.argv[1]));sys.exit(0 if t.get('native_restored') else 1)" "$out/run/terminal.json"; then
  test -e "$out/inspection-a01.json" || "$PY" scripts/node_gpu_inspect.py "$out/inspection-a01.json"
  sha256sum "$out/inspection-a01.json"
else
  printf 'NATIVE_NOT_RESTORED\n'
fi
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
ls -la /mnt/local/_gpu_guard/ | tail -n +2
