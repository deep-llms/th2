#1 +360+a
#th2-gepj-dot-x5-downstream-launch-20261212-a01
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'X5 DOWNSTREAM a01: score 5 more pinned zero-shot tasks on every finished checkpoint (links into a new folder; reads the old runs only; never signals a process)\n'
date -u
hostname
out=/mnt/local/_outputs/deep-llms_th2/dot_gepj_x5_20261212
src=$out/src
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
l216=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l216_20261212
if [ -e "$out" ]; then echo X5_ALREADY_LAUNCHED; tail -n 20 "$out/queue.log" 2>/dev/null || true; ls -la "$out/bundle" 2>/dev/null || true; exit 0; fi
test -x "$PY"
command -v tmux >/dev/null
mkdir -p "$src"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
gunzip -c resources/downstream_x5_requests_20261212.json.gz > "$out/requests_x5.json"
echo "5aa65d693957ca49111ba9b05a245cb6eae525dc88685a79e0535378e6fed740  $out/requests_x5.json" | sha256sum -c -
(cd "$src" && find efficient_llm scripts eval run_experiments.py -type f -name '*.py' | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
cmd="$PY -u scripts/x5_downstream_queue.py --out $out --requests $out/requests_x5.json --gpus 0 1 2 3 4 5 6 7 --per-part 60 --stop-when $l216/run/terminal.json > $out/queue.log 2>&1"
tmux new-session -d -s dotx5_20261212 -c "$src" "$cmd"
tmux set-option -w -t dotx5_20261212 remain-on-exit on
echo LAUNCHED_TMUX dotx5_20261212
sleep 300
tail -n 30 "$out/queue.log" | cut -c1-220
python3 - "$out/plan.json" <<'PY' || true
import json, sys, collections
p = json.load(open(sys.argv[1]))
print('PLAN_SCORES', len(p['jobs']), 'TIERS', dict(collections.Counter(j['tier'] for j in p['jobs'])),
      'UNKNOWN_ARMS', len(p['unknown_arms']))
print('BATCHES', dict(collections.Counter(j['batch'] for j in p['jobs'])))
print('UNKNOWN_SAMPLE', p['unknown_arms'][:8])
PY
true
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
