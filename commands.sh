#1 +120+a
#th2-pq5r-dot-l108-relaunch-after-reset-20261201-a02
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
date -u
hostname
insp=/mnt/local/_outputs/deep-llms_th2/dot_inspect_20261201_reset
prep=/mnt/local/_outputs/deep-llms_th2/dot_rebuild_prep_20261201_a02
out=/mnt/local/_outputs/deep-llms_th2/dot_l108_20261201
src=$out/src
base=$out/run
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
receipt=$insp/inspection-a01.json
rsha=8303c539a1ca31e00b1a522e3debba23445048de6c04e25d4adef92560eccc6e
if [ -e "$out" ]; then echo L108_ALREADY_LAUNCHED; cat "$base/jobs.json" 2>/dev/null || true; exit 0; fi
echo "$rsha  $receipt" | sha256sum -c -
test -x "$PY"
command -v tmux >/dev/null
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
jobs="0:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr14_16x 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr14_16x 0:huginn_p2c4c2_r1_lr28_16x 1:huginn_p2c4c2_r1_lr28_16x 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr14_8x 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr14_8x 0:huginn_p2c4c2_r1_lr28_8x 1:huginn_p2c4c2_r1_lr28_8x 0:huginn_r3_lr07_d2048_4x 1:huginn_r3_lr07_d2048_4x 0:dotpair_rand_inj_lin_si_coda_we_lr05_d1536_4x 1:dotpair_rand_inj_lin_si_coda_we_lr05_d1536_4x"
# the handoff starts only after the data rebuild finished cleanly (E2 MATCH, row pins, requests, E2X proof and rows)
cat > "$out/start.sh" <<SH
#!/bin/bash
set -u
for i in \$(seq 1 480); do [ -f "$prep/exit.txt" ] && break; sleep 30; done
grep -q "REBUILD_EXIT 0" "$prep/exit.txt" || { echo REBUILD_NOT_OK; cat "$prep/exit.txt"; exit 1; }
test -f "$prep/e2/complete.json" && test -f "$prep/e2x/complete.json" || { echo PREP_INCOMPLETE; exit 1; }
test -f "$data/downstream/requests.json" && test -f "$data/norm/local_rows_e2x/manifest.json" || { echo DATA_MISSING; exit 1; }
echo PREP_OK \$(date -u)
exec env DOT_NO_CKPT_MAX=8 "$PY" -u scripts/node_dot_queue.py --base "$base" --rows "$data/norm/local_rows_e2x" --requests "$data/downstream/requests.json" --inspection "$receipt" --inspection-sha256 $rsha --jobs $jobs
SH
chmod +x "$out/start.sh"
bash -n "$out/start.sh"
tmux new-session -d -s dotl108b_20261201 -c "$src" "bash $out/start.sh > $out/supervisor.log 2>&1"
tmux set-option -w -t dotl108b_20261201 remain-on-exit on
echo LAUNCHED_TMUX dotl108b_20261201
sleep 60
tmux ls 2>/dev/null || true
cat "$out/start.sh" | head -8
tail -3 "$prep/wait.log" 2>/dev/null || true
for s in e2 e2x; do cat "$prep/$s/status.json" 2>/dev/null | tr -d '\n' | cut -c1-300; echo; done
tail -n 5 "$out/supervisor.log" 2>/dev/null | cut -c1-300
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
