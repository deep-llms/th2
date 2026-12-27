#1 +300+a
#th2-o35g-dot-pool-start-r19-20261227-a01
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'New B200 (o35g): SHARED GPU POOL START, fresh node (node_dot_queue handoff: verified native burn workers only) + resubmit the R19 DCLM runs lost with the old node (DOT-Cap2 + sphere T_in s5 / s6, DOT-Cap2 s6; 195,904 steps each)\n'
date -u
hostname
repo=$(pwd)
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
prep=/mnt/local/_outputs/deep-llms_th2/dot_rebuild_prep_20261227_o35g_a01
receipt=/mnt/local/_outputs/deep-llms_th2/dot_inspect_20261227_o35g/inspection-a01.json
rsha=1393fdeae360d1c17de0ea55d4c8676548b89f02aa45cdd755819932e37c5f41
pooldir=/mnt/local/_outputs/deep-llms_th2/dot_pool_20261223
pool=$pooldir/state
out=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r19_20261227
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
src=$out/src
if [ -e "$out" ]; then echo BATCH_ALREADY_SUBMITTED; head -c 3000 "$pool/status.json" 2>/dev/null || true; exit 0; fi
grep -q "REBUILD_EXIT 0" "$prep/exit.txt"
test -s "$data/downstream/requests.json" && test -d "$data/norm/local_rows_e2x"
echo "$rsha  $receipt" | sha256sum -c -
test -x "$PY"
command -v tmux >/dev/null
test ! -e /mnt/local/_gpu_guard/DISABLED || { echo GUARD_MARKER_PRESENT_REFUSING; cat /mnt/local/_gpu_guard/DISABLED; exit 1; }
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader
if [ ! -e "$pooldir" ]; then
  mkdir -p "$pooldir/src/docs/results/local_rows_20261126" "$pooldir/src/tests"
  cp -r efficient_llm scripts eval resources run_experiments.py "$pooldir/src/"
  cp docs/results/local_rows_20261126/manifest.json "$pooldir/src/docs/results/local_rows_20261126/"
  cp tests/test_node_gpu_pool.py "$pooldir/src/tests/"
  (cd "$pooldir/src" && sha256sum scripts/node_gpu_pool.py scripts/node_dot_queue.py scripts/train_then_burn.py scripts/gpu_status.py scripts/gpu_process.py)
  if "$PY" -c "import pytest" 2>/dev/null; then
    if (cd "$pooldir/src" && CUDA_VISIBLE_DEVICES= timeout 300 "$PY" -m pytest -q -p no:cacheprovider tests/test_node_gpu_pool.py > "$pooldir/node_tests.log" 2>&1); then
      tail -n 2 "$pooldir/node_tests.log"
    else
      tail -n 40 "$pooldir/node_tests.log" | cut -c1-300; echo POOL_TESTS_FAILED_ON_NODE; exit 1
    fi
  else
    echo NO_PYTEST_ON_NODE
  fi
  tmux new-session -d -s dotpool_20261223 -c "$pooldir/src" "$PY -u scripts/node_gpu_pool.py daemon --pool $pool --inspection $receipt --inspection-sha256 $rsha > $pooldir/daemon.log 2>&1"
  tmux set-option -w -t dotpool_20261223 remain-on-exit on
  echo POOL_DAEMON_STARTED
  sleep 20
fi
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | tail -n 30 || true
cat "$pooldir/daemon.log" | tail -n 20 | cut -c1-300
mkdir -p "$src/docs/results/local_rows_20261126"
cd "$repo"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
(cd "$src" && "$PY" -u scripts/node_gpu_pool.py submit --pool "$pool" --base "$out/run" --log "$out/supervisor.log" --rows "$data/norm/local_rows_e2x" --requests "$data/downstream/requests.json" --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta "$src/resources/downstream_math_20261216/downstream_3task_meta.npz" --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 --jobs "5:${P}tr_cap2_sph_eqtx_2x" "6:${P}tr_cap2_eqtx_2x" "6:${P}tr_cap2_sph_eqtx_2x") || echo SUBMIT_FAILED
sleep 120
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | tail -n 40 || true
tail -n 20 "$pooldir/daemon.log" | cut -c1-300
cat "$out/supervisor.log" 2>/dev/null | tail -n 10
tmux ls
ls -la /mnt/local/_gpu_guard/
cat /mnt/local/_gpu_guard/DISABLED 2>/dev/null; echo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
