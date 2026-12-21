#1 +300+a
#th2-wbpa-dot-pool-start-l261s-20261221-a01
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'SHARED GPU POOL START (adopts the running L260 batch; stops nothing) + L261s SUBMIT\n'
date -u
hostname
repo=$(pwd)
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
prep=/mnt/local/_outputs/deep-llms_th2/dot_rebuild_prep_20261217_wbpa_a01
receipt=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l258_20261220/inspection-a01.json
rsha=995a036c652e714eeb6bc9eb974d746b983489dd35945aac923f21d5335a2e85
legacy=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l260_20261221/run
pooldir=/mnt/local/_outputs/deep-llms_th2/dot_pool_20261221
pool=$pooldir/state
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l261s_20261222
src=$out/src
if [ -e "$out" ]; then echo BATCH_ALREADY_SUBMITTED; head -c 3000 "$pool/status.json" 2>/dev/null || true; exit 0; fi
grep -q "REBUILD_EXIT 0" "$prep/exit.txt"
test -s "$data/downstream/requests.json" && test -d "$data/norm/local_rows_e2x"
echo "$rsha  $receipt" | sha256sum -c -
test -x "$PY"
command -v tmux >/dev/null
python3 -c "import json,sys;j=json.load(open(sys.argv[1]));print('LEGACY_L260 pending',j['pending'],'running',sorted(j['running']))" "$legacy/jobs.json"
cat /mnt/local/_gpu_guard/DISABLED; echo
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
  tmux new-session -d -s dotpool_20261221 -c "$pooldir/src" "$PY -u scripts/node_gpu_pool.py daemon --pool $pool --inspection $receipt --inspection-sha256 $rsha --adopt $legacy > $pooldir/daemon.log 2>&1"
  tmux set-option -w -t dotpool_20261221 remain-on-exit on
  echo POOL_DAEMON_STARTED
  sleep 20
fi
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | tail -n 30
cat "$pooldir/daemon.log" | tail -n 20 | cut -c1-300
mkdir -p "$src/docs/results/local_rows_20261126"
cd "$repo"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
jobs="4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_eqw2 5:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_eqw2 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_r32 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_r32_p1q25 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_r32_p1q50 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_r32_fx1 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_loguni32 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_linuni32 5:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_r32 5:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_r32_p1q25 5:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_r32_p1q50 5:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_r32_fx1 5:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_loguni32 5:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_linuni32 6:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_loguni32 6:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_r32_fx1"
(cd "$src" && "$PY" -u scripts/node_gpu_pool.py submit --pool "$pool" --base "$out/run" --log "$out/supervisor.log" --rows "$data/norm/local_rows_e2x" --requests "$data/downstream/requests.json" --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta "$src/resources/downstream_math_20261216/downstream_3task_meta.npz" --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 --jobs $jobs)
sleep 120
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | tail -n 40
tail -n 20 "$pooldir/daemon.log" | cut -c1-300
cat "$out/supervisor.log" 2>/dev/null | tail -n 10
tmux ls
ls -la /mnt/local/_gpu_guard/
cat /mnt/local/_gpu_guard/DISABLED; echo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
