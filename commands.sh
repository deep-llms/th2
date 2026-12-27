#1 +60+a
#th2-o35g-dot-pool-start-r19-20261227-a02
printf 'o35g: second pool start. The first daemon refused (inspection receipt taken while my carry16 jobs were on the GPUs: worker launcher not a python script). This starts a tmux helper that waits until only the eight native burn workers hold the GPUs (my carry16 / step-0 sessions done), takes a fresh read-only inspection receipt, starts the pool daemon in a new pool folder (the refused attempt left dot_pool_20261223/state behind), then resubmits the R19 DCLM runs (Cap2 + sphere T_in s5 / s6, Cap2 s6; 195,904 steps each); stops nothing itself\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
H=$O/dot_o35g_poolstart_a02_20261227
if [ -e "$H" ]; then echo HELPER_ALREADY_STARTED; tail -20 "$H/helper.log" 2>/dev/null; exit 0; fi
mkdir -p "$H"
repo=$(pwd)
cat > "$H/helper.sh" <<HELPER
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
repo=$repo
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
prep=$O/dot_rebuild_prep_20261227_o35g_a01
pooldir=$O/dot_pool_20261227
pool=\$pooldir/state
out=$O/dot_o35g_r19b_20261227
src=\$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
grep -q "REBUILD_EXIT 0" "\$prep/exit.txt" || { echo NO_REBUILD; exit 0; }
test ! -e /mnt/local/_gpu_guard/DISABLED || { echo GUARD_MARKER_PRESENT_REFUSING; cat /mnt/local/_gpu_guard/DISABLED; exit 0; }
# wait (up to 3 h) until my carry16 / step-0 tmux sessions are gone and exactly eight GPU processes remain (the burn)
for i in \$(seq 1 180); do
  mine=\$(tmux ls 2>/dev/null | grep -cE "^dot_r25|^dot_r26step0" || true)
  napps=\$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "\$mine" = 0 ] && [ "\$napps" = 8 ] && break
  sleep 60
done
echo "WAIT_DONE mine=\$mine apps=\$napps \$(date -u +%H:%M)"
[ "\$mine" = 0 ] && [ "\$napps" = 8 ] || { echo NOT_CLEAN_REFUSING; exit 0; }
sleep 30
ins=$O/dot_inspect_20261227_o35g_a02
mkdir -p "\$ins"
cd "\$repo"
"\$PY" scripts/node_gpu_inspect.py "\$ins/inspection-a02.json" || { echo INSPECT_FAILED; exit 0; }
receipt=\$ins/inspection-a02.json
rsha=\$(sha256sum "\$receipt" | cut -c1-64)
echo "RECEIPT \$rsha"
mkdir -p "\$pooldir/src/docs/results/local_rows_20261126" "\$pooldir/src/tests"
cp -r efficient_llm scripts eval resources run_experiments.py "\$pooldir/src/"
cp docs/results/local_rows_20261126/manifest.json "\$pooldir/src/docs/results/local_rows_20261126/"
cp tests/test_node_gpu_pool.py "\$pooldir/src/tests/"
if "\$PY" -c "import pytest" 2>/dev/null; then
  (cd "\$pooldir/src" && CUDA_VISIBLE_DEVICES= timeout 300 "\$PY" -m pytest -q -p no:cacheprovider tests/test_node_gpu_pool.py > "\$pooldir/node_tests.log" 2>&1) && tail -n 2 "\$pooldir/node_tests.log" || { tail -n 30 "\$pooldir/node_tests.log"; echo POOL_TESTS_FAILED_ON_NODE; exit 0; }
else
  echo NO_PYTEST_ON_NODE
fi
tmux new-session -d -s dotpool_20261227 -c "\$pooldir/src" "\$PY -u scripts/node_gpu_pool.py daemon --pool \$pool --inspection \$receipt --inspection-sha256 \$rsha > \$pooldir/daemon.log 2>&1"
tmux set-option -w -t dotpool_20261227 remain-on-exit on
echo POOL_DAEMON_STARTED
sleep 60
"\$PY" "\$pooldir/src/scripts/node_gpu_pool.py" status --pool "\$pool" | tail -n 20 || true
tail -n 20 "\$pooldir/daemon.log" | cut -c1-300
mkdir -p "\$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "\$src/"
cp docs/results/local_rows_20261126/manifest.json "\$src/docs/results/local_rows_20261126/"
(cd "\$src" && "\$PY" -u scripts/node_gpu_pool.py submit --pool "\$pool" --base "\$out/run" --log "\$out/supervisor.log" --rows "\$data/norm/local_rows_e2x" --requests "\$data/downstream/requests.json" --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta "\$src/resources/downstream_math_20261216/downstream_3task_meta.npz" --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 --jobs "5:\${P}tr_cap2_sph_eqtx_2x" "6:\${P}tr_cap2_eqtx_2x" "6:\${P}tr_cap2_sph_eqtx_2x") && echo SUBMIT_OK || echo SUBMIT_FAILED
sleep 120
"\$PY" "\$pooldir/src/scripts/node_gpu_pool.py" status --pool "\$pool" | tail -n 30 || true
tail -n 10 "\$pooldir/daemon.log" | cut -c1-300
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
HELPER
tmux new-session -d -s o35g_poolstart_a02 "bash $H/helper.sh > $H/helper.log 2>&1"
sleep 3
tmux ls | grep -E "o35g_poolstart|dot_r25|dot_r26|dotpool"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | wc -l
