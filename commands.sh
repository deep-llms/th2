#1 +240+a
#th2-wbpa-dot-l284c-submit-20261224-a01
set -uo pipefail
printf 'USER (24 Dec): focus on the original sct / tinc at 2x / 3x. PART 1: withdraw the 5 queued L284b seed-5 tilt jobs (pre-created fit logs -> START_FAILED; signals nothing). PART 2: submit L284c (3x plain / sct / tinc, seed 4).\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
for arm in tr_r32b8_p1q1_eqt_2x tr_r32b8_p1q5_eqt_2x tr_r32b8_p1q05_eqt_2x tr_r32b8_p1q1fz_eqt_2x tr_r32b8_p1q5fz_eqt_2x; do
  d=$O/dot_wbpa_l284b_20261224/run/logs; f=$d/fit-s5-$P$arm.log
  if [ ! -d "$O/dot_wbpa_l284b_20261224/run" ]; then echo "NO_BATCH l284b"; break; fi
  mkdir -p "$d"
  if [ -e "$f" ]; then echo "ALREADY_STARTED s5 $arm"
  else printf 'CANCELLED 24 Dec by the user (focus on sct / tinc at 2x / 3x). Pre-created so the pool records START_FAILED.\n' > "$f" && echo "WITHDRAWN s5 $arm"; fi
done
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'SUBMIT L284c (3x check plain / sct / tinc, seed 4) TO THE SHARED GPU POOL (stops nothing)\n'
date -u
hostname
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
pooldir=/mnt/local/_outputs/deep-llms_th2/dot_pool_20261223
pool=$pooldir/state
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l284c_20261224
src=$out/src
if [ -e "$out" ]; then echo BATCH_ALREADY_SUBMITTED; "$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | tail -n 25; exit 0; fi
test -x "$PY"
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | tail -n 1 || true
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
jobs="4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_r32b8_eqw2_3x 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_r32b8_sct_eqt_3x 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_r32b8_tinc_eqt_3x"
(cd "$src" && "$PY" -u scripts/node_gpu_pool.py submit --pool "$pool" --base "$out/run" --log "$out/supervisor.log" --rows "$data/norm/local_rows_e2x" --requests "$data/downstream/requests.json" --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta "$src/resources/downstream_math_20261216/downstream_3task_meta.npz" --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 --jobs $jobs)
sleep 45
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | head -n 40 | cut -c1-200 || true
tail -n 8 "$pooldir/daemon.log" | cut -c1-250
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
