#1 +240+a
#th2-wbpa-dot-l269-cancel-l269b-submit-20261222-a01
set -uo pipefail
printf 'PART 1: cancel the not-yet-started L269 jobs (its q50_r1t arm is redundant); signals no process\n'
date -u
o9=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l269_20261222
if python3 -c "import json,sys;j=json.load(open(sys.argv[1]));print('pending',len(j['pending']),'running',j['running']);sys.exit(0 if not j['running'] else 3)" "$o9/run/jobs.json"; then
  test -d "$o9/src" && mv "$o9/src" "$o9/src.cancelled_20261222" && printf 'L269 cancelled on 22 Dec (q50_r1t redundant with L267 fx1r / L269b fx1ri); fx1ri and q50_bud resubmitted as L269b\n' > "$o9/CANCELLED.txt"
  ls -la "$o9"
else
  echo NOT_CANCELLED_A_JOB_ALREADY_RUNS
  exit 0
fi
printf 'PART 2: submit L269b\n'
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf "SUBMIT L269b TO THE SHARED GPU POOL (stops nothing)\n"
date -u
hostname
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
pooldir=/mnt/local/_outputs/deep-llms_th2/dot_pool_20261221
pool=$pooldir/state
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l269b_20261222
src=$out/src
if [ -e "$out" ]; then echo BATCH_ALREADY_SUBMITTED; "$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | tail -n 25; exit 0; fi
test -x "$PY"
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | tail -n 1
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
jobs="4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_r32_fx1ri 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_q50_bud 5:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_r32_fx1ri 5:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_q50_bud"
(cd "$src" && "$PY" -u scripts/node_gpu_pool.py submit --pool "$pool" --base "$out/run" --log "$out/supervisor.log" --rows "$data/norm/local_rows_e2x" --requests "$data/downstream/requests.json" --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta "$src/resources/downstream_math_20261216/downstream_3task_meta.npz" --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 --jobs $jobs)
sleep 45
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | head -n 40 | cut -c1-200
tail -n 8 "$pooldir/daemon.log" | cut -c1-250
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
