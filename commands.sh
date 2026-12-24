#1 +60+a
#th2-wbpa-dot-scm-20261225-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'SCM (agreed by Codex / Gemini / Claude): (1) SUBMIT one training job to the shared GPU pool (stops nothing); (2) step 0 = evaluation-only probe of the finished plain r32 2x seed-4 fit on a GPU that already runs a pool job (no training, never signals a process)\n'
date -u
hostname
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
pooldir=$O/dot_pool_20261223
pool=$pooldir/state
out=$O/dot_wbpa_scm_20261225
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then echo BATCH_ALREADY_SUBMITTED; "$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | tail -n 25; tail -n 30 "$out"/step0/log_*.txt 2>/dev/null; exit 0; fi
test -x "$PY"
mkdir -p "$src/docs/results/local_rows_20261126" "$out/step0"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
# (1) the training job: plain r32 2x + SCM, seed 4, the same steps as plain r32 2x
(cd "$src" && "$PY" -u scripts/node_gpu_pool.py submit --pool "$pool" --base "$out/run" --log "$out/supervisor.log" --rows "$data/norm/local_rows_e2x" --requests "$data/downstream/requests.json" --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta "$src/resources/downstream_math_20261216/downstream_3task_meta.npz" --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 --jobs "4:${P}tr_r32b8_scm_2x") || echo SUBMIT_FAILED
# (2) step 0 on the plain r32 2x seed-4 checkpoint (L284)
run=$O/dot_wbpa_l284_20261224/run/s4/${P}tr_r32b8_eqw2_2x
test -f "$run/terminal.pt" && echo "found plain 2x s4" || { echo MISSING_PLAIN; exit 0; }
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
# a GPU that already holds a pool job (memory used > 1 GiB) with the most free memory (>= 40 GiB): the pool never
# assigns a new job to it, and the probe (batch 4, inference) needs a few GiB
gpu=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '$2 > 1024 && ($3 - $2) >= 40960 {print $3 - $2, $1}' | sort -n -r | head -n 1 | awk '{print $2}')
test -n "$gpu" || { echo NO_GPU_WITH_ROOM; exit 0; }
echo "step0 on GPU $gpu"
cat > "$out/step0/job.sh" <<JOB
cd "$src"
CUDA_VISIBLE_DEVICES=$gpu "$PY" -u scripts/node_scm_probe.py --rows "$data/norm/local_rows_e2x" --run "$run" --arm ${P}tr_r32b8_eqw2_2x --seed 4 --mode record --depth 32 --device cuda --output "$out/step0/rec" > "$out/step0/log_record.txt" 2>&1
CUDA_VISIBLE_DEVICES=$gpu "$PY" -u scripts/node_scm_probe.py --rows "$data/norm/local_rows_e2x" --run "$run" --arm ${P}tr_r32b8_eqw2_2x --seed 4 --mode nll --configs g0 g0.25 g0.5 g1 g0.5:noconf g0.5:abs g0.5:aitken --steps 4 8 32 --device cuda --output "$out/step0/nll" > "$out/step0/log_nll.txt" 2>&1
cd "$out/step0" && tar -czf scm_step0_pack_a01.tar.gz rec nll log_record.txt log_nll.txt && sha256sum scm_step0_pack_a01.tar.gz > scm_step0_pack_a01.sha256 && echo STEP0_PACKED
JOB
tmux new-session -d -s scm_step0 "bash $out/step0/job.sh > $out/step0/log_job.txt 2>&1"
for i in $(seq 1 80); do
  grep -q STEP0_PACKED "$out/step0/log_job.txt" 2>/dev/null && break
  grep -q -E 'Error|Traceback' "$out"/step0/log_*.txt 2>/dev/null && break
  sleep 30
done
cat "$out/step0/log_record.txt" 2>/dev/null | tail -n 40
cat "$out/step0/log_nll.txt" 2>/dev/null | tail -n 30
cat "$out/step0/log_job.txt" 2>/dev/null | tail -n 5
cat "$out/step0/scm_step0_pack_a01.sha256" 2>/dev/null
ls -la "$out/step0" 2>/dev/null
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | head -n 40 | cut -c1-200 || true
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
