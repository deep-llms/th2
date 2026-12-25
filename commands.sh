#1 +45+a
#th2-wbpa-dot-r11sub-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'Council R11 (agreed by Codex / Gemini / Claude): SUBMIT D1 (APR register) on the DOT-Cap2 base, DCLM s4, and the DOT-Cap2 base s5 (both 195,904 steps, R 1 / 2 only, backprop 2); then a waiter runs the chain8 Cap4 milestone (4 x 8 nodes, Muon, v2 scoring) on the chain-pilot GPU after the v2 pilots; stops nothing\n'
date -u
hostname
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
pooldir=$O/dot_pool_20261223
pool=$pooldir/state
out=$O/dot_wbpa_r11_20261226
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then echo BATCH_ALREADY_SUBMITTED; "$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | tail -n 25; exit 0; fi
test -x "$PY"
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
(cd "$src" && "$PY" -u scripts/node_gpu_pool.py submit --pool "$pool" --base "$out/run" --log "$out/supervisor.log" --rows "$data/norm/local_rows_e2x" --requests "$data/downstream/requests.json" --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta "$src/resources/downstream_math_20261216/downstream_3task_meta.npz" --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 --jobs "4:${P}tr_cap2_apr_eqtx_2x" "5:${P}tr_cap2_eqtx_2x") || echo SUBMIT_FAILED
sleep 30
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | head -n 30 | cut -c1-200 || true
tail -n 6 "$pooldir/daemon.log" | cut -c1-250
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
c2=$O/dot_chainv2_20261226
c8=$O/dot_chain8_20261226
g=$(grep -o 'CUDA_VISIBLE_DEVICES=[0-9]*' $O/dot_chainpilot2_20261226/job_a.sh 2>/dev/null | head -n 1 | cut -d= -f2)
if [ -n "$g" ] && [ ! -e "$c8" ]; then
  mkdir -p "$c8"
  cat > "$c8/job.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$src"
n=0; until grep -q "END chain24_cac4 cap4" $c2/log_job.txt 2>/dev/null; do n=\$((n+1)); [ \$n -gt 120 ] && { echo V2_WAIT_TIMEOUT; break; }; sleep 30; done
echo "START chain8 \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=$g "$PY" -u -m scripts.dot_chain_pilot --arm chain24_dot --seed 4 --r-train 2 4 --queries 8 --batch 512 --optim muon --chain-len 8 --depths 1 2 3 4 5 6 7 8 12 16 24 32 --device cuda --out "$c8/cap4/s4" > "$c8/log_cap4.txt" 2>&1
echo "END chain8 \$(date -u +%H:%M)"; grep -v Warning "$c8/log_cap4.txt" | tail -n 14
JOB
  tmux new-session -d -s dot_chain8 "bash $c8/job.sh > $c8/log_job.txt 2>&1"
  echo "chain8 waiter on GPU $g"
fi
grep -c "chain-len" "$src/scripts/dot_chain_pilot.py"
echo '=== v2 pilots'; grep -E "START|END" $c2/log_job.txt 2>/dev/null
