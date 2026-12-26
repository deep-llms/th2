#1 +50+a
#th2-wbpa-dot-chencap2-20261226-a01
(
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'Council R15 (Codex and Gemini both chose it): SUBMIT the closest prior baseline on the DOT-Cap2 base - Chen et al. 2609.19107 whole boundary design (pass 1 reads e, Norm(s) + 1.0 e between passes and before the coda, no T_in / T_out), s4, 195,904 steps; stops nothing\n'
date -u
hostname
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
pooldir=$O/dot_pool_20261223
pool=$pooldir/state
out=$O/dot_wbpa_chencap2_20261226
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then echo BATCH_ALREADY_SUBMITTED; "$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | tail -n 25; exit 0; fi
test -x "$PY"
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
(cd "$src" && "$PY" -u scripts/node_gpu_pool.py submit --pool "$pool" --base "$out/run" --log "$out/supervisor.log" --rows "$data/norm/local_rows_e2x" --requests "$data/downstream/requests.json" --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta "$src/resources/downstream_math_20261216/downstream_3task_meta.npz" --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 --jobs "4:${P}tr_cap2_boall_eqtx_2x") || echo SUBMIT_FAILED
sleep 30
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | head -n 30 | cut -c1-200 || true
tail -n 6 "$pooldir/daemon.log" | cut -c1-250
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
)
echo "=== waiting 120 s for the pool to place the Chen job"; sleep 120
(
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'Evaluation only on finished DCLM checkpoints (agreed controls, R09 / R13): DOT-Cap2 s4 with the past-cap hard freeze (2510.14961) and D2-Cap2 s4 at fixed test tau 1 / 0.5 / 0.707; only on idle GPUs with an empty pool queue; prints new summaries; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
for f in $O/dot_wbpa_r11_20261226/run/s*/*/summary.json $O/dot_wbpa_dotgoc5_20261226/run/s*/*/summary.json; do test -f $f && "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print('SUMMARY', sys.argv[1].split('/run/')[1][-60:], 'train_s', round(d['train_seconds']), ' '.join(f'{k} {v:.4f}' for k, v in sorted(d['nll'].items(), key=lambda kv: (len(kv[0]), kv[0]))))" $f; done
eout=$O/dot_lmeval14_20261226
if [ -e "$eout" ]; then echo LMEVAL14_ALREADY_STARTED; exit 0; fi
qlen=1; "$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | grep -q '"queue": \[\]' && qlen=0
gpus=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1024 {print $1}' | head -n 2 | tr '\n' ' ')
set -- $gpus
[ $# -ge 1 ] && [ "$qlen" = "0" ] || { echo "NO_IDLE_GPU ($gpus, queue $qlen)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 0; }
ga=$1; gb=${2:-$1}; echo "Cap2 hard freeze on GPU $ga, D2 tau controls on GPU $gb"
mkdir -p "$eout/src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$eout/src/"
cp docs/results/local_rows_20261126/manifest.json "$eout/src/docs/results/local_rows_20261126/"
grep -q "cfg.startswith('tau')" "$eout/src/scripts/lm_post_cap_eval.py" || { echo OLD_LMEVAL; exit 0; }
c2=$O/dot_wbpa_cap2_20261226/run/s4/${P}tr_cap2_eqtx_2x; d2=$O/dot_wbpa_cap2cac_20261226/run/s4/${P}tr_cap2_cac_eqtx_2x
tmux new-session -d -s dot_lmeval14_a "cd $eout/src && CUDA_VISIBLE_DEVICES=$ga $PY -u -m scripts.lm_post_cap_eval --rows $data/norm/local_rows_e2x --run $c2 --arm ${P}tr_cap2_eqtx_2x --seed 4 --cap 2 --configs hfzm0.1 hfzm0.15 hfzm0.05 --depths 3 4 6 8 16 32 --device cuda --output $eout/cap2_s4 > $eout/log_cap2_s4.txt 2>&1"
tmux new-session -d -s dot_lmeval14_b "cd $eout/src && CUDA_VISIBLE_DEVICES=$gb $PY -u -m scripts.lm_post_cap_eval --rows $data/norm/local_rows_e2x --run $d2 --arm ${P}tr_cap2_cac_eqtx_2x --seed 4 --cap 2 --configs tau1 tau0.5 tau0.707 --depths 2 3 4 6 8 16 32 --device cuda --output $eout/d2_s4 > $eout/log_d2_s4.txt 2>&1"
sleep 10; tmux ls | grep dot_lmeval14
)
