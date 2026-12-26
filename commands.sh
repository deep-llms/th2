#1 +60+a
#th2-wbpa-dot-r18-20261226-a01
(set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'First (evaluation only, foreground, a few minutes): DOT-Cap2 s5 NLL at R3 / R4 plain and with the past-cap hard freeze 0.1 (R17 reading rule for D2 s5), on one free GPU before the submission\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
qlen=$("$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | "$PY" -c "import json,sys
try:
    print(len(json.JSONDecoder().raw_decode(sys.stdin.read().lstrip())[0].get('queue', [])))
except Exception:
    print(99)" || echo 99)
# idle GPUs for out-of-pool jobs: < 1 GB used AND not in the pool's "running" map (a pool job between its fit and its
# downstream stages shows < 1 GB); prints a space-separated list
pool_free_gpus() {
  local busy
  busy=$("$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | "$PY" -c "import json,sys
try:
    d = json.JSONDecoder().raw_decode(sys.stdin.read().lstrip())[0]; print(' '.join(str(k) for k in d.get('running', {})))
except Exception:
    print('ALL')" || echo ALL)
  [ "$busy" = ALL ] && return 0
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v busy=" $busy " '$2 < 1024 && index(busy, " " $1 " ") == 0 {print $1}' | tr '\n' ' '
}
g=$(pool_free_gpus | tr ' ' '\n' | sed '/^$/d' | tail -n +$((qlen + 1)) | head -n 1)
eout=$O/dot_cap2s5hf_20261226
if [ -n "$g" ] && [ "$qlen" -lt 99 ] && [ ! -e "$eout" ]; then
  mkdir -p "$eout/src/docs/results/local_rows_20261126"
  cp -r efficient_llm scripts eval resources run_experiments.py "$eout/src/"
  cp docs/results/local_rows_20261126/manifest.json "$eout/src/docs/results/local_rows_20261126/"
  (cd "$eout/src" && CUDA_VISIBLE_DEVICES=$g timeout 1200 "$PY" -u -m scripts.lm_post_cap_eval --rows $data/norm/local_rows_e2x --run $O/dot_wbpa_r11_20261226/run/s5/${P}tr_cap2_eqtx_2x --arm ${P}tr_cap2_eqtx_2x --seed 5 --cap 2 --configs base hfzm0.1 --depths 3 4 8 16 32 --device cuda --output $eout/cap2_s5 > $eout/log.txt 2>&1)
  echo "Cap2 s5 eval on GPU $g:"; grep -v Warning $eout/log.txt | grep -E "NLL|DONE|Error"
else
  echo "Cap2 s5 eval skipped (free '$g', queue $qlen)"
fi
)
(set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'Council R18 (agreed by all three): SUBMIT E3 + pass-1-only prelude normalisation s4 (139,712 steps), DOT-Cap2 with a fixed training tau 0.675 s4 and DOT-Cap2 + pass-1 normalisation s4 (195,904 steps each); stops nothing\n'
date -u
hostname
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
pooldir=$O/dot_pool_20261223
pool=$pooldir/state
out=$O/dot_wbpa_r18_20261226
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then echo BATCH_ALREADY_SUBMITTED; "$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | tail -n 25; exit 0; fi
test -x "$PY"
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
(cd "$src" && "$PY" -u scripts/node_gpu_pool.py submit --pool "$pool" --base "$out/run" --log "$out/supervisor.log" --rows "$data/norm/local_rows_e2x" --requests "$data/downstream/requests.json" --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta "$src/resources/downstream_math_20261216/downstream_3task_meta.npz" --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 --jobs "4:${P}tr_m4b2_sph1_eqtx_2x" "4:${P}tr_cap2_cacfix_eqtx_2x" "4:${P}tr_cap2_sph1_eqtx_2x") || echo SUBMIT_FAILED
sleep 30
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | head -n 30 | cut -c1-200 || true
tail -n 6 "$pooldir/daemon.log" | cut -c1-250
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

)
