#1 +40+a
#th2-wbpa-dot-sphhf-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 DOT_NO_CKPT_MAX=8
printf 'Evaluation only, in tmux on one free GPU the pool does not need: DOT-Cap2 + sphere s4 NLL with the past-cap hard freeze 0.1 (R3..R32), then D2-Cap2 s4 downstream at test tau 1 at R16; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
eout=$O/dot_sphhf_20261226
if [ -e "$eout" ]; then echo SPHHF_ALREADY_STARTED; exit 0; fi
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
[ -n "$g" ] && [ "$qlen" -lt 99 ] || { echo "NO_IDLE_GPU (queue $qlen)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 0; }
echo "eval on GPU $g"
mkdir -p "$eout/src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$eout/src/"
cp docs/results/local_rows_20261126/manifest.json "$eout/src/docs/results/local_rows_20261126/"
job="cd $eout/src; CUDA_VISIBLE_DEVICES=$g $PY -u -m scripts.lm_post_cap_eval --rows $data/norm/local_rows_e2x --run $O/dot_wbpa_sphlm_20261226/run/s4/${P}tr_cap2_sph_eqtx_2x --arm ${P}tr_cap2_sph_eqtx_2x --seed 4 --cap 2 --configs hfzm0.1 --depths 3 4 8 16 32 --device cuda --output $eout/sph_s4 > $eout/log_sph.txt 2>&1; echo END_SPH;"
job="$job CUDA_VISIBLE_DEVICES=$g $PY -u scripts/node_depth_items.py node-score --base $O/dot_wbpa_cap2cac_20261226/run --seed 4 --arm ${P}tr_cap2_cac_eqtx_2x --requests $data/downstream/requests.json --meta $eout/src/resources/downstream_math_20261216/downstream_3task_meta.npz --steps 16 --cfg ev:cac_tau=1 > $eout/log_ds16.txt 2>&1; echo END_DS16;"
tmux new-session -d -s dot_sphhf "bash -c '$job' > $eout/log.txt 2>&1"
sleep 5; tmux ls | grep dot_sphhf
