#1 +60+a
#th2-wbpa-dot-d2ds-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 DOT_NO_CKPT_MAX=8
printf 'Council R17 (agreed): evaluation only - D2-Cap2 s4 downstream (HellaSwag, PIQA, ARC-Easy, LAMBADA) rescored at test tau 1 at R2 / R3 / R4 / R8 / R32 (files tagged _ev-cac_tau-1; R2 must match the earlier items), plus DOT-Cap2 s4 NLL at R4; prints the D2 tau 1 + hard freeze NLL; only on free GPUs the pool does not need; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
echo '=== D2 tau1 + freeze'; grep -v Warning $O/dot_d2tau1hf_20261226/log_d2_s4.txt 2>/dev/null | tail -n 14
eout=$O/dot_d2ds_20261226
if [ -e "$eout" ]; then echo D2DS_ALREADY_STARTED; exit 0; fi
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
gpus=$(pool_free_gpus | tr ' ' '\n' | sed '/^$/d' | tail -n +$((qlen + 1)) | head -n 1 | tr '\n' ' ')
set -- $gpus
[ $# -ge 1 ] && [ "$qlen" -lt 99 ] || { echo "NO_IDLE_GPU ($gpus, queue $qlen)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 0; }
g=$1; echo "D2 downstream at tau 1 on GPU $g"
mkdir -p "$eout/src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$eout/src/"
cp docs/results/local_rows_20261126/manifest.json "$eout/src/docs/results/local_rows_20261126/"
grep -q "cac_tau" "$eout/src/efficient_llm/warm_order/dot_recurrent.py" || { echo OLD_SRC; exit 0; }
base=$O/dot_wbpa_cap2cac_20261226/run; arm=${P}tr_cap2_cac_eqtx_2x
job="cd $eout/src;"
for R in 2 8 32 4 3; do
  job="$job CUDA_VISIBLE_DEVICES=$g $PY -u scripts/node_depth_items.py node-score --base $base --seed 4 --arm $arm --requests $data/downstream/requests.json --meta $eout/src/resources/downstream_math_20261216/downstream_3task_meta.npz --steps $R --cfg ev:cac_tau=1 > $eout/log_ds_r$R.txt 2>&1; echo END_DS_R$R \$(date -u +%H:%M);"
done
job="$job CUDA_VISIBLE_DEVICES=$g $PY -u -m scripts.lm_post_cap_eval --rows $data/norm/local_rows_e2x --run $O/dot_wbpa_cap2_20261226/run/s4/${P}tr_cap2_eqtx_2x --arm ${P}tr_cap2_eqtx_2x --seed 4 --cap 2 --configs base --depths 4 --device cuda --output $eout/cap2_r4 > $eout/log_cap2_r4.txt 2>&1; echo END_CAP2_R4;"
tmux new-session -d -s dot_d2ds "bash -c '$job' > $eout/log.txt 2>&1"
sleep 10; tmux ls | grep -E "dot_d2ds"
