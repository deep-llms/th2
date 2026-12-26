#1 +30+a
#th2-wbpa-dot-d2tau1hf-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'Evaluation only: D2-Cap2 s4 at test tau 1 together with the past-cap hard freeze (0.1 / 0.15), on the GPU of our own chain12 worker (never a pool GPU); prints the L21 diagnostic so far; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
echo '=== L21 diag so far'; cat $O/dot_l21diag_20261226/log.txt 2>/dev/null; for f in $O/dot_l21diag_20261226/log_*.txt; do echo "-- $f"; grep -E "NMATCH|SWAP_L21|TWO_BY_TWO|DONE|Error|error" $f | cut -c1-600; done
eout=$O/dot_d2tau1hf_20261226
if [ -e "$eout" ]; then echo D2T1_ALREADY_STARTED; exit 0; fi
g=$(tmux ls 2>/dev/null | grep -o 'dot_r16c_[0-9]' | tail -n 1 | cut -d_ -f3)
[ -n "$g" ] || { echo NO_OWN_WORKER_GPU; exit 0; }
"$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | "$PY" -c "import json,sys
d=json.JSONDecoder().raw_decode(sys.stdin.read().lstrip())[0]; r=d.get('running', {})
sys.exit(1 if '$g' in r else 0)" || { echo "GPU $g IS A POOL GPU"; exit 0; }
echo "D2 tau1 + freeze on GPU $g (with our chain12 worker)"
mkdir -p "$eout/src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$eout/src/"
cp docs/results/local_rows_20261126/manifest.json "$eout/src/docs/results/local_rows_20261126/"
grep -q "tau_part" "$eout/src/scripts/lm_post_cap_eval.py" || { echo OLD_LMEVAL; exit 0; }
d2=$O/dot_wbpa_cap2cac_20261226/run/s4/${P}tr_cap2_cac_eqtx_2x
tmux new-session -d -s dot_d2tau1hf "cd $eout/src && CUDA_VISIBLE_DEVICES=$g $PY -u -m scripts.lm_post_cap_eval --rows $data/norm/local_rows_e2x --run $d2 --arm ${P}tr_cap2_cac_eqtx_2x --seed 4 --cap 2 --configs tau1+hfzm0.1 tau1+hfzm0.15 --depths 3 4 6 8 16 32 --device cuda --output $eout/d2_s4 > $eout/log_d2_s4.txt 2>&1"
sleep 10; tmux ls | grep -E "dot_d2tau1hf|dot_r16c|dot_l21"
