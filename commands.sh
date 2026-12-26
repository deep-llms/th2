#1 +40+a
#th2-wbpa-dot-l21diag-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'Reads the DCLM eval-only controls (Cap2 hard freeze, D2 fixed test tau); runs the council R16 radius-versus-direction cell (L21) of the re-entry diagnostic on r2fix s4 and DOT-Cap2 s4 (evaluation only) on the GPU of our own chain12 worker (never a pool GPU); stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
echo '=== LM eval-only'; for f in $O/dot_lmeval14_20261226/log_*.txt; do echo "-- $f"; grep -v Warning $f | tail -n 30; done
eout=$O/dot_l21diag_20261226
if [ -e "$eout" ]; then echo L21_ALREADY_STARTED; exit 0; fi
g=$(tmux ls 2>/dev/null | grep -o 'dot_r16c_[0-9]' | head -n 1 | cut -d_ -f3)
[ -n "$g" ] || { echo NO_OWN_WORKER_GPU; exit 0; }
"$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | "$PY" -c "import json,sys
d=json.JSONDecoder().raw_decode(sys.stdin.read().lstrip())[0]; r=d.get('running', {})
sys.exit(1 if '$g' in r else 0)" || { echo "GPU $g IS A POOL GPU"; exit 0; }
echo "L21 diag on GPU $g (with our chain12 worker)"
mkdir -p "$eout/src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$eout/src/"
cp docs/results/local_rows_20261126/manifest.json "$eout/src/docs/results/local_rows_20261126/"
grep -q SWAP_L21 "$eout/src/scripts/lm_reentry_diag.py" || { echo OLD_DIAG; exit 0; }
job=""
for spec in "r2fix_s4 $O/dot_wbpa_l250_20261217/run/s4/${P}r2fix_eqw2 ${P}r2fix_eqw2" "cap2_s4 $O/dot_wbpa_cap2_20261226/run/s4/${P}tr_cap2_eqtx_2x ${P}tr_cap2_eqtx_2x"; do
  set -- $spec
  job="$job CUDA_VISIBLE_DEVICES=$g $PY -u -m scripts.lm_reentry_diag --rows $data/norm/local_rows_e2x --run $2 --arm $3 --seed 4 --cap 2 --device cuda --output $eout/$1 > $eout/log_$1.txt 2>&1; echo END_L21 \$(date -u +%H:%M) $1;"
done
tmux new-session -d -s dot_l21diag "cd $eout/src && bash -c '$job' > $eout/log.txt 2>&1"
sleep 10; tmux ls | grep -E "dot_l21diag|dot_r16c"
