#1 +40+a
#th2-wbpa-dot-r14w-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'Idle GPUs join the R14 chain12 claim queue (only with an empty pool queue); the first one first runs the agreed R13 re-entry diagnostic (evaluation only) on DOT-Cap2 s4 and r2fix s4; prints the finished DCLM summaries; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
"$PY" - <<'PYEOF'
import json, glob
O = '/mnt/local/_outputs/deep-llms_th2'
for f in sorted(glob.glob(f'{O}/dot_wbpa_cap2*_20261226/run/s*/*/summary.json') + glob.glob(f'{O}/dot_wbpa_r11_20261226/run/s*/*/summary.json')
                + glob.glob(f'{O}/dot_wbpa_m3s6_20261226/run/s*/*/summary.json') + glob.glob(f'{O}/dot_wbpa_dotgoc5_20261226/run/s*/*/summary.json')):
    d = json.load(open(f)); n = d['nll']
    print('SUMMARY', f.split('/run/')[1].replace('dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_', '')[:60],
          'step', d.get('step'), 'train_s', round(d.get('train_seconds') or 0), ' '.join(f'{k} {v:.4f}' for k, v in sorted(n.items(), key=lambda kv: (len(kv[0]), kv[0]))))
PYEOF
wout=$O/dot_r14w_20261226
if [ -e "$wout" ]; then echo R14W_ALREADY_STARTED; exit 0; fi
test -f $O/dot_r14c_20261226/worker.sh || { echo NO_R14C_QUEUE; exit 0; }
qlen=1; "$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | grep -q '"queue": \[\]' && qlen=0
gpus=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1024 {print $1}' | tr '\n' ' ')
set -- $gpus
[ $# -ge 1 ] && [ "$qlen" = "0" ] || { echo "NO_IDLE_GPU ($gpus, queue $qlen)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 0; }
echo "joining GPU(s) $gpus; claimed so far: $(ls $O/dot_r14c_20261226/claim | wc -l) of $(wc -l < $O/dot_r14c_20261226/jobs.txt)"
mkdir -p "$wout/src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$wout/src/"
cp docs/results/local_rows_20261126/manifest.json "$wout/src/docs/results/local_rows_20261126/"
first=$1
diag=""
if test -f "$wout/src/scripts/lm_reentry_diag.py"; then
  for spec in "cap2_s4 $O/dot_wbpa_cap2_20261226/run/s4/${P}tr_cap2_eqtx_2x ${P}tr_cap2_eqtx_2x" "r2fix_s4 $O/dot_wbpa_l250_20261217/run/s4/${P}r2fix_eqw2 ${P}r2fix_eqw2"; do
    set -- $spec
    diag="$diag test -f $2/terminal.pt && (cd $wout/src && CUDA_VISIBLE_DEVICES=$first $PY -u -m scripts.lm_reentry_diag --rows $data/norm/local_rows_e2x --run $2 --arm $3 --seed 4 --cap 2 --device cuda --output $wout/$1 > $wout/log_diag_$1.txt 2>&1); echo END_DIAG $1;"
  done
fi
for g in $gpus; do
  if [ "$g" = "$first" ]; then
    tmux new-session -d -s dot_r14w_$g "bash -c '$diag bash $O/dot_r14c_20261226/worker.sh $g' > $wout/log_$g.txt 2>&1"
  else
    tmux new-session -d -s dot_r14w_$g "bash $O/dot_r14c_20261226/worker.sh $g > $wout/log_$g.txt 2>&1"
  fi
done
sleep 10; tmux ls | grep -E "dot_r14w|dot_r14c"
