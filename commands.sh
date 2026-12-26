#1 +40+a
#th2-wbpa-dot-cqpread-20261226-p01
set -uo pipefail
printf 'READ-ONLY: CQP s4 summary and control probe, GPU memory, pool status; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
r=$O/dot_wbpa_fixhxcqp_20261225/run/s4/${P}tr_m4b2_cqp_eqtx_2x
"$PY" -c "import json,sys;s=json.load(open(sys.argv[1]));print('CQP_NLL',{k:round(v,4) for k,v in s['nll'].items()},'t',round(s.get('train_seconds',0)))" "$r/summary.json" 2>/dev/null
for k in 1 2 4 8 16 32; do "$PY" -c "import json,sys;t=json.load(open(sys.argv[1]))['tasks'];print('CQP_DOWN r$k',round(100*sum(t[x]['accuracy'] for x in ('hellaswag','piqa','arc_easy'))/3,2))" "$r/downstream_summary_r$k.json" 2>/dev/null; done
"$PY" -c "
import json,sys
m=json.load(open(sys.argv[1]))['mean_nll']
for k in sorted(m):
    if '_meas_' in k: print('CQP_PROBE', k, round(m[k],4))
" $O/dot_r7probe_20261226/tr_m4b2_cqp_eqtx_2x/depthx_nll.json 2>/dev/null
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
POOL=$O/dot_pool_20261223
"$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | sed -n '/"queue"/,/"notes"/p' | cut -c1-150
