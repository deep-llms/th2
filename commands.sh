#1 +40+a
#th2-wbpa-dot-health-20261226-h16
printf 'READ-ONLY hourly health: fresh progress.json of every running pool job, pool status, GPU memory; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
"$PY" - <<'PYEOF'
import json, glob, os, time
O = '/mnt/local/_outputs/deep-llms_th2'
now = time.time()
for b in ('dot_wbpa_sphlm_20261226', 'dot_wbpa_chencap2_20261226', 'dot_wbpa_botincap2_20261226', 'dot_wbpa_d2s5lm_20261226', 'dot_wbpa_r18_20261226'):
    for pj in sorted(glob.glob(f'{O}/{b}/run/**/progress.json', recursive=True)):
        try:
            g = json.load(open(pj))
        except Exception as ex:
            print('PROGRESS', b, 'unreadable', ex); continue
        print('PROGRESS', pj.split('/run/')[1].replace('dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_', '')[:44], 'step', g.get('step'), 'elapsed', round(g.get('elapsed') or 0), 'age_s', int(now - os.path.getmtime(pj)))
PYEOF
"$PY" $O/dot_pool_20261223/src/scripts/node_gpu_pool.py status --pool $O/dot_pool_20261223/state 2>/dev/null | sed -n '/"queue"/,/"notes"/p' | sed 's/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_//g' | cut -c1-140
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
