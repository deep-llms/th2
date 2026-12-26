#1 +40+a
#th2-wbpa-dot-r19read-20261226-p01
printf 'READ-ONLY: depth NLL of finished Cap2-base fits (Chen-Cap2, Chen-at-T_in, and any other finished) against DOT-Cap2 s4; paired downstream (3-task mean with bootstrap 95%%, LAMBADA) of Cap2 + sphere and the Chen arms against DOT-Cap2 s4; pool status; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
"$PY" - <<'PYEOF'
import json, os, glob
import numpy as np
O = '/mnt/local/_outputs/deep-llms_th2'
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
base = f'{O}/dot_wbpa_cap2_20261226/run/s4/{P}tr_cap2_eqtx_2x'
arms = {'Cap2+sphere': f'{O}/dot_wbpa_sphlm_20261226/run/s4/{P}tr_cap2_sph_eqtx_2x',
        'Chen-Cap2': f'{O}/dot_wbpa_chencap2_20261226/run/s4/{P}tr_cap2_boall_eqtx_2x',
        'ChenTin-Cap2': f'{O}/dot_wbpa_botincap2_20261226/run/s4/{P}tr_cap2_botin_eqtx_2x',
        'Cap2+sph1': f'{O}/dot_wbpa_r18_20261226/run/s4/{P}tr_cap2_sph1_eqtx_2x',
        'Cap2+fixtau': f'{O}/dot_wbpa_r18_20261226/run/s4/{P}tr_cap2_cacfix_eqtx_2x'}
nb = json.load(open(f'{base}/summary.json'))['nll']
T3 = ('hellaswag', 'piqa', 'arc_easy')
rng = np.random.default_rng(7)
for tag, d in arms.items():
    f = f'{d}/summary.json'
    if not os.path.exists(f):
        print(tag, 'NOT_DONE'); continue
    s = json.load(open(f)); na = s['nll']
    ks = [k for k in ('r1', 'r2', 'r3', 'r4', 'r6', 'r8', 'r16', 'r32') if k in na and k in nb]
    print(tag, 'train_s', round(s.get('train_seconds') or 0), '| NLL', ' '.join(f'{k} {na[k]:.4f}' for k in ks))
    print('   minus Cap2', ' '.join(f'{k} {na[k] - nb[k]:+.4f}' for k in ks))
    for R in (1, 2, 4, 8, 32):
        fa, fb = f'{d}/downstream_items_r{R}.npz', f'{base}/downstream_items_r{R}.npz'
        if not (os.path.exists(fa) and os.path.exists(fb)):
            continue
        a, b = np.load(fa), np.load(fb)
        diffs = [a[f'{t}_correct'].astype(float) - b[f'{t}_correct'].astype(float) for t in T3]
        m = np.mean([x.mean() for x in diffs])
        bm = [np.mean([x[rng.integers(0, len(x), len(x))].mean() for x in diffs]) for _ in range(2000)]
        dl = a['lambada_openai_correct'].astype(float) - b['lambada_openai_correct'].astype(float)
        print(f'   DS r{R}: 3-task {100*m:+.2f} [{100*np.quantile(bm,.025):+.2f}, {100*np.quantile(bm,.975):+.2f}]  LAMBADA {100*dl.mean():+.2f}')
PYEOF
"$PY" $O/dot_pool_20261223/src/scripts/node_gpu_pool.py status --pool $O/dot_pool_20261223/state 2>/dev/null | sed -n '/"queue"/,/"notes"/p' | sed 's/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_//g' | cut -c1-140
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
