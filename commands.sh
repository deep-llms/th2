#1 +40+a
#th2-wbpa-dot-sphread-20261226-p01
printf 'READ-ONLY: depth NLL of the finished sphere-T_in fits (Cap2 + sphere s4, E3 + sphere s4) next to their same-seed bases, with the R09 (Cap2) and R07 (E3) rule numbers; downstream stages so far; pool status; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
"$PY" - <<'PYEOF'
import json, os, glob
O = '/mnt/local/_outputs/deep-llms_th2'
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
def nll(d):
    f = f'{d}/summary.json'
    if not os.path.exists(f):
        return None
    s = json.load(open(f)); return s['nll'], s.get('train_seconds'), s.get('step')
e3 = sorted(glob.glob(f'{O}/dot_wbpa_*/run/s4/{P}tr_m4b2_eqtx_2x'))
pairs = [('Cap2+sphere', f'{O}/dot_wbpa_sphlm_20261226/run/s4/{P}tr_cap2_sph_eqtx_2x', 'Cap2', f'{O}/dot_wbpa_cap2_20261226/run/s4/{P}tr_cap2_eqtx_2x'),
         ('E3+sphere', f'{O}/dot_wbpa_sphlm_20261226/run/s4/{P}tr_m4b2_sph_eqtx_2x', 'E3', e3[0] if e3 else '')]
for ta, a, tb, b in pairs:
    ra, rb = nll(a), nll(b)
    if ra is None:
        print(ta, 'NOT_DONE'); continue
    na, sa, ka = ra
    print(ta, 'train_s', round(sa or 0), 'step', ka, ' '.join(f'{k} {v:.4f}' for k, v in sorted(na.items(), key=lambda kv: (len(kv[0]), kv[0]))))
    if rb is None:
        print('  base', tb, 'missing'); continue
    nb = rb[0]
    common = [k for k in ('r1', 'r2', 'r3', 'r4', 'r6', 'r8', 'r16', 'r32') if k in na and k in nb]
    print('  minus', tb, ' '.join(f'{k} {na[k] - nb[k]:+.4f}' for k in common))
    if ta.startswith('Cap2'):
        L = na
        print('  R09: L2-L4', round(L['r2'] - L.get('r4', float('nan')), 4) if 'r4' in L else 'n/a', 'L2-L8', round(L['r2'] - L['r8'], 4), 'L16-L8', round(L['r16'] - L['r8'], 4))
    else:
        ds = [k for k in ('r1', 'r2', 'r4', 'r8', 'r16', 'r32') if k in na and k in nb]
        mean = sum(na[k] - nb[k] for k in ds) / len(ds)
        print('  R07 architecture: mean diff over', ds, round(mean, 4), '| worst', round(max(na[k] - nb[k] for k in common), 4))
for d in glob.glob(f'{O}/dot_wbpa_sphlm_20261226/run/s4/*/downstream_summary_r*.json'):
    s = json.load(open(d)); print('DS', d.split('/')[-2].replace(P, ''), d.split('_')[-1], {t: round(100 * x['accuracy'], 2) for t, x in s['tasks'].items()})
PYEOF
"$PY" $O/dot_pool_20261223/src/scripts/node_gpu_pool.py status --pool $O/dot_pool_20261223/state 2>/dev/null | sed -n '/"queue"/,/"notes"/p' | sed 's/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_//g' | cut -c1-140
