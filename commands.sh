#1 +30+a
#th2-wbpa-dot-r17read-20261226-p01
set -uo pipefail
printf 'READ-ONLY: D2-Cap2 s4 downstream at test tau 1 against DOT-Cap2 s4 (paired by item, bootstrap 95%% per task and for the 3-task mean), chain12 R16 confirmation results, pool status; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
POOL=$O/dot_pool_20261223
cat $O/dot_d2ds_20261226/log.txt 2>/dev/null; grep -h "DEPTH_ITEMS" $O/dot_d2ds_20261226/log_ds_r*.txt 2>/dev/null | cut -c1-300; grep -v Warning $O/dot_d2ds_20261226/log_cap2_r4.txt 2>/dev/null | grep NLL
"$PY" - <<'PYEOF'
import json, os, glob
import numpy as np
O = '/mnt/local/_outputs/deep-llms_th2'
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
d2 = f'{O}/dot_wbpa_cap2cac_20261226/run/s4/{P}tr_cap2_cac_eqtx_2x'
c2 = f'{O}/dot_wbpa_cap2_20261226/run/s4/{P}tr_cap2_eqtx_2x'
T3 = ('hellaswag', 'piqa', 'arc_easy')
rng = np.random.default_rng(7)
def load(f):
    return np.load(f) if os.path.exists(f) else None
for R in (1, 2, 3, 4, 8, 16, 32):
    a = load(f'{d2}/downstream_items_r{R}_ev-cac_tau-1.npz') if R > 1 else load(f'{d2}/downstream_items_r1.npz')
    old = load(f'{d2}/downstream_items_r{R}.npz')
    b = load(f'{c2}/downstream_items_r{R}.npz')
    if a is None:
        print('R', R, 'D2 tau1 items missing'); continue
    if old is not None and R == 2:
        same = all(np.array_equal(a[f'{t}_correct'], old[f'{t}_correct']) for t in T3 + ('lambada_openai',))
        print('R2 tau1 vs the pool R2 items identical:', same)
    if b is None:
        print('R', R, 'D2 tau1', {t: round(100 * float(a[f'{t}_correct'].mean()), 2) for t in T3 + ('lambada_openai',)}, '| Cap2 items missing'); continue
    row, diffs = {}, []
    for t in T3 + ('lambada_openai',):
        ia, ib = a[f'{t}_id'], b[f'{t}_id']
        assert np.array_equal(ia, ib), t
        x, y = a[f'{t}_correct'].astype(float), b[f'{t}_correct'].astype(float)
        d = x - y
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        row[t] = f'{100*x.mean():.2f} vs {100*y.mean():.2f} ({100*d.mean():+.2f} [{100*np.quantile(boot,.025):+.2f}, {100*np.quantile(boot,.975):+.2f}])'
        if t in T3:
            diffs.append(d)
    m = np.mean([d.mean() for d in diffs])
    bm = [np.mean([d[rng.integers(0, len(d), len(d))].mean() for d in diffs]) for _ in range(2000)]
    print(f'R{R} 3-task mean diff (D2 tau1 - Cap2) {100*m:+.2f} [{100*np.quantile(bm,.025):+.2f}, {100*np.quantile(bm,.975):+.2f}] |', ' | '.join(f'{k} {v}' for k, v in row.items()))
def view(tag, res, Rs=('4', '6', '8', '12', '16', '32')):
    m, p = res['measurement'], res.get('measurement_in4', {})
    out = []
    for R in Rs:
        if R not in m:
            continue
        H = sum(m[R][k] for k in ('9', '10', '11')) / 3
        mean = sum(m[R].values()) / len(m[R])
        k14 = sum(m[R][k] for k in ('1', '2', '3', '4')) / 4
        s = f'R{R} TB {100*mean:.1f} k1-4 {100*k14:.1f} H {100*H:.1f}'
        if R in p:
            pp = sum(p[R][k] for k in ('9', '10', '11')) / 3
            s += f' S {100*(4*H-pp)/3:.1f}'
        out.append(s)
    print(tag, ' | '.join(out))
B = f'{O}/dot_r16c_20261226'
for d in sorted(glob.glob(f'{B}/chain24_*_s[0-9]')):
    tag = os.path.basename(d)
    if os.path.exists(f'{d}/summary.json'):
        view(tag, json.load(open(f'{d}/summary.json'))['results'])
    if os.path.exists(f'{d}/post/post_cap.json'):
        for cfg, r in json.load(open(f'{d}/post/post_cap.json')).items():
            if cfg != 'base':
                view(f'{tag}+{cfg}', r, ('4', '8', '16', '32'))
PYEOF
cat $O/dot_r16c_20261226/log_*.txt 2>/dev/null | grep -E "END|WORKER_DONE"
"$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | sed -n '/"queue"/,/"notes"/p' | sed 's/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_//g' | cut -c1-150
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
