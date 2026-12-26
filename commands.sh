#1 +40+a
#th2-wbpa-dot-sph3read-20261226-p01
set -uo pipefail
printf 'READ-ONLY: chain12 three-seed results (sphere-only s5 / s6, base s6, D2 s6 with the past-cap hard freeze), DCLM progress of the pool jobs, pool status and GPU memory; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
cat $O/dot_sph3_20261226/log_a.txt $O/dot_sph3_20261226/log_b.txt 2>/dev/null
"$PY" - <<'PYEOF'
import json, os, glob, time
O = '/mnt/local/_outputs/deep-llms_th2'
runs = {'sphere_s5': f'{O}/dot_sph3_20261226/chain24_sphere_s5', 'sphere_s6': f'{O}/dot_sph3_20261226/chain24_sphere_s6',
        'base_s6': f'{O}/dot_sph3_20261226/chain24_dot_s6', 'D2_s6': f'{O}/dot_sph3_20261226/chain24_cac4_s6'}
def view(tag, res, Rs=('4', '6', '8', '12', '16', '32')):
    m, p = res['measurement'], res.get('measurement_in4', {})
    out = []
    for R in Rs:
        if R not in m:
            continue
        H = sum(m[R][k] for k in ('9', '10', '11')) / 3
        mean = sum(m[R].values()) / len(m[R])
        k14 = sum(m[R][k] for k in ('1', '2', '3', '4')) / 4
        s = f'R{R} mean {100*mean:.1f} k1-4 {100*k14:.1f} H {100*H:.1f}'
        if R in p:
            pp = sum(p[R][k] for k in ('9', '10', '11')) / 3
            s += f' S {100*(4*H-pp)/3:.1f}'
        out.append(s)
    print(tag, ' | '.join(out))
for tag, d in runs.items():
    f = f'{d}/summary.json'
    if not os.path.exists(f):
        print(tag, 'NOT_DONE'); continue
    view(tag, json.load(open(f))['results'])
    pf = f'{d}/post/post_cap.json'
    if os.path.exists(pf):
        for cfg, r in json.load(open(pf)).items():
            if cfg != 'base':
                view(f'{tag}+{cfg}', r)
now = time.time()
for b in ('dot_wbpa_cap2_20261226', 'dot_wbpa_cap2cac_20261226', 'dot_wbpa_r11_20261226', 'dot_wbpa_m3s6_20261226',
          'dot_wbpa_dotgoc5_20261226', 'dot_wbpa_sphlm_20261226'):
    for pj in sorted(glob.glob(f'{O}/{b}/run/**/progress.json', recursive=True)):
        try:
            g = json.load(open(pj))
        except Exception as ex:
            print('PROGRESS', b, 'unreadable', ex); continue
        st, tot = g.get('step'), g.get('steps') or g.get('total_steps')
        el = g.get('elapsed') or g.get('elapsed_s')
        print('PROGRESS', pj.replace(O + '/', '')[-110:], 'step', st, '/', tot, 'elapsed', el, 'age_s', int(now - os.path.getmtime(pj)))
PYEOF
POOL=$O/dot_pool_20261223
"$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | sed -n '/"queue"/,/"notes"/p' | cut -c1-150
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
tmux ls 2>/dev/null | cut -c1-60
