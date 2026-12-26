#1 +40+a
#th2-wbpa-dot-d2s5read-20261226-p01
set -uo pipefail
printf 'READ-ONLY: H / in4 / S (k 9-11) and the mean of P1 (Async-DOT), D2 s5, base s5, fixed-tau D2 s4, with their past-cap hard-freeze evaluations; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
cat $O/dot_d2s5_20261226/log_a.txt $O/dot_d2s5_20261226/log_b.txt 2>/dev/null
"$PY" - <<'PYEOF'
import json, os
O = '/mnt/local/_outputs/deep-llms_th2'
runs = {'P1_async_s4': f'{O}/dot_p12_20261226/chain24_async/s4', 'D2_s5': f'{O}/dot_d2s5_20261226/chain24_cac4_s5',
        'base_s5': f'{O}/dot_d2s5_20261226/chain24_dot_s5', 'D2fix0.675_s4': f'{O}/dot_d2s5_20261226/chain24_cacfix4_s4'}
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
    s = json.load(open(f))
    view(tag, s['results'])
    if 'tau1' in s.get('controls', {}):
        view(tag + '_tau1', s['controls']['tau1'])
    pf = f'{d}/post/post_cap.json'
    if os.path.exists(pf):
        for cfg, r in json.load(open(pf)).items():
            if cfg != 'base':
                view(f'{tag}+{cfg}', r)
PYEOF
