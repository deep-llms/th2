#1 +20+a
#th2-wbpa-dot-grad-align-peek-20261224-a02
set -uo pipefail
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_grad_align_20261224
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
"$PY" -I - "$out" <<'PYX'
import json, sys
out = sys.argv[1]
for tag in ('plain', 'p1q1', 'p1q5'):
    try:
        d = json.load(open(f'{out}/{tag}_s4.json'))
    except Exception as e:
        print('MISSING', tag, e); continue
    for i, p in enumerate(d['pairs']):
        for g in ('all', 'loop', 'prelude', 'readout', 'embed'):
            v = p[g]
            print('ROW', tag, i, g, ' '.join(f'{k}={v[k]:.4g}' for k in (
                'cos_A1_A8', 'cos_A1_A32', 'cos_A8_A32', 'cos_A1_B1', 'cos_A1_B8', 'cos_A8_B8', 'frac_g1_removed_by_projection',
                'dL_A1_tilt', 'dL_A8_tilt', 'dL_A32_tilt', 'dgap_A_tilt', 'dL_B1_tilt', 'dL_B8_tilt', 'dL_B32_tilt', 'dgap_B_tilt',
                'dL_A1_proj', 'dL_B1_proj', 'dgap_B_proj')))
        print('LOSS', tag, i, json.dumps({k: round(x, 4) for k, x in p['loss'].items()}))
PYX
