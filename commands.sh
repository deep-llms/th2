#1 +40+a
#th2-wbpa-dot-hfz12read-20261226-p01
set -uo pipefail
printf 'READ-ONLY: hard-freeze controls on chain12 (already computed), the S = (4H - in4) / 3 view of the chain12 post-cap results (k 9-11), chain12 D2 / cap-8 progress; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
grep -v Warning $O/dot_hfz_20261226/log_chain12.txt 2>/dev/null | grep -E "R(4|6|8|12|16|32) " | cut -c1-60
"$PY" - <<'PYEOF'
import json, os
O = '/mnt/local/_outputs/deep-llms_th2'
for f in (f'{O}/dot_postcap_20261226/chain12/post_cap.json', f'{O}/dot_sdclm_20261226/chain12/post_cap.json', f'{O}/dot_hfz_20261226/chain12/post_cap.json'):
    if not os.path.exists(f):
        continue
    r = json.load(open(f))
    for cfg, v in r.items():
        row = []
        for R in ('4', '8', '16', '32'):
            if R not in v['measurement']:
                continue
            H = sum(v['measurement'][R][k] for k in ('9', '10', '11')) / 3
            p = sum(v['measurement_in4'][R][k] for k in ('9', '10', '11')) / 3
            row.append(f'R{R} H {100*H:.1f} p {100*p:.1f} S {100*(4*H-p)/3:.1f}')
        print('S_VIEW', cfg, ' | '.join(row))
PYEOF
for t in cap4_cac cap8; do cat $O/dot_c12b_20261226/$t/s4/progress.json 2>/dev/null; echo; done
