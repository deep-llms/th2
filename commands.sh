#1 +240+a
#th2-wbpa-dot-d2c12-20261226-a01
set -uo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
printf 'EVALUATION ONLY: the chain12 D2 (CAC) checkpoint - H / in4 / S at k 9-11 with its own tau(R) schedule and the tau = 1 control (from its summary), then its post-cap evaluation with the past-cap hard freeze (0.1 / 0.15) on the GPU of the P1 pilot (light); stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
d2=$O/dot_c12b_20261226/cap4_cac/s4
"$PY" - <<'PYEOF'
import json
s = json.load(open('/mnt/local/_outputs/deep-llms_th2/dot_c12b_20261226/cap4_cac/s4/summary.json'))
def view(res, tag):
    m, p = res['measurement'], res.get('measurement_in4', {})
    for R in sorted(m, key=int):
        H = sum(m[R][k] for k in ('9', '10', '11')) / 3
        mean = sum(m[R].values()) / len(m[R])
        line = f'{tag} R{R} mean {100*mean:.1f} H {100*H:.1f}'
        if R in p:
            pp = sum(p[R][k] for k in ('9', '10', '11')) / 3
            line += f' p {100*pp:.1f} S {100*(4*H-pp)/3:.1f}'
        print(line)
view(s['results'], 'D2_sched')
if 'tau1' in s.get('controls', {}):
    view(s['controls']['tau1'], 'D2_tau1')
PYEOF
g=$(grep -o 'CUDA_VISIBLE_DEVICES=[0-9]*' $O/dot_p12_20261226/job_chain24_async.sh | head -n 1 | cut -d= -f2)
mkdir -p $O/dot_d2c12_20261226
cd $O/dot_p12_20261226/src && CUDA_VISIBLE_DEVICES=$g "$PY" -u -m scripts.chain_post_cap_eval --arm-name chain24_cac4 --run "$d2" --chain-len 12 --queries 8 --cap 4 --configs base hfzm0.1 hfzm0.15 hfzm0.05 --depths 4 6 8 12 16 32 --device cuda --output $O/dot_d2c12_20261226 2>&1 | grep -v Warning | grep -E "R(4|8|12|16|32) |DONE|Error|Traceback" | cut -c1-80
