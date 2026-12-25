#1 +60+a
#th2-wbpa-dot-fltread-20261226-p01
set -uo pipefail
printf 'READ-ONLY: the FLT gate probe numbers, the S / A fine-tune progress and the pool status (no process is touched)\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
"$PY" -I - <<'PYEOF'
import json
from pathlib import Path
f = Path('/mnt/local/_outputs/deep-llms_th2/dot_fltprobe_20261226/flt_s4/depthx_nll.json')
if f.exists():
    m = json.loads(f.read_text())['mean_nll']
    for k in sorted(m):
        print('NLL', k, round(m[k], 4))
else:
    print('NO_PROBE_JSON')
PYEOF
tail -n 3 $O/dot_fltprobe_20261226/log_s4.txt 2>/dev/null
grep -c FLTPROBE_PACKED $O/dot_fltprobe_20261226/log_job.txt 2>/dev/null
for d in $O/dot_wbpa_ftsa_20261226/run/s4/*; do [ -d "$d" ] || continue; printf '%s ' "${d##*/}"; "$PY" -c "import json,sys;p=json.load(open(sys.argv[1]));print('step',p.get('step'),'/',p.get('total'))" "$d/progress.json" 2>/dev/null || echo 'no progress'; done
POOL=$O/dot_pool_20261223
"$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | sed -n '/"queue"/,/"notes"/p' | cut -c1-160
tail -n 6 "$POOL/daemon.log" | cut -c1-200
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
