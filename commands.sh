#1 +40+a
#th2-wbpa-dot-tokenread-20261226-p01
set -uo pipefail
printf 'READ-ONLY: per-token depth results (E3 s4, plain r32 s4), the D1 / D2 chain24 pilot progress and the pool status; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
c=$O/dot_chainpilot2_20261226
for t in e3 plain; do echo "=== token $t"; tail -n 4 $c/log_token_$t.txt 2>/dev/null | cut -c1-600; cat $c/token_$t/token_depth.json 2>/dev/null | tr -d ' \n' | cut -c1-3500; echo; done
echo '=== pilots'; cat $c/log_job_a.txt 2>/dev/null | grep -E "START|END" ; for a in chain24_apr chain24_cac4; do cat $c/cap4/$a/s4/progress.json 2>/dev/null; echo; done
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
POOL=$O/dot_pool_20261223
"$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | sed -n '/"queue"/,/"notes"/p' | cut -c1-170
