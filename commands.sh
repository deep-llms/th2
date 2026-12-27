#1 +60+a
#th2-o35g-dot-r27read-20261227-a01
printf 'READ-ONLY (o35g): R27 ASOS vs replay control on carry28_linked (scripts/r27_analysis.py), and the DCLM direct runs state; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
B=$O/dot_r27asos_20261227
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
cat $B/log_s*.txt 2>/dev/null
for f in $B/*.log; do tail -c 400 $f | grep -q "Error\|Traceback" && { echo "ERR $f"; tail -5 $f | cut -c1-200; }; done
"$PY" -I scripts/r27_analysis.py $B 2>&1 | cut -c1-260
for d in $O/dot_o35g_r19c_20261227 $O/dot_o35g_sph1_20261227; do for f in $d/run/direct_*.json; do [ -s "$f" ] && "$PY" -c "import json,sys; r=json.load(open(sys.argv[1])); print(sys.argv[1].split('/')[-1], {k: v['rc'] for k, v in r['stages'].items()})" "$f"; done; tail -c 300 $d/run/logs/fit-*.log 2>/dev/null | grep -E "step|loss" | tail -3 | cut -c1-160; done
