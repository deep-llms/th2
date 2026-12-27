#1 +60+a
#th2-o35g-dot-r27curves-20261228-a01
printf 'READ-ONLY (o35g): R27 ASOS / replay training curves (loss, quick calibration read every 500 steps, mean ASOS weights of query 0) from summary.json; DCLM direct runs state; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
"$PY" -I scripts/r27_curves.py $O/dot_r27asos_20261227 2>&1 | cut -c1-200
for d in $O/dot_o35g_r19c_20261227 $O/dot_o35g_sph1_20261227; do for f in $d/run/direct_*.json; do [ -s "$f" ] && "$PY" -c "import json,sys; r=json.load(open(sys.argv[1])); print(sys.argv[1].split('/')[-1], {k: v['rc'] for k, v in r['stages'].items()})" "$f"; done; for f in $d/run/logs/fit-*.log; do echo "$f" | sed 's|.*/||'; tail -c 2000 "$f" | tr '\r' '\n' | grep -E "step|loss" | tail -1 | cut -c1-200; done; done
