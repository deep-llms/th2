#1 +40+a
#th2-o35g-dot-dclm-state-20261228-a01
printf 'READ-ONLY (o35g): state of the five DCLM direct runs (stages done, rc, the last fit lines); GPUs; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
tmux ls 2>&1 | grep -E "dot_r25dclm|dot_r25asos"
for d in $O/dot_o35g_r19c_20261227 $O/dot_o35g_sph1_20261227; do
  for f in $d/run/direct_*.json; do [ -s "$f" ] && "$PY" -c "import json,sys; r=json.load(open(sys.argv[1])); print(sys.argv[1].split('/')[-1][:90], {k: (v['rc'], v['seconds']) for k, v in r['stages'].items()}, 'ended' in r)" "$f"; done
  for f in $d/run/logs/fit-*.log; do echo "$(basename $f | cut -c1-60): $(tail -c 2000 $f | tr '\r' '\n' | grep -E 'step|loss|final|E2' | tail -1 | cut -c1-150)"; done
  ls $d/run/logs/ | sed 's/-s[56]-dotpair.*//' | sort | uniq -c
done
