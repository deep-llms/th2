#1 +60+a
#th2-o35g-dot-r26-read-20261227-a01
printf 'READ-ONLY (o35g): R25 seeds 4 / 5 / 6 with pair and quad (scripts/r25_analysis.py), the R26 step-0 forced-gate evaluations, the pool helper and pool status; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
B=$O/dot_r25_20261227; B6=$O/dot_r25s6_20261227; E=$O/dot_r26_step0_20261227
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
cat $B6/log_w*.txt 2>/dev/null | grep -E "END|WORKER_DONE" | cut -c1-100
cat $E/log_run.txt 2>/dev/null
"$PY" -I scripts/r25_analysis.py $B $B6 2>&1 | grep -vE "^   k1-2|^   k1-4|gate R8" | cut -c1-240
"$PY" - "$E" <<'PYEOF'
import json, glob, os, sys
E = sys.argv[1]
G = {'k9-12': (9, 10, 11, 12), 'k5-8': (5, 6, 7, 8)}
for f in sorted(glob.glob(f'{E}/*/post_eval.json')):
    r = json.load(open(f))['res']
    print('==', os.path.basename(os.path.dirname(f)))
    for cfg, v in r.items():
        m = v['measurement']
        def a(R, g, key):
            return 100 * sum((m[R][str(k)].get(key) or 0) for k in G[g]) / len(G[g])
        print('   %-8s pair k9-12 %s | quad k9-12 %s | k1-2 R1 %.1f' % (cfg,
              ' '.join('R%s %5.1f' % (R, a(R, 'k9-12', 'pair')) for R in ('2', '4', '8', '12', '16') if R in m),
              ' '.join('R%s %5.1f' % (R, a(R, 'k9-12', 'quad')) for R in ('2', '4', '8', '12', '16') if R in m),
              100 * sum(m['1'][str(k)]['pair'] for k in (1, 2)) / 2 if '1' in m else -1))
PYEOF
H=$O/dot_o35g_poolstart_a02_20261227
tail -25 $H/helper.log 2>/dev/null | cut -c1-220
tmux ls 2>&1 | head -20
