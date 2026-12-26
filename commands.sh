#1 +45+a
#th2-wbpa-dot-r24read-20261226-p01
printf 'READ-ONLY: R24 carry16_linked batch (randR_fullbp, DASH-BP, prefix replay) with paired bootstrap of R16 - R8; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
B=$O/dot_r24_20261226
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
"$PY" $O/dot_pool_20261223/src/scripts/node_gpu_pool.py status --pool $O/dot_pool_20261223/state 2>/dev/null | "$PY" -c "import json,sys
d = json.JSONDecoder().raw_decode(sys.stdin.read().lstrip())[0]
print('POOL running', {k: str(v)[:90] for k, v in d.get('running', {}).items()}, 'queue', len(d.get('queue', [])))" 2>&1 | cut -c1-900
cat $B/log_waiter.txt; cat $B/log_w*.txt 2>/dev/null | grep -E "END|WORKER_DONE" | cut -c1-140
for f in $B/*.log; do tail -c 300 $f | grep -q "Error\|Traceback" && { echo "ERR $f"; tail -5 $f | cut -c1-200; }; done
"$PY" - <<'PYEOF'
import json, os, glob
import numpy as np
B = '/mnt/local/_outputs/deep-llms_th2/dot_r24_20261226'
G = {'k5-8': (5, 6, 7, 8), 'k9-12': (9, 10, 11, 12)}
rng = np.random.default_rng(0)
def bits(m, R, ks):
    return np.stack([np.array([int(c) for c in m[R][str(k)]['pairbits']]) for k in ks])  # k x quads
def boot(m, Ra, Rb, ks, m2=None):
    a = bits(m, Ra, ks); b = bits(m2 if m2 is not None else m, Rb, ks)
    d = (a - b).astype(float)  # per k, per quad
    n = d.shape[1]
    idx = rng.integers(0, n, (2000, n))
    bs = d[:, idx].mean(axis=(0, 2))
    new = int(((a == 1) & (b == 0)).sum()); lost = int(((a == 0) & (b == 1)).sum())
    return 100 * d.mean(), 100 * np.quantile(bs, .025), 100 * np.quantile(bs, .975), new, lost
def grp(m, R):
    return ' '.join('%s %.1f' % (g, 100 * sum(m[R][str(k)]['pair'] for k in ks) / len(ks)) for g, ks in G.items()) + ' k1-2 %.1f' % (100 * sum(m[R][str(k)]['pair'] for k in (1, 2)) / 2)
for d in sorted(glob.glob(f'{B}/carry*')):
    f = f'{d}/summary.json'
    if not os.path.exists(f):
        print('NO_SUMMARY', os.path.basename(d)); continue
    sm = json.load(open(f)); s = sm['results']['measurement']
    print(os.path.basename(d), sm['mode'], 'bp', sm.get('backprop'), 'r_train', sm['r_train'], 'dash_nmax', sm.get('dash_nmax'), 'train_s', round(sm['train_seconds']), '| pair % per k (k1..k12):')
    for R in ('1', '2', '3', '4', '6', '8', '10', '12', '16', '24', '32'):
        if R in s:
            print('   R%-3s' % R, ' '.join('%5.1f' % (100 * s[R][str(k)]['pair']) for k in range(1, 13)))
    for g, ks in G.items():
        for Ra, Rb in (('16', '8'), ('32', '16'), ('12', '8')):
            mu, lo, hi, new, lost = boot(s, Ra, Rb, ks)
            print('   boot %-5s R%s-R%s %+.1f [%+.1f, %+.1f] new %d lost %d' % (g, Ra, Rb, mu, lo, hi, new, lost))
    for cfg, pr in (sm.get('post') or {}).items():
        ps = pr['measurement']
        print('   +%-8s' % cfg, ' | '.join('R%s %s' % (R, grp(ps, R)) for R in ('8', '16', '32') if R in ps))
    mt = sm.get('matched', {})
    if mt:
        print('   R=k+1', ' '.join('%5.1f' % (100 * mt[f'{k}+1']['pair']) for k in range(1, 13)))
for d in sorted(glob.glob(f'{B}/replay_*')):
    f = f'{d}/post_eval.json'
    if not os.path.exists(f):
        print('NO_EVAL', os.path.basename(d)); continue
    ev = json.load(open(f)); res = ev['res']
    print(os.path.basename(d), 'cap', ev['cap'])
    for cfg in res:
        m = res[cfg]['measurement']
        print('   %-7s' % cfg, ' | '.join('R%s %s' % (R, grp(m, R)) for R in ('6', '8', '10', '12', '16', '24', '32') if R in m))
    for cfg in ('pcycle', 'pfix5'):
        if cfg not in res: continue
        m = res[cfg]['measurement']
        for g, ks in G.items():
            mu, lo, hi, new, lost = boot(m, '16', '8', ks)
            print('   boot %-6s %-5s R16-R8 %+.1f [%+.1f, %+.1f] new %d lost %d' % (cfg, g, mu, lo, hi, new, lost))
    if 'pcycle' in res and 'pfix5' in res:
        for g, ks in G.items():
            mu, lo, hi, new, lost = boot(res['pcycle']['measurement'], '16', '16', ks, res['pfix5']['measurement'])
            print('   boot pcycle-pfix5 %-5s R16 %+.1f [%+.1f, %+.1f]' % (g, mu, lo, hi))
PYEOF
