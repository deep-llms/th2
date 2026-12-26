#1 +40+a
#th2-wbpa-dot-r22dread-20261226-p01
printf 'READ-ONLY: R22b carry16_linked follow-ups (lastread, seed 5, R-max-10, stabiliser evaluations) and the last R22 jobs; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
B=$O/dot_r22d_20261226
cat $B/log_waiter.txt; cat $B/log_w*.txt 2>/dev/null | grep -E "END|WORKER_DONE" | cut -c1-140
"$PY" - <<'PYEOF'
import json, os, glob
B = '/mnt/local/_outputs/deep-llms_th2/dot_r22d_20261226'
O = '/mnt/local/_outputs/deep-llms_th2'
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
def S(m, p, R):
    H = sum(m[R][k] for k in ('9', '10', '11')) / 3
    pp = sum(p[R][k] for k in ('9', '10', '11')) / 3
    return 100 * H, 100 * (4 * H - pp) / 3, 100 * sum(m[R].values()) / len(m[R])
for d in sorted(glob.glob(f'{B}/carry*')) + sorted(glob.glob(B.replace('r22d', 'r22c') + '/carry*depthk*')) + sorted(glob.glob(B.replace('r22d', 'r22c') + '/carry_sph1_cap8*')):
    f = f'{d}/summary.json'
    if not os.path.exists(f):
        continue
    sm = json.load(open(f))
    s = sm['results']['measurement']
    print(os.path.basename(d), sm['task'], sm['mode'], 'r_train', sm['r_train'], 'train_s', round(sm['train_seconds']), '| pair % per k (k1..k12):')
    for R in ('2', '4', '6', '8', '10', '12', '16', '24', '32'):
        if R in s:
            print('   R%-3s' % R, ' '.join('%5.1f' % (100 * s[R][str(k)]['pair']) for k in range(1, 13)))
    for cfg, pr in (sm.get('post') or {}).items():
        ps = pr['measurement']
        print('   +%-8s' % cfg, ' | '.join('R%s k5-8 %.1f k9-12 %.1f k1-2 %.1f' % (R, 100 * sum(ps[R][str(k)]['pair'] for k in (5, 6, 7, 8)) / 4,
              100 * sum(ps[R][str(k)]['pair'] for k in (9, 10, 11, 12)) / 4, 100 * sum(ps[R][str(k)]['pair'] for k in (1, 2)) / 2) for R in ('8', '12', '16', '32') if R in ps))
    mt = sm.get('matched', {})
    print('   R=k+1', ' '.join('%5.1f' % (100 * mt[f'{k}+1']['pair']) for k in range(1, 13)))
    print('   R=k+3', ' '.join('%5.1f' % (100 * mt[f'{k}+3']['pair']) for k in range(1, 13)))
PYEOF
