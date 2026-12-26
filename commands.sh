#1 +40+a
#th2-wbpa-dot-r22read-20261226-p01
printf 'READ-ONLY: R22 carry16 / carry16_linked pilots (pair accuracy per k and R, matched R = k + 1), the remaining math suite by depth; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
B=$O/dot_r22c_20261226
cat $B/log_waiter.txt; cat $B/log_w*.txt 2>/dev/null | grep -E "END|WORKER_DONE" | cut -c1-140
echo "R20 math done: $(cat $O/dot_r20b_20261226/log_w*.txt | grep -c math_suite) of 42"
"$PY" - <<'PYEOF'
import json, os, glob
B = '/mnt/local/_outputs/deep-llms_th2/dot_r22c_20261226'
O = '/mnt/local/_outputs/deep-llms_th2'
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
def S(m, p, R):
    H = sum(m[R][k] for k in ('9', '10', '11')) / 3
    pp = sum(p[R][k] for k in ('9', '10', '11')) / 3
    return 100 * H, 100 * (4 * H - pp) / 3, 100 * sum(m[R].values()) / len(m[R])
for d in sorted(glob.glob(f'{B}/carry*')):
    f = f'{d}/summary.json'
    if not os.path.exists(f):
        continue
    sm = json.load(open(f))
    s = sm['results']['measurement']
    print(os.path.basename(d), sm['task'], sm['mode'], 'r_train', sm['r_train'], 'train_s', round(sm['train_seconds']), '| pair % per k (k1..k12):')
    for R in ('2', '4', '6', '8', '12', '16', '24'):
        if R in s:
            print('   R%-3s' % R, ' '.join('%5.1f' % (100 * s[R][str(k)]['pair']) for k in range(1, 13)))
    mt = sm.get('matched', {})
    print('   R=k+1', ' '.join('%5.1f' % (100 * mt[f'{k}+1']['pair']) for k in range(1, 13)))
    print('   R=k+3', ' '.join('%5.1f' % (100 * mt[f'{k}+3']['pair']) for k in range(1, 13)))
ARI = ('4da', '4ds', '5da', '5ds')
for arm in ('tr_cap2_eqtx_2x', 'tr_cap2_sph1_eqtx_2x', 'tr_cap2_sph_eqtx_2x', 'tr_cap2_cac_eqtx_2x', 'eqw2_eqtx_2x', 'tr_m2b2_eqt_2x', 'tr_m4b2_eqtx_2x'):
    runs = glob.glob(f'{O}/dot_wbpa_*/run/s4/{P}{arm}')
    if not runs:
        continue
    run = runs[0]
    row = []
    for R in (1, 2, 4, 8, 16, 32):
        fs = glob.glob(f'{run}/downstream_summary_r{R}_math*.json')
        if not fs:
            row.append(f'r{R} --'); continue
        sm = json.load(open(fs[0]))
        nll = sum(sm[f'arithmetic_{t}_answer_nll'] for t in ARI) / 4
        acc = sum(sm[f'arithmetic_{t}_acc'] for t in ARI) / 4
        row.append(f'r{R} {nll:.3f}/{100*acc:.2f}% gsm {sm["gsm8k_gold_nll_per_token"]:.4f}')
    print(f'MATH {arm:22s}', ' | '.join(row))
PYEOF
