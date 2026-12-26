#1 +40+a
#th2-wbpa-dot-r21read-20261226-p02
printf 'READ-ONLY: RAS chain12 pilot, carry16 per-k pair accuracy, math suite by depth (arithmetic 4-5 digit answer NLL and accuracy per checkpoint); no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
B=$O/dot_r20b_20261226
cat $B/log_w*.txt 2>/dev/null | grep -E "END|WORKER_DONE" | grep -v math_suite | cut -c1-100 | tail -n 8; echo "math done: $(cat $B/log_w*.txt | grep -c math_suite)"
"$PY" - <<'PYEOF'
import json, os, glob
B = '/mnt/local/_outputs/deep-llms_th2/dot_r20b_20261226'
O = '/mnt/local/_outputs/deep-llms_th2'
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
def S(m, p, R):
    H = sum(m[R][k] for k in ('9', '10', '11')) / 3
    pp = sum(p[R][k] for k in ('9', '10', '11')) / 3
    return 100 * H, 100 * (4 * H - pp) / 3, 100 * sum(m[R].values()) / len(m[R])
f = f'{B}/chain24_ras_s4/summary.json'
if os.path.exists(f):
    r = json.load(open(f))['results']
    print('RAS s4', ' | '.join('R%s S %.1f TB %.1f k1-4 %.1f' % (R, S(r['measurement'], r['measurement_in4'], R)[1], S(r['measurement'], r['measurement_in4'], R)[2],
          100 * sum(r['measurement'][R][k] for k in '1234') / 4) for R in ('2', '4', '6', '8', '12', '16', '32')))
    pf = f'{B}/chain24_ras_s4/post/post_cap.json'
    if os.path.exists(pf):
        for cfg, rr in json.load(open(pf)).items():
            if cfg != 'base':
                print('  RAS+' + cfg, ' | '.join('R%s S %.1f TB %.1f' % (R, S(rr['measurement'], rr['measurement_in4'], R)[1], S(rr['measurement'], rr['measurement_in4'], R)[2]) for R in ('4', '8', '16', '32')))
for d in sorted(glob.glob(f'{B}/carry_*')):
    f = f'{d}/summary.json'
    if not os.path.exists(f):
        continue
    s = json.load(open(f))['results']['measurement']
    print(os.path.basename(d), 'pair % per k (k1..k12):')
    for R in ('2', '4', '8', '12'):
        print('   R%-3s' % R, ' '.join('%5.1f' % (100 * s[R][str(k)]['pair']) for k in range(1, 13)))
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
