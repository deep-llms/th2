#1 +40+a
#th2-o35g-dot-state-r30-20261228-a09
printf 'READ-ONLY (o35g): progress and the calibration NLL of every R30 / R31 run at the same steps 92160 / 102400 / 112640 / 122880 (monitoring only, no decision); GPUs; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
"$PY" -I - <<'PYEOF'
import glob, json, os
R = '/mnt/local/_outputs/deep-llms_th2/dot_o35g_r30dc_20261228/run'
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
for d in sorted(glob.glob(f'{R}/s*/*/')):
    name = d[len(R) + 1:].replace(P, '')
    try:
        pr = json.load(open(f'{d}/progress.json'))
    except Exception:
        continue
    rows = {}
    for line in open(f'{d}/calibration.jsonl'):
        r = json.loads(line)
        if r['step'] in (92160, 102400, 112640, 122880):
            rows[r['step']] = r
    print(f"{name} step {pr['step']} elapsed {round(pr['elapsed'])} |",
          ' | '.join(f"{s}: nll {r['nll']:.4f}" + (' r1 %.4f r4 %.4f' % (r['nll_r']['1'], r['nll_r']['4']) if r.get('nll_r') and '1' in r['nll_r'] and '4' in r['nll_r'] else '') for s, r in sorted(rows.items())))
PYEOF
for i in 5 6; do echo "R31 GPU $i: $(tail -1 $O/dot_o35g_r31dbf_20261228/direct_$i.log 2>/dev/null | cut -c1-110 | sed "s/$P//")"; done
