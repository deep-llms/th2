#1 +40+a
#th2-o35g-dot-state-r30-20261228-b06
printf 'READ-ONLY (o35g): finished R30 runs (summary NLL by depth, stage status) and the progress of the rest; GPUs; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
"$PY" -I - <<'PYEOF'
import glob, json, os
R = '/mnt/local/_outputs/deep-llms_th2/dot_o35g_r30dc_20261228/run'
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
for f in sorted(glob.glob(f'{R}/direct_*.json')):
    r = json.load(open(f))
    print(os.path.basename(f).replace(P, ''), {k: v['rc'] for k, v in r['stages'].items()}, 'ended' if 'ended' in r else 'running')
for d in sorted(glob.glob(f'{R}/s*/*/')):
    name = d[len(R) + 1:].replace(P, '')
    if os.path.exists(f'{d}/summary.json'):
        s = json.load(open(f'{d}/summary.json'))
        n = s['nll']
        print(name, 'train', round(s.get('train_seconds') or 0), 'NLL', ' '.join(f'{k} {n[k]:.4f}' for k in ('r1', 'native', 'r3', 'r4', 'r6', 'r8', 'r16', 'r32') if k in n))
    elif os.path.exists(f'{d}/progress.json'):
        p = json.load(open(f'{d}/progress.json'))
        print(name, 'step', p['step'], '/', p['total'], 'elapsed', round(p['elapsed']))
PYEOF
for i in 5 6 7; do echo "waiter GPU $i: $(tail -1 $O/dot_o35g_r31dbf_20261228/direct_$i.log 2>/dev/null | cut -c1-110 | sed "s/$P//")"; done
for i in 0 1 2 5 6; do echo "timing GPU $i:"; grep -E "ms / step|END|Error|Traceback" /mnt/local/_outputs/deep-llms_th2/dot_o35g_r33timing_20261228/log_$i.txt 2>/dev/null | sed "s/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_//g" | cut -c1-160; done
