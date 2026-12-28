#1 +300+a
#th2-o35g-dot-r30pack-20261228-a01
set -uo pipefail
printf 'CPU-ONLY RESULTS PACK (o35g): every finished run of the R30 / R31 run folder (M3 + sph1 base, DC-full, DBF, controls; summary.json, calibration.jsonl, per-item downstream at every depth, compact native downstream) into one tar.gz; never signals a process\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
echo "packing the finished runs only"
cd "$O"
CUDA_VISIBLE_DEVICES= nice -n 10 "$PY" -I - <<'PYEOF'
import hashlib, json, shutil, sys, tarfile
from pathlib import Path
O = Path('/mnt/local/_outputs/deep-llms_th2')
src = O/'dot_o35g_r31dbf_20261228'/'src'
sys.path.insert(0, str(src))
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
tgz = O/'dot_o35g_r30dc_20261228'/'r30_compact_a01.tar.gz'
if tgz.exists():
    print('EXPORT_EXISTS', tgz, tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest()); sys.exit(0)
import numpy as np
from scripts.node_depth_items import compact
meta = src/'resources'/'downstream_math_20261216'/'downstream_3task_meta.npz'
stage = O/'dot_o35g_r30dc_20261228'/'r30_compact_a01'
stage.mkdir()
n, skipped = 0, []
for batch in ('dot_o35g_r30dc_20261228',):
    for st in sorted((O/batch/'run').glob('direct_*.json')):
        print('STAGES', batch, st.name, {k: v['rc'] for k, v in json.loads(st.read_text())['stages'].items()})
    for run in sorted((O/batch/'run').glob('s*/*')):
        if run.name.startswith('qualification-') or not run.is_dir():
            continue
        s, a = run.parent.name, run.name.replace(P, '')
        if not (run/'summary.json').exists():
            skipped.append(f'{batch}/{s}/{a}')
            continue
        dst = stage/s/a
        dst.mkdir(parents=True)
        for f in sorted(run.iterdir()):
            if f.name in ('summary.json', 'calibration.jsonl') or (f.name.startswith('downstream_items_r') and f.suffix == '.npz') \
                    or (f.name.startswith('downstream_summary') and f.suffix == '.json'):
                shutil.copy2(f, dst/f.name)
        try:
            arrays, summ = compact(json.loads((run/'downstream_scores.json').read_text()), meta)
            np.savez_compressed(dst/'downstream_items_native.npz', **{k: v for k, v in arrays.items() if not k.endswith('_ll')})
        except Exception as ex:
            print('R1_COMPACT_FAILED', s, a, repr(ex)[:200])
        print('RUN', s, a, sorted(p.name for p in dst.iterdir()))
        n += 1
print('NOT_YET', skipped)
with tarfile.open(tgz, 'w:gz') as t:
    t.add(stage, arcname='r30_compact_a01')
print('EXPORT', n, 'runs', tgz, tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest())
PYEOF
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo '=== R33 timing'
for f in /mnt/local/_outputs/deep-llms_th2/dot_o35g_r33timing_20261228/timing_gpu*.json; do echo "$(basename $f)"; /mnt/local/conda-py311/envs/a2_env/bin/python3.11 -I -c "
import json,sys; r=json.load(open(sys.argv[1])); P='dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
b=[k for k in r['mean'] if k.endswith('tr_m2b2_sph1_eqt_2x')][0]
print({k.replace(P,''): round(1000*v,2) for k,v in r['mean'].items()}, 'ratio to base', {k.replace(P,''): round(v/r['mean'][b],4) for k,v in r['mean'].items()})" "$f"; done
for i in 0 1 2 5 6; do echo "GPU $i: $(tail -1 /mnt/local/_outputs/deep-llms_th2/dot_o35g_r33timing_20261228/log_$i.txt 2>/dev/null | cut -c1-120)"; done
