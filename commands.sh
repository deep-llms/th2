#1 +60+a
#th2-wbpa-dot-l249-export-prep-20261217-a04
set -uo pipefail
printf 'READ_ONLY_RESULTS_PACK (never signals a process; writes only l249_export*)\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l249_l247s56_20261217
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
tail -n 6 "$out/supervisor.log" | sed 's#dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_##g' | cut -c1-200
"$PY" -I - <<'PYEOF'
import hashlib, json, shutil, sys, tarfile
from pathlib import Path
out = Path('/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l249_l247s56_20261217')
sys.path.insert(0, str(out/'src'))
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
arms = [(4, 'eqw2'), (5, 'eqw2'), (4, 'bo_out_eqw2'), (5, 'bo_out_eqw2'), (6, 'bo_out_eqw2'),
        (4, 'bo_all_eqw2'), (5, 'bo_all_eqw2'), (6, 'bo_all_eqw2')]
need = ['summary.json', 'downstream_scores.json', 'downstream_items_r2.npz', 'downstream_items_r4.npz'] + \
       [f'downstream_items_r{k}_math.npz' for k in (1, 2, 4, 8)]
tgz = out/'l249_export.tar.gz'
if tgz.exists():
    print('EXPORT_EXISTS', tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest())
    sys.exit(0)
missing = [(s, a, n) for s, a in arms for n in need if not (out/'run'/f's{s}'/(P + a)/n).is_file()]
if missing:
    print('NOT_READY', missing[:6]); sys.exit(0)
import numpy as np
from scripts.node_depth_items import compact
meta = out/'src'/'resources'/'downstream_math_20261216'/'downstream_3task_meta.npz'
stage = out/'l249_export'
stage.mkdir()
for s, a in arms:
    run = out/'run'/f's{s}'/(P + a)
    dst = stage/f's{s}'/a
    dst.mkdir(parents=True)
    for f in sorted(run.iterdir()):
        if f.name in ('summary.json', 'calibration.jsonl') or (f.name.startswith('downstream_items_r') and f.suffix == '.npz') \
                or (f.name.startswith('downstream_summary') and f.suffix == '.json'):
            shutil.copy2(f, dst/f.name)
    try:
        arrays, summ = compact(json.loads((run/'downstream_scores.json').read_text()), meta)
        np.savez_compressed(dst/'downstream_items_r1.npz', **{k: v for k, v in arrays.items() if not k.endswith('_ll')})
        print('R1_ITEMS', s, a, json.dumps({t: round(x['accuracy'], 4) for t, x in summ.items()}))
    except Exception as ex:
        print('R1_COMPACT_FAILED', s, a, repr(ex)[:200]); shutil.copy2(run/'downstream_scores.json', dst/'downstream_scores.json')
with tarfile.open(tgz, 'w:gz') as t:
    t.add(stage, arcname='l249_export')
print('EXPORT', tgz, tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest())
PYEOF
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader
