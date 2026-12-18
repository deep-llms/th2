#1 +120+a
#th2-wbpa-dot-l250-probe-compact-20261218-a01
set -uo pipefail
printf 'CPU-ONLY RESULTS WORK (never signals a process; no GPU; writes only l250e_probe* and l250_compact*)\n'
date -u
o250=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l250_20261217
src=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l250h_20261218/src
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
test -e "$o250/l250e_probe.jsonl" || tmux new-session -d -s l250e_probe_cpu -c "$src" "CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 nice -n 19 $PY -I -W ignore scripts/dot_mechanism_checks.py --device cpu --rows $data/norm/local_rows_e2x --fit_rows 32 --eval_rows 16 --tokens 4096 --batch 4 --probe_k 1024 --probe_steps 300 --skip_exit_context --run $o250/run 4 ${P}xA_eqw2 --run $o250/run 4 ${P}eqw2 --run $o250/run 5 ${P}xA_eqw2 --run $o250/run 5 ${P}eqw2 > $o250/l250e_probe.jsonl 2> $o250/l250e_probe.err"
tmux ls
cd "$src"
CUDA_VISIBLE_DEVICES= nice -n 10 "$PY" -I - <<'PYEOF'
import hashlib, json, shutil, sys, tarfile
from pathlib import Path
out = Path('/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l250_20261217')
sys.path.insert(0, str(Path('/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l250h_20261218/src')))
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
tgz = out/'l250_compact.tar.gz'
if tgz.exists():
    print('EXPORT_EXISTS', tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest()); sys.exit(0)
import numpy as np
from scripts.node_depth_items import compact
meta = out/'src'/'resources'/'downstream_math_20261216'/'downstream_3task_meta.npz'
stage = out/'l250_compact'
stage.mkdir()
n = 0
for run in sorted((out/'run').glob('s*/*')):
    if run.name.startswith('qualification-') or not run.is_dir():
        continue
    s, a = run.parent.name, run.name.replace(P, '')
    dst = stage/s/a
    dst.mkdir(parents=True)
    for f in sorted(run.iterdir()):
        if f.name in ('summary.json', 'calibration.jsonl') or (f.name.startswith('downstream_items_r') and f.suffix == '.npz') \
                or (f.name.startswith('downstream_summary') and f.suffix == '.json'):
            shutil.copy2(f, dst/f.name)
    try:
        arrays, summ = compact(json.loads((run/'downstream_scores.json').read_text()), meta)
        np.savez_compressed(dst/'downstream_items_r1.npz', **{k: v for k, v in arrays.items() if not k.endswith('_ll')})
    except Exception as ex:
        print('R1_COMPACT_FAILED', s, a, repr(ex)[:200])
    n += 1
with tarfile.open(tgz, 'w:gz') as t:
    t.add(stage, arcname='l250_compact')
print('EXPORT', n, 'runs', tgz, tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest())
PYEOF
