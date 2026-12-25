#1 +90+a
#th2-wbpa-dot-scm-final-20261225-a01
set -uo pipefail
printf 'SCM 2x s4 finished: CPU-only results pack + evaluation-only ablations on its terminal.pt (learned g, g = 0, no c, |mu|, Aitken, g = 1.5 / 2.5) on a GPU that already runs a pool job; no training, never signals a process\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
B=$O/dot_wbpa_scm_20261225
run=$B/run/s4/${P}tr_r32b8_scm_2x
test -f "$run/summary.json" && echo SCM_DONE || { echo SCM_NOT_DONE; ls "$run" | tail -n 5; exit 0; }
out=$B/final
if [ -e "$out" ]; then echo ALREADY; tail -n 12 "$out"/log_*.txt; cat "$out"/*.sha256 2>/dev/null; exit 0; fi
mkdir -p "$out"
cd "$O"
CUDA_VISIBLE_DEVICES= nice -n 10 "$PY" -I - <<'PYEOF'
import hashlib, json, shutil, sys, tarfile
from pathlib import Path
O = Path('/mnt/local/_outputs/deep-llms_th2')
src = O/'dot_wbpa_scm_20261225'/'src'
sys.path.insert(0, str(src))
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
import numpy as np
from scripts.node_depth_items import compact
meta = src/'resources'/'downstream_math_20261216'/'downstream_3task_meta.npz'
run = O/'dot_wbpa_scm_20261225'/'run'/'s4'/(P + 'tr_r32b8_scm_2x')
stage = O/'dot_wbpa_scm_20261225'/'final'/'scm2x_compact_p1'/'s4'/'tr_r32b8_scm_2x'
stage.mkdir(parents=True)
for f in sorted(run.iterdir()):
    if f.name in ('summary.json', 'calibration.jsonl') or (f.name.startswith('downstream_items_r') and f.suffix == '.npz') \
            or (f.name.startswith('downstream_summary') and f.suffix == '.json'):
        shutil.copy2(f, stage/f.name)
try:
    arrays, summ = compact(json.loads((run/'downstream_scores.json').read_text()), meta)
    np.savez_compressed(stage/'downstream_items_native.npz', **{k: v for k, v in arrays.items() if not k.endswith('_ll')})
except Exception as ex:
    print('R1_COMPACT_FAILED', repr(ex)[:200])
print('STAGED', sorted(p.name for p in stage.iterdir()))
PYEOF
gpu=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '$2 > 1024 && ($3 - $2) >= 40960 {print $3 - $2, $1}' | sort -n -r | head -n 1 | awk '{print $2}')
test -n "$gpu" || { echo NO_GPU_WITH_ROOM; exit 0; }
echo "ablations on GPU $gpu"
cat > "$out/job.sh" <<JOB
cd "$O/dot_wbpa_e3x_20261225/src"
CUDA_VISIBLE_DEVICES=$gpu "$PY" -u scripts/node_scm_probe.py --rows "$data/norm/local_rows_e2x" --run "$run" --arm ${P}tr_r32b8_scm_2x --seed 4 --mode nll --configs gL g0 gL:noconf gL:abs gL:aitken g1.5 g2.5 --steps 2 4 8 16 32 --device cuda --output "$out/scm2x_compact_p1/abl" > "$out/log_abl.txt" 2>&1
cd "$out" && tar -czf scm2x_final_p1.tar.gz scm2x_compact_p1 log_abl.txt && sha256sum scm2x_final_p1.tar.gz > scm2x_final_p1.sha256 && echo FINAL_PACKED
JOB
tmux new-session -d -s scm_final "bash $out/job.sh > $out/log_job.txt 2>&1"
sleep 60
tail -n 4 "$out"/log_abl.txt 2>/dev/null
