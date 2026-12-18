#1 +120+a
#th2-wbpa-dot-l250h-health-compact-20261218-a08
set -uo pipefail
printf 'READ_ONLY_WBPA_BATCH_HEALTH_OR_WRAPUP (never signals a process)\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l250h_20261218
base=$out/run
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
cat "$base/jobs.json" 2>&1 | head -40
for d in "$base"/s*/*; do
  case "$d" in *qualification-*) continue;; esac
  printf '%s ' "${d#$base/}"
  python3 -c "import json,sys;p=json.load(open(sys.argv[1]));print('step',p.get('step'),'/',p.get('total'),'tok/s',round(p.get('tokens_per_s',0)))" "$d/progress.json" 2>/dev/null || printf 'no progress\n'
  tail -n 1 "$d/calibration.jsonl" 2>/dev/null | cut -c1-100
  tail -n 1 "$d/calibration.jsonl" 2>/dev/null | python3 -c "import json,sys
try:
  r=json.loads(sys.stdin.read()).get('router') or {}
except Exception:
  r={}
for t,v in r.items():
  l=v.get('load') or [0]
  print('  ROUTER',t,'load %.3f/%.3f'%(min(l),max(l)),'ent',v.get('entropy'),'empty_steps',v.get('empty_steps'),'/',v.get('steps'),'min_share',v.get('min_share'))" 2>/dev/null
  test -f "$d/summary.json" && python3 -c "import json,sys;v=json.load(open(sys.argv[1]))['nll'];j=json.load(open(sys.argv[1]));print('  SUMMARY', ' '.join(f'{k}:{v[k]:.4f}' for k in ('native','r1','r2','r4','r8','r16','r32') if k in v), ' '.join(f'{k}:{x:.4f}' for k,x in sorted(v.items()) if '_' in k and isinstance(x,(int,float))), 'train_s', round(j.get('train_seconds',0)))" "$d/summary.json"
done
grep -l -E "Traceback|Error" "$base"/logs/*.log 2>/dev/null || printf 'no errors in job logs\n'
grep -E "START fit|END fit" "$out/supervisor.log" | tail -n 30 | cut -c1-200
tail -n 4 "$out/supervisor.log" | cut -c1-200
for f in failure.json handoff-failure.json; do test -e "$base/$f" && { printf '%s: ' "$f"; cat "$base/$f"; }; done
if test -f "$base/terminal.json"; then
  printf 'TERMINAL '; cat "$base/terminal.json" | head -c 600; printf '\n'
  if python3 -c "import json,sys;t=json.load(open(sys.argv[1]));sys.exit(0 if t.get('native_restored') else 1)" "$base/terminal.json"; then
    test -e "$out/inspection-a01.json" || "$PY" scripts/node_gpu_inspect.py "$out/inspection-a01.json"
    sha256sum "$out/inspection-a01.json"
    test -e "$out/wbpa_l250h_results.tar.gz" || "$PY" scripts/node_bundle_results.py --base "$base" --out "$out/wbpa_l250h_results"
    ls -la "$out"/wbpa_l250h_results.* && sha256sum "$out/wbpa_l250h_results.tar.gz"
  else
    printf 'NATIVE_NOT_RESTORED: no inspection, no next batch\n'
  fi
fi
tmux ls 2>&1
ls -la /mnt/local/_gpu_guard/ | tail -n +2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
sha256sum /tmp/llm_pretrain_burn.py /mnt/local/_gpu_guard/gpu_guard.sh /mnt/local/_gpu_guard/polite_burn.py 2>&1
ps -eo pid,ppid,lstart,args | grep -E "burn|guard" | grep -v grep | cut -c1-160
uptime

# compact pack of the small L250h / L250i / L251 results (CPU only; only when the batch is terminal with native restored)
if test -f "$base/terminal.json" && test -f "$out/inspection-a01.json"; then
cd "$out/src"
CUDA_VISIBLE_DEVICES= nice -n 10 "$PY" -I - <<'PYEOF'
import hashlib, json, shutil, sys, tarfile
from pathlib import Path
out = Path('/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l250h_20261218')
sys.path.insert(0, str(out/'src'))
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
tgz = out/'l250h_compact.tar.gz'
if tgz.exists():
    print('EXPORT_EXISTS', tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest()); sys.exit(0)
import numpy as np
from scripts.node_depth_items import compact
meta = out/'src'/'resources'/'downstream_math_20261216'/'downstream_3task_meta.npz'
stage = out/'l250h_compact'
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
    t.add(stage, arcname='l250h_compact')
print('EXPORT', n, 'runs', tgz, tgz.stat().st_size, hashlib.sha256(tgz.read_bytes()).hexdigest())
PYEOF
fi
