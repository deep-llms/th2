#1 +45+a
#th2-gepj-dot-l216-health-or-wrapup-20261212-a04
set -uo pipefail
printf 'READ_ONLY_GEPJ_BATCH_HEALTH_OR_WRAPUP (never signals a process)\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l216_20261212
base=$out/run
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
cat "$base/jobs.json" 2>&1 | head -40
for d in "$base"/s*/*; do
  case "$d" in *qualification-*) continue;; esac
  printf '%s ' "${d#$base/}"
  python3 -c "import json,sys;p=json.load(open(sys.argv[1]));print('step',p.get('step'),'/',p.get('total'),'tok/s',round(p.get('tokens_per_s',0)))" "$d/progress.json" 2>/dev/null || printf 'no progress\n'
  tail -n 1 "$d/calibration.jsonl" 2>/dev/null | cut -c1-100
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
    test -e "$out/gepj_l216_results.tar.gz" || "$PY" scripts/node_bundle_results.py --base "$base" --out "$out/gepj_l216_results"
    ls -la "$out"/gepj_l216_results.* && sha256sum "$out/gepj_l216_results.tar.gz"
  else
    printf 'NATIVE_NOT_RESTORED: no inspection, no next batch\n'
  fi
fi
x5=/mnt/local/_outputs/deep-llms_th2/dot_gepj_x5_20261212
printf '== X5 downstream: '; grep -c . "$x5/results.jsonl" 2>/dev/null || printf '0\n'
grep -c '"rc": 0' "$x5/results.jsonl" 2>/dev/null; grep -v '"rc": 0' "$x5/results.jsonl" 2>/dev/null | head -n 8 | cut -c1-200
grep -E "PLAN|X5_COMPLETE|NO_INTERPRETER" "$x5/queue.log" 2>/dev/null | cut -c1-200; tail -n 3 "$x5/queue.log" 2>/dev/null | cut -c1-200
cat "$x5/complete.json" 2>/dev/null
for t in "$x5"/bundle/part*.tar.gz; do test -f "$t" && printf 'X5PART %s %s %s\n' "$t" "$(stat -c %s "$t")" "$(sha256sum "$t" | cut -c1-16)"; done
tmux ls 2>&1
ls -la /mnt/local/_gpu_guard/ | tail -n +2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
sha256sum /tmp/llm_pretrain_burn.py /mnt/local/_gpu_guard/gpu_guard.sh /mnt/local/_gpu_guard/polite_burn.py 2>&1
ps -eo pid,ppid,lstart,args | grep -E "burn|guard" | grep -v grep | cut -c1-160
uptime

printf "== leftover read-only find processes (backup search a02)\n"
ps -eo pid,etime,stat,args | grep -E "find (/code-fsx|/data-fsx|/home|/root)" | grep -v grep | cut -c1-160
ls -la /mnt/local/_outputs/deep-llms_th2/dot_gepj_l213_20261212/ | grep -i "results\|tar"
