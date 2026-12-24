#1 +60+a
#th2-wbpa-dot-pool-health-20261221-a63
set -uo pipefail
printf 'READ_ONLY_POOL_HEALTH (never signals a process)\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
pooldir=/mnt/local/_outputs/deep-llms_th2/dot_pool_20261223
pool=$pooldir/state
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" 2>&1 | head -n 70 | cut -c1-260
tail -n 12 "$pooldir/daemon.log" | cut -c1-300
for f in failure.json handoff-failure.json terminal.json; do test -e "$pool/$f" && { printf 'POOL %s: ' "$f"; head -c 600 "$pool/$f"; printf '\n'; }; done
for out in /mnt/local/_outputs/deep-llms_th2/dot_wbpa_l268_2026122[2-9] /mnt/local/_outputs/deep-llms_th2/dot_wbpa_l27[0-9]*_202612[23][0-9] /mnt/local/_outputs/deep-llms_th2/dot_wbpa_l28[0-9]*_202612[23][0-9]; do
  test -d "$out/run" || continue
  base=$out/run
  printf '== %s\n' "${out##*/}"
  python3 -c "import json,sys;j=json.load(open(sys.argv[1]));print('pending',len(j['pending']),'running',j['running'])" "$base/jobs.json" 2>&1 | cut -c1-900
  for d in "$base"/s*/*; do
    test -d "$d" || continue
    case "$d" in *qualification-*) continue;; esac
    printf '%s ' "${d#$base/}"
    python3 -c "import json,sys;p=json.load(open(sys.argv[1]));print('step',p.get('step'),'/',p.get('total'),'tok/s',round(p.get('tokens_per_s',0)))" "$d/progress.json" 2>/dev/null || printf 'no progress\n'
    test -f "$d/summary.json" && python3 -c "import json,sys;v=json.load(open(sys.argv[1]))['nll'];j=json.load(open(sys.argv[1]));print('  SUMMARY', ' '.join(f'{k}:{v[k]:.4f}' for k in ('native','r1','r2','r4','r8','r16','r32') if k in v), 'train_s', round(j.get('train_seconds',0)))" "$d/summary.json"
  done
  grep -l -E "Traceback|Error" "$base"/logs/*.log 2>/dev/null || printf 'no errors in job logs\n'
  tail -n 4 "$out/supervisor.log" 2>/dev/null | cut -c1-200
  for f in failure.json handoff-failure.json terminal.json; do test -e "$base/$f" && { printf '%s: ' "$f"; head -c 400 "$base/$f"; printf '\n'; }; done
done
tmux ls 2>&1
tail -n 8 /mnt/local/_outputs/deep-llms_th2/dot_eval_extrap_l276_20261223/log.txt 2>/dev/null
ls -la /mnt/local/_gpu_guard/ | tail -n +2
cat /mnt/local/_gpu_guard/DISABLED 2>/dev/null | cut -c1-300; echo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
sha256sum /tmp/llm_pretrain_burn.py /mnt/local/_gpu_guard/gpu_guard.sh /mnt/local/_gpu_guard/polite_burn.py 2>&1
uptime

echo TOKNLL_LOGS
tail -n 4 /mnt/local/_outputs/deep-llms_th2/dot_token_nll_20261224/log_*.txt 2>/dev/null | cut -c1-160
