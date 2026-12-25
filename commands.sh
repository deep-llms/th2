#1 +60+a
#th2-wbpa-dot-pool-health-20261221-a78
set -uo pipefail
printf 'READ_ONLY_POOL_HEALTH (never signals a process)\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
pooldir=/mnt/local/_outputs/deep-llms_th2/dot_pool_20261223
pool=$pooldir/state
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" 2>&1 | head -n 70 | cut -c1-260
tail -n 12 "$pooldir/daemon.log" | cut -c1-300
for f in failure.json handoff-failure.json terminal.json; do test -e "$pool/$f" && { printf 'POOL %s: ' "$f"; head -c 600 "$pool/$f"; printf '\n'; }; done
for out in /mnt/local/_outputs/deep-llms_th2/dot_wbpa_looprot_20261225 /mnt/local/_outputs/deep-llms_th2/dot_wbpa_looprot6_20261225 /mnt/local/_outputs/deep-llms_th2/dot_wbpa_clpc_20261225 /mnt/local/_outputs/deep-llms_th2/dot_wbpa_helix_20261225 /mnt/local/_outputs/deep-llms_th2/dot_wbpa_slate7_20261225 /mnt/local/_outputs/deep-llms_th2/dot_wbpa_fixhxcqp_20261225; do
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
echo "== progress (read-only: calibration depth-NLL tail and the learned rotation / gate parameters of the newest snapshots)"
O=/mnt/local/_outputs/deep-llms_th2
CUDA_VISIBLE_DEVICES= nice -n 10 /mnt/local/conda-py311/envs/a2_env/bin/python3.11 -I - <<'PYEOF'
import json, math
from pathlib import Path
import torch
O = Path('/mnt/local/_outputs/deep-llms_th2')
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
for b, s, a in (('dot_wbpa_looprot_20261225', 's4', 'tr_m4b2_rotg2_eqtx_2x'), ('dot_wbpa_looprot_20261225', 's4', 'tr_m4b2_rotgeo_eqtx_2x'), ('dot_wbpa_looprot_20261225', 's5', 'tr_m4b2_rotg2_eqtx_2x'), ('dot_wbpa_looprot_20261225', 's5', 'tr_m4b2_rotgeo_eqtx_2x'), ('dot_wbpa_looprot6_20261225', 's6', 'tr_m4b2_rotg2_eqtx_2x'), ('dot_wbpa_looprot6_20261225', 's6', 'tr_m4b2_rotgeo_eqtx_2x'), ('dot_wbpa_clpc_20261225', 's4', 'tr_m4b2_clpc_eqtx_2x'), ('dot_wbpa_slate7_20261225', 's4', 'tr_m4b2_flt_eqtx_2x'), ('dot_wbpa_slate7_20261225', 's4', 'tr_m4b2_rer_eqtx_2x'), ('dot_wbpa_slate7_20261225', 's4', 'tr_m4b2_iadot_eqtx_2x'), ('dot_wbpa_slate7_20261225', 's4', 'tr_m4b2_c1_eqtx_2x'), ('dot_wbpa_slate7_20261225', 's4', 'tr_m4b2_lat_eqtx_2x'), ('dot_wbpa_fixhxcqp_20261225', 's4', 'tr_m4b2_helix_eqtx_2x'), ('dot_wbpa_fixhxcqp_20261225', 's4', 'tr_m4b2_cqp_eqtx_2x')):
    run = O/b/'run'/s/(P + a)
    rows = [json.loads(l) for l in (run/'calibration.jsonl').read_text().splitlines() if l.strip()] if (run/'calibration.jsonl').exists() else []
    cal = [r for r in rows if 'nll_r' in r]
    print(a, s, 'last step', rows[-1]['step'] if rows else None)
    for r in cal[-3:]:
        print('  step %d  r1 %.4f r2 %.4f r4 %.4f r8 %.4f r16 %.4f r32 %.4f' % ((r['step'],) + tuple(r['nll_r'][k] for k in ('1', '2', '4', '8', '16', '32'))))
    ck = sorted((run/'ckpt').glob('step*.pt')) if (run/'ckpt').exists() else []
    for c in ck[-2:]:
        sd = torch.load(c, map_location='cpu', weights_only=False)['model']
        msg = []
        if 'loop_rot_w' in sd:  # the learned rotation: theta = omega * delta (geometric omega 3pi/2 .. pi/32)
            dl = sd['loop_rot_w'].float()
            n_ = dl.numel()
            om = 1.5 * math.pi * (1 / 48.) ** (torch.arange(n_, dtype=torch.float32) / (n_ - 1))
            th = (dl * om).abs()
            msg.append('delta |mean| %.4f max %.4f theta max %.3f share 8-pass turns >= 0.25: %.3f' % (
                float(dl.abs().mean()), float(dl.abs().max()), float(th.max()), float((th * 8 / (2 * math.pi) >= .25).float().mean())))
        if 'loop_rot_z' in sd:
            msg.append('decay %s' % [round(float(v), 4) for v in torch.sigmoid(sd['loop_rot_z'].float())])
        if 'flt_theta' in sd:
            msg.append('flt |tanh theta| mean %.4f max %.4f' % (float(torch.tanh(sd['flt_theta'].float()).abs().mean()), float(torch.tanh(sd['flt_theta'].float()).abs().max())))
        if 'clpc_g' in sd:
            msg.append('clpc |g| mean %.4f' % float(sd['clpc_g'].float().abs().mean()))
        hx = [v for k_, v in sd.items() if k_.endswith('helix_delta')]
        if hx:
            msg.append('helix |delta| mean %.4f max %.4f' % (float(torch.cat([h.flatten() for h in hx]).abs().mean()), float(torch.cat([h.flatten() for h in hx]).abs().max())))
        print('  %s %s' % (c.name, ' | '.join(msg)))
PYEOF
