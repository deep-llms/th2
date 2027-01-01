#1 +60+a
#th2-o35g-dot-r64read-20260102-a02
printf 'o35g read-only: R64 P5prime s0 per-arm summary (fresh ID vs frequency table, OOD rotated test, uniform6 schedule sweep) + fixed --compare gate (CPU) when all arms are done; R63 C6 s6 ends; never signals a process\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
p=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r64p5c_20260102
c=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r63c6s6_20260102
cat $p/queue.log 2>/dev/null
for f in $p/direct_*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'END|Error|Traceback' $f | tr '\n' ' ' | cut -c1-160)"; done
for f in $p/runs/log_*_s0.txt; do [ -f $f ] && echo "$(basename $f): $(grep -vE '^\s*$' $f | grep -E 'step|Error|Traceback' | tail -n 1 | cut -c1-200)"; done
$PY - $p/runs <<'PYX'
import json, os, sys, glob
d = sys.argv[1]
for f in sorted(glob.glob(os.path.join(d, '*_s0.json'))):
    try:
        r = json.load(open(f))
    except Exception as e:
        print(os.path.basename(f), 'unreadable', e); continue
    fr = r.get('fresh_id_vs_freq_table', {}); fi = r.get('fresh_id', {}); ot = r.get('ood_rotated_test', {})
    g = lambda x, k: x.get(k, {}).get('em_gain_pts') if isinstance(x.get(k), dict) else None
    print('%s best_step %s train_s %s | fresh EM gain vs freq fwd %s inv %s | fresh acc fwd %s inv %s | OOD test fwd %s inv %s bidir %s' % (
        os.path.basename(f)[:-5], r.get('best_id_dev_step'), r.get('train_sec'), g(fr, 'forward'), g(fr, 'inverse'),
        fi.get('acc_forward_pct'), fi.get('acc_inverse_pct'), ot.get('acc_forward_pct'), ot.get('acc_inverse_pct'), ot.get('acc_bidir_equal_mean_pct')))
    sw = r.get('dev_all_6_schedules_sweep')
    if sw:
        print('  uniform6 sweep best single %s fwd %s inv %s :: %s' % (sw['best_single_sched_idx'], sw['best_lookup_fwd_idx'], sw['best_lookup_inv_idx'],
              ' | '.join('%d %s f%.1f i%.1f' % (t['sched_idx'], '>'.join(t['schedule']), t['acc_fwd_pct'], t['acc_inv_pct']) for t in sw['all_6_dev_table'])))
    if 'dot_self_modal_lookup_ood_test' in r:
        m = r['dot_self_modal_lookup_ood_test']
        print('  dot self modal lookup OOD:', {k: m.get(k) for k in ('acc_forward_pct', 'acc_inverse_pct', 'acc_bidir_equal_mean_pct') if k in m})
PYX
need="dot_router lookup_2sched fixed_single early_fusion"; ok=1; for a in $need; do [ -f $p/runs/${a}_s0.json ] || ok=0; done
if [ $ok = 1 ]; then
  files="$p/runs/dot_router_s0.json $p/runs/lookup_2sched_s0.json $p/runs/fixed_single_s0.json $p/runs/early_fusion_s0.json"; [ -f $p/runs/dot_uniform6_s0.json ] && files="$files $p/runs/dot_uniform6_s0.json"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' timeout 300 $PY -u scripts/p5c_workspace.py --compare $files > $p/compare_s0.json 2> $p/compare_s0.err; echo "compare rc $?"
  $PY - $p/compare_s0.json <<'PYC'
import json, sys
t = open(sys.argv[1]).read(); i = t.find('{')
d = json.loads(t[i:]) if i >= 0 else {}
print('VERDICT', d.get('verdict'))
for k, v in (d.get('fresh_id_learnability') or {}).items():
    print('  learn', k, {kk: v.get(kk) for kk in v if not isinstance(v.get(kk), (dict, list))})
for k, v in (d.get('comparisons') or {}).items():
    print('  cmp', k, {kk: v.get(kk) for kk in v if not isinstance(v.get(kk), (dict, list))})
for k in ('lookup_vs_fixed', 'dot_vs_early_fusion_in_distribution', 'uniform6_fixed_schedule_check'):
    if k in d: print(' ', k, json.dumps(d[k])[:600])
PYC
  tail -n 3 $p/compare_s0.err
else
  echo "compare waiting: not all four arms done"
fi
for f in $c/direct_*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'END|Error|Traceback' $f | tr '\n' ' ' | cut -c1-220)"; done
tmux ls 2>/dev/null | grep -E "dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
