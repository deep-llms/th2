#1 +50+a
#th2-o35g-dot-r65stop-20260102-a02
printf 'o35g R65 stop part 2: the R65 queue had already started old-version workspace jobs fixed_single s1, lookup_2sched_sel s1, fixed_single s2 before it was stopped; stop exactly those three R65 sessions (council R57/59). Keeps R64 s0 (fixed_single, lookup_2sched_sel), R65 early_fusion results, R63 and the gpu guard. Also prints R64 s0 / R65 s2 summaries.\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
out=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r65p5c_20260102
p=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r64p5c_20260102
for tag in fixed_single lookup_2sched_sel; do for s in 1 2; do
  g=$(grep -E "^$tag s$s -> GPU [0-9]" $out/queue.log 2>/dev/null | tail -n 1 | sed -E 's/.*GPU ([0-9]).*/\1/')
  if [ -n "$g" ] && tmux has-session -t dot_r65_g$g 2>/dev/null; then tmux kill-session -t dot_r65_g$g && echo "stopped dot_r65_g$g ($tag s$s)"; fi
done; done
sleep 5
tmux ls 2>/dev/null | grep -E "dot_r6"
$PY - $p/runs $out/runs <<'PYX'
import json, os, sys, glob
for d in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(d, '*.json'))):
        try: r = json.load(open(f))
        except Exception as e: print(os.path.basename(f), 'unreadable'); continue
        fr = r.get('fresh_id_vs_freq_table', {}); fi = r.get('fresh_id', {}); ot = r.get('ood_rotated_test', {}); tr = r.get('train_sample_vs_freq_table', {})
        g = lambda x, k: (x.get(k) or {}).get('em_gain_pts')
        ad = fr.get('aux_head_diagnostics') or {}
        print('%s step %s train_s %s | train gain %s/%s | fresh gain %s/%s | fresh acc %s/%s | OOD %s/%s bidir %s | aux flux %s gstar %s' % (
            os.path.basename(f)[:-5], r.get('best_id_dev_step'), r.get('train_sec'), g(tr, 'forward'), g(tr, 'inverse'), g(fr, 'forward'), g(fr, 'inverse'),
            fi.get('acc_forward_pct'), fi.get('acc_inverse_pct'), ot.get('acc_forward_pct'), ot.get('acc_inverse_pct'), ot.get('acc_bidir_equal_mean_pct'),
            ad.get('inv_flux_cmp_acc_pct'), ad.get('inv_g_star_acc_pct')))
        sw = r.get('dev_all_6_schedules_sweep')
        if sw: print('  sweep', ' | '.join('%d %s f%.1f i%.1f' % (t['sched_idx'], '>'.join(t['schedule']), t['acc_fwd_pct'], t['acc_inv_pct']) for t in sw['all_6_dev_table']))
        if 'dot_self_modal_lookup_ood_test' in r:
            m = r['dot_self_modal_lookup_ood_test']; print('  self-modal', r.get('dot_modal_pair_ood_test'), {k: m.get(k) for k in ('acc_forward_pct', 'acc_inverse_pct')})
PYX
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
