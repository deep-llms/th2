#1 +20+a
#th2-o35g-dot-r60read-20260101-a01
printf 'o35g read-only: R60 P5 n480k results (lookup / fixed 8 / early_fusion) + fresh-ID diagnostics; never signals a process\n'
date -u
o=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r60p5data_20260101
for a in lookup_2sched fixed_single early_fusion; do
  j=$o/runs/${a}_s0.json; g=$o/runs/diag_${a}_s0.json
  [ -f $j ] && python3 -c "
import json; d=json.load(open('$j'))
pr=lambda k: {q: round(d[k][q],2) for q in ('acc_forward_pct','acc_inverse_pct','acc_bidir_equal_mean_pct')}
print('R60 $a', 'params', d['n_params'], 'best_step', d.get('best_id_dev_step'), 'train_sec', round(d.get('train_sec',0)), 'n_train', d.get('train_hparams',{}).get('n_train'))
for k in ('id_dev','ood_rotated_dev','id_test','ood_rotated_test'): print('  ', k, pr(k))
print('   curve', [(c['step'], c['loss'], c['id_dev_bidir_pct'], c['ood_dev_bidir_pct']) for c in d['learning_curve']])
"
  [ -f $g ] && python3 -c "
import json; d=json.load(open('$g'))
for k,v in d.items():
  if isinstance(v,dict) and 'all' in v:
    print('  DIAG', k, 'all', v['all'])
    for c,r in v.items():
      if c!='all': print('     ', c, {q: r[q] for q in ('ce_model','ce_freq','em_model','em_freq_majority') if q in r}, {q: r[q] for q in r if q.startswith('c') and q.endswith(('model','freq')) and q[:2] in ('c1','c2')})
"
  tail -n 3 $o/runs/log_diag_${a}_s0.txt 2>/dev/null | cut -c1-200
done
tmux ls 2>/dev/null | grep -E "dot_r5|dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
