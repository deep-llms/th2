#1 +20+a
#th2-o35g-dot-r59read-20260101-a01
printf 'o35g read-only: R59 P5 diagnostic results (lookup / fixed 8 / early_fusion), R60 queue state, R58 progress; never signals a process\n'
date -u
o=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r59p5diag_20260101
r=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r58c6_20260101
r60=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r60p5data_20260101
echo '--- R60 ---'; cat $r60/queue.log 2>/dev/null; tail -n 3 $r60/prep.log 2>/dev/null | cut -c1-200; ls -la $o/cache 2>/dev/null | tail -4
for f in $r60/direct_*.log; do [ -f $f ] && echo "$(basename $f): $(tr '\n' ' ' < $f | cut -c1-200)"; done
echo '--- R59 ---'
cat $o/queue.log 2>/dev/null
for f in $o/direct_*.log; do echo "$(basename $f): $(grep -E 'END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-260)"; done
for a in lookup_2sched fixed_single early_fusion; do
  j=$o/runs/${a}_s0.json
  if [ -f $j ]; then python3 -c "
import json; d=json.load(open('$j'))
pr=lambda k: {q: round(d[k][q],2) for q in ('acc_forward_pct','acc_inverse_pct','acc_bidir_equal_mean_pct')}
print('R59 $a', 'params', d['n_params'], 'best_step', d.get('best_id_dev_step'), 'train_sec', round(d.get('train_sec',0)))
for k in ('id_dev','ood_rotated_dev','id_test','ood_rotated_test'): print('  ', k, pr(k))
print('   maj', d.get('id_dev_majority_baselines'))
print('   curve', [(c['step'], c['loss'], c['id_dev_bidir_pct'], c['ood_dev_bidir_pct']) for c in d['learning_curve']])
for k in ('forced_checks','inconclusive_flags','verdict'):
  if k in d: print('  ', k, str(d[k])[:400])
"; else echo "R59 $a: no json yet"; tail -n 4 $o/runs/log_${a}_s0.txt 2>/dev/null | cut -c1-220; fi
done
for p in $r/run/s*/*/progress.json; do echo "$(basename $(dirname $p)): $(tr -d '\n ' < $p | cut -c1-110)"; done | sed 's|dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_||'
tmux ls 2>/dev/null | grep -E "dot_r5"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
