#1 +60+a
#th2-o35g-dot-r69read-20260102-a03
printf 'o35g read-only: R67 compare_s4.json; R69 P1c s1/s2 train a2 + compare_heal per DOT arm + locked secondaries (CPU); R68 progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
p=$O/dot_o35g_r67lmcompose_20260102
tail -n 3 $p/queue.log
python3 -c "
import json
d=json.load(open('$p/compare_s4.json'))
def walk(x,pre='',dep=0):
  if dep>4: return
  if isinstance(x,dict):
    for k,v in x.items():
      if isinstance(v,(dict,list)): print(pre+k+':'); walk(v,pre+'  ',dep+1)
      else: print(pre+k,'=',v)
  elif isinstance(x,list):
    if len(x)<=8 and all(not isinstance(i,(dict,list)) for i in x): print(pre+str(x))
    else:
      for i in x[:12]: walk(i,pre+'- ',dep+1)
walk(d)
" 2>&1 | head -n 160
tail -n 3 $p/compare_s4.err 2>/dev/null
b=$O/dot_o35g_r69p1c_20260102; R=$b/runs
tail -n 6 $b/queue.log
for f in $R/train_*_s[12]_ft20k.json; do python3 -c "
import json; d=json.load(open('$f'))
if d['arm']=='joint_oracle_d6': print('$(basename $f)', 'oracle', d['joint_composed_d6_test']['single_em'])
else: print('$(basename $f)', d['specialist_A_3step_single_em'], d['specialist_B_3step_single_em'], d['specialists_ge_85_single_em'])"; done
for f in $R/compare_heal_*_s[12].json; do python3 -c "
import json; d=json.load(open('$f')); p=d['primary_auc_comparison']; v=d['task_validity']
print('$(basename $f)', 'label', d['seed_label'], 'equiv', d.get('near_equivalent_within_1p5_auc'), 'valid', v['all_valid'], 'rival', p['strongest_dense_arm'], 'dot_auc', p['dot_auc_0_500'], 'rival_auc', p['strongest_dense_auc_0_500'], 'diff', p['dot_minus_strongest_dense_auc_pts'], p['paired_bootstrap_ci95_pts'], 'mid', p['midpoint_vs_strongest_dense'], 'dec', v['max_decode_reencode_paired_em'], 'pre', v['max_pre_midpoint_paired_em'])
ls=d['lr_selection_by_arm']
for a,x in ls.items(): print('   ', a, 'lr*', x['lr_star_cal'], 'test_auc', x['test_auc_0_500'], 'em@', {k.split('_')[1]:v for k,v in (x.get('test_paired_em_by_step') or {}).items() if k.split('_')[1] in ('300','500','700','1000')})
"; done
for s in 1 2; do $PY -I scripts/p1c_secondary.py --runs $R --seed $s --out $R/secondary_s$s.json 2>&1 | tail -n 5 | cut -c1-400; done
d=$O/dot_o35g_r68d2cap2_20260102
for q in $d/run/s6/*/progress.json; do [ -f $q ] && echo "$(basename $(dirname $q) | sed 's/.*parsched_//'): $(tr -d '\n ' < $q | cut -c1-80)"; done
tmux ls 2>/dev/null | grep -E "dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
