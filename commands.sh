#1 +40+a
#th2-o35g-dot-r61read-20260102-a06
printf 'o35g read-only: R61 / R62 DOT-WM s3-s4 progress and fresh evals, R63 C6 s6 queue; never signals a process\n'
date -u
o=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r61dotwm_20260102
c=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r63c6s6_20260102
cat $o/queue.log 2>/dev/null; cat /mnt/local/_outputs/deep-llms_th2/dot_o35g_r62pbal_20260102/queue.log 2>/dev/null
for f in $o/runs/log_*_s*.txt; do [ -f $f ] && echo "$(basename $f): $(tail -n 1 $f | cut -c1-110)"; done
for s in 3 4; do for f in $o/runs/fresh_eval_s$s.json $o/runs/fresh_eval_q_s$s.json; do [ -f $f ] && python3 -c "
import json; d=json.load(open('$f')); print('$(basename $f)', d['em'].get('L8'), {k:v for k,v in d['diff'].items() if k.startswith('L8_W-')})"; done; done
for f in $o/runs/log_fresh_eval*_s*.txt; do [ -f $f ] && echo "$(basename $f): $(tail -n 2 $f | tr "\n" " " | cut -c1-160)"; done
cat $c/queue.log 2>/dev/null
for f in $c/direct_*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'END|Error|Traceback' $f | tr '\n' ' ' | cut -c1-200)"; done
for p in $c/run/s*/*/progress.json; do echo "$(basename $(dirname $p)): $(tr -d '\n ' < $p | cut -c1-80)"; done | sed 's|dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_||'
tmux ls 2>/dev/null | grep -E "dot_r5|dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
