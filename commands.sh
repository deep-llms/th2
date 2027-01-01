#1 +40+a
#th2-o35g-dot-r64read-20260102-a01
printf 'o35g read-only: R64 P5prime s0 queue/progress, R62 Q s4 fresh eval, R63 C6 s6 ends; never signals a process\n'
date -u
p=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r64p5c_20260102
o=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r61dotwm_20260102
c=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r63c6s6_20260102
cat $p/queue.log 2>/dev/null; tail -n 2 $p/log_prep.txt 2>/dev/null | cut -c1-200
for f in $p/runs/log_*_s0.txt; do [ -f $f ] && echo "$(basename $f): $(grep -vE '^\s*$' $f | tail -n 1 | cut -c1-220)"; done
for f in $p/direct_*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'END|Error|Traceback' $f | tr '\n' ' ' | cut -c1-200)"; done
for f in $o/runs/fresh_eval_q_s4.json $o/runs/fresh_eval_s4.json; do [ -f $f ] && python3 -c "
import json; d=json.load(open('$f')); print('$(basename $f)', d['em'].get('L8'), {k:v for k,v in d['diff'].items() if k.startswith('L8_W-')})"; done
tail -n 2 /mnt/local/_outputs/deep-llms_th2/dot_o35g_r62pbal_20260102/queue.log 2>/dev/null
cat $c/queue.log 2>/dev/null | tail -n 3
for f in $c/direct_*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'END|Error|Traceback' $f | tr '\n' ' ' | cut -c1-200)"; done
for p2 in $c/run/s*/*/progress.json; do echo "$(basename $(dirname $p2)): $(tr -d '\n ' < $p2 | cut -c1-80)"; done | sed 's|dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_||'
tmux ls 2>/dev/null | grep -E "dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
