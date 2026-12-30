#1 +20+a
#th2-o35g-dot-r45read-20261230-a01
printf 'o35g read-only: R43 stage state (s4 / s5) and summaries; R45 timing, locked steps and queue; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
a=$O/dot_o35g_r43_20261230
for f in $a/direct_s*_m2b2.log; do echo "$f: $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-400)"; done
for s in 4 5; do d=$a/run/s$s/${P}m2b2_sph1_dcfu_cmpre_1x; echo "R43 s$s progress $(head -c 160 $d/progress.json 2>/dev/null)"; [ -f $d/summary.json ] && python3 -c "import json; d=json.load(open('$d/summary.json')); print('R43 s$s train_s', round(d.get('train_seconds',0)), {k: round(v,4) for k,v in sorted(d.get('nll',{}).items())})"; done
ls $a/eval/s*/m2b2 2>/dev/null | head; tail -3 $a/eval_s4_m2b2.log 2>/dev/null; tail -3 $a/eval_s5_m2b2.log 2>/dev/null
b=$O/dot_o35g_r45_20261230
cat $b/timing.log 2>/dev/null | tail -6; cat $b/queue.log 2>/dev/null
grep -o "r45='[a-z]*', steps=[0-9]*" $b/src/efficient_llm/warm_order/loop_screen.py
tmux ls 2>/dev/null | grep -E "dot_r43|dot_r45"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
