#1 +20+a
#th2-o35g-dot-r54read-20260101-a02
printf 'o35g read-only: R52 end / evals, R54 queue (latency, P7, gate); never signals a process\n'
date -u
d=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r52wca_20260101
o=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r54_20260101
P0=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
for p in $d/run/s*/*/progress.json; do echo "$p: $(tr -d '\n ' < $p | cut -c1-120)"; done | sed "s|$d/run/||; s|$P0||"
for f in $d/direct_s*.log; do echo "$(basename $f): $(grep -E 'END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-260)"; done
ls $d/run/s4/${P0}wca_a1_eqw2/ 2>/dev/null | head -30; ls $d/ev/ 2>/dev/null
for s in 4 5; do for k in a0 a1 a2 a3p; do f=$d/ev/wca_s${s}_$k.json; [ -f $f ] && python3 -c "
import json; m=json.load(open('$f'))['meas']; print('WCA s$s $k', {q: round(m[q],4) for q in ('6','12','18','9:135','9:315','9:024','9:204') if q in m})"; done; done
cat $o/queue.log 2>/dev/null
grep -E "lambda|ms" $o/ev/latency.log 2>/dev/null | grep -v Warn | tail -5 | cut -c1-200
[ -f $o/ev/gate.log ] && cat $o/ev/gate.log | cut -c1-400
for s in 4 5; do [ -f $o/ev/p7_s$s.json ] && python3 -c "
import json; r=json.load(open('$o/ev/p7_s$s.json')); print('P7 s$s delta', {k: round(v,4) for k,v in r['delta'].items()}, 'ci', {k: [round(x,4) for x in v] for k,v in r['ci95'].items()}, 'gate', r['gate'], 'acc', r['top1_acc'])"; done
tail -n 3 $o/ev/p7_s4.log 2>/dev/null | cut -c1-200
tmux ls 2>/dev/null | grep -E "dot_r5"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
