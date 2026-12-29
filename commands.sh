#1 +30+a
#th2-o35g-dot-r41read-20261229-a03
printf 'o35g read-only: R41 H2 evaluations (r37_eval, loop dynamics), H1 queue / progress, P2 progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
h2=$O/dot_o35g_r41h2_20261229; h1=$O/dot_o35g_r41h1_20261229; p2=$O/dot_o35g_r40p2_20261229
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
for f in $h2/direct_s*.log; do echo "H2 $(basename $f): $(tail -2 $f | tr '\n' ' ' | cut -c1-200)"; done
for f in $h2/eval_s*.log; do echo "== $(basename $f)"; grep -E "^R[0-9]|Error|Traceback" $f | awk '{printf "%s fm %s opc %s cio %s edu %s pairs %s crux %s\n", $1, $3, $7, $11, $15, $21, $27}' | cut -c1-160; done
for f in $h2/diag_s*.log; do echo "== $(basename $f)"; grep -E "^(edu|opc) " $f | python3 -c "
import sys, json
for l in sys.stdin:
    k, j = l.split(' ', 1); d = json.loads(j); lip = d['lip'][1:8]
    print(k, 'lip R2-8 mean %.3f' % (sum(lip) / len(lip)), 'delta', [round(x, 4) for x in d['delta'][:8]])"; done
echo "== H1 queue: $(cat $h1/queue.log | tr '\n' ' ')"
for s in 4 5; do for t in m2b2 u38b2; do f=$h1/run/s$s/${P}${t}_sph1_cmpre_1x/progress.json; [ -f $f ] && echo "H1 s$s $t: $(tr -d '\n ' < $f | cut -c1-140)"; done; done
for a in m2b2 m6b2; do f=$p2/run/s4/${P}${a}_sph1_d1536_eqt_2x/progress.json; [ -f $f ] && echo "P2 $a: $(tr -d '\n ' < $f | cut -c1-140)"; done
tmux ls | grep -E "dot_r4"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
