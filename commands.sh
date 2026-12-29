#1 +30+a
#th2-o35g-dot-r41read-20261230-a06
printf 'o35g read-only: R41 H1 evaluations (r37_eval CMNLL / pairs / CRUXEval, loop dynamics), s5 summaries and stage state; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2; h1=$O/dot_o35g_r41h1_20261229
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
for f in $h1/direct_s*.log; do echo "$(basename $f): $(tail -3 $f | tr '\n' ' ' | cut -c1-240)"; done
for f in $h1/eval_s*.log; do echo "== $(basename $f)"; grep -E "^R[0-9]|Error|Traceback" $f | awk '{printf "%s fm %s opc %s cio %s edu %s pairs_test %s crux_em %s\n", $1, $3, $7, $11, $15, $21, $25}' | cut -c1-150; done
for f in $h1/diag_s*.log; do echo "== $(basename $f)"; grep -E "^(edu|opc|finemath) " $f | python3 -c "
import sys, json
for l in sys.stdin:
    k, j = l.split(' ', 1); d = json.loads(j); lip = d['lip'][1:8]
    print(k, 'lip R2-8 %.3f' % (sum(lip) / len(lip)), 'delta', [round(x, 4) for x in d['delta'][:9]], 'kl', [round(x, 4) for x in d['kl_next'][:8]])"; done
for s in 5; do for t in m2b2 u38b2; do f=$h1/run/s$s/${P}${t}_sph1_cmpre_1x/progress.json; [ -f $f ] && echo "H1 s$s $t: $(tr -d '\n ' < $f | cut -c1-120)"; done; done
for t in m2b2 u38b2; do d=$h1/run/s5/${P}${t}_sph1_cmpre_1x; [ -f $d/summary.json ] && python3 -c "
import json; s = json.load(open('$d/summary.json')); n = s.get('nll', {})
print('s5 $t train_s', round(s.get('train_seconds', 0)), {k: round(v, 4) for k, v in n.items()})" 2>&1 | cut -c1-300; done
tmux ls | grep -E "dot_r4"
