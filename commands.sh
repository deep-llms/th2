#1 +40+a
#th2-o35g-dot-r63read-20260102-a01
printf 'o35g read-only: R63 C6 s6 results (summary NLL, downstream, r39 lip/delta, stationarity key numbers), R66 job ends, R67 queue + step A, R68 progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P0=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
b=$O/dot_o35g_r63c6s6_20260102
for f in $b/direct_s*.log; do echo "$(basename $f): $(grep -E 'END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-300)"; done
for d in $b/run/s6/*/; do [ -f $d/summary.json ] && python3 -c "import json; d=json.load(open('$d/summary.json')); print('SUM $(basename $d | sed s/$P0//) train_s', round(d.get('train_seconds',0)), {k: round(v,4) for k,v in sorted(d.get('nll',{}).items())})"; done
for d in $b/run/s6/*/; do for r in "" _r4 _r8; do [ -f $d/downstream_summary$r.json ] && echo "DS$r $(basename $d | sed s/$P0//) $(tr -d '\n ' < $d/downstream_summary$r.json | cut -c120-460)"; done; done
for x in $b/diag/s6/*/r39_contraction.json; do [ -f $x ] && python3 -c "
import json; d=json.load(open('$x')); r=d.get('results',d)
for s in ('edu','opc'):
  v=r.get(s) if isinstance(r,dict) else None
  if v: print('R39', '$x'.split('/')[-2], s, 'lip', [round(a,3) for a in v['lip'][:10]], 'delta', [round(a,3) for a in v['delta'][:10]])
"; done
for x in $b/stat/*.jsonl; do python3 -c "
import json
for l in open('$x'):
  l=l.strip()
  if not l.startswith('{'): continue
  r=json.loads(l); ci=r.get('core_in',{}); c2=ci.get('2',ci.get(2,{})).get('cka_vs_1') if ci else None
  g=lambda k: round(r[k],3) if k in r and r[k] is not None else None
  print('STAT $(basename $x)', 'core_cka12', round(c2,3) if c2 is not None else None, 'cos_trunc', g('grad_cos_trunc_r1_r2'), g('grad_cos_trunc_r1_r3'), 'shared', g('grad_cos_trunc_shared_r1_r2'))
"; done
for x in $b/stat/*.err; do [ -s $x ] && { echo "-- $(basename $x)"; grep -E "Error|Traceback" $x | tail -2 | cut -c1-200; }; done
o=$O/dot_o35g_r66lmbase_20260102
for f in $o/direct_s*.log; do echo "$(basename $f): $(grep -E 'END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-300)"; done
o=$O/dot_o35g_r67lmcompose_20260102
cat $o/queue.log 2>/dev/null | tail -20
for f in $o/direct_*.log; do echo "$(basename $f): $(grep -E 'END|Error|Traceback|Killed|DONE' $f | tr '\n' ' ' | cut -c1-300)"; done
for f in $o/log_*.txt; do [ -f $f ] && echo "$(basename $f): $(tail -n 1 $f | cut -c1-160)"; done
o=$O/dot_o35g_r68d2cap2_20260102
for f in $o/direct_*.log; do echo "$(basename $f): $(grep -E 'END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-300)"; done
for f in $o/run/s6/*/progress.json; do [ -f $f ] && echo "$(basename $(dirname $f) | sed s/$P0//): $(cut -c1-110 $f)"; done
tmux ls 2>/dev/null | grep -E "dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
