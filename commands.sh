#1 +30+a
#th2-o35g-dot-r58read-20260102-a02
printf 'o35g read-only: R58 C6 s5 stationarity key numbers (core CKA 1-2, sublayer CKA mean, grad cos r1-r2 / r1-r3 truncated and shared); never signals a process\n'
date -u
b=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r58c6_20260101
for x in $b/stat/*.jsonl; do python3 -c "
import json,sys
for l in open('$x'):
  l=l.strip()
  if not l.startswith('{'): continue
  r=json.loads(l)
  sub=r.get('sublayer_in_cka_12',{}); at=[v for k,v in sub.items() if 'attn' in k]; ml=[v for k,v in sub.items() if 'mlp' in k]
  ci=r.get('core_in',{})
  c2=ci.get('2',ci.get(2,{})).get('cka_vs_1') if ci else None
  g=lambda k: round(r[k],3) if k in r and r[k] is not None else None
  print('$(basename $x)', 'core_cka12', round(c2,3) if c2 is not None else None, 'sub_attn', round(sum(at)/len(at),3) if at else None, 'sub_mlp', round(sum(ml)/len(ml),3) if ml else None,
    'cos_full', g('grad_cos_r1_r2'), g('grad_cos_r1_r3'), 'cos_trunc', g('grad_cos_trunc_r1_r2'), g('grad_cos_trunc_r1_r3'), 'shared', g('grad_cos_trunc_shared_r1_r2'), g('grad_cos_trunc_shared_r1_r3'))
"; done
