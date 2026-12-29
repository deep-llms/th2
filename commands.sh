#1 +45+a
#th2-o35g-dot-r42check-20261230-a04
printf 'o35g read-only: verify the 18 stack-edu shards (resources/r42_stackedu_manifest.json); R40 P2 d1536 results (summary, downstream, loop dynamics); R41 H1 progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
$PY -I scripts/r36_verify.py --manifest resources/r42_stackedu_manifest.json --out $O/dot_o35g_r42check_20261229/verify_stackedu.json 2>&1 | tail -1
du -sh /mnt/local/_data/deep-llms_th2/dot_r42_data_20261229
p2=$O/dot_o35g_r40p2_20261229; h1=$O/dot_o35g_r41h1_20261229
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
for i in 0 1; do echo "P2 GPU $i: $(tail -3 $p2/direct_$i.log | tr '\n' ' ' | cut -c1-260)"; done
for a in m2b2 m6b2; do d=$p2/run/s4/${P}${a}_sph1_d1536_eqt_2x; ls $d 2>/dev/null | tr '\n' ' ' | cut -c1-300; echo; [ -f $d/summary.json ] && python3 -c "
import json
s = json.load(open('$d/summary.json'))
def walk(o, p=''):
    if isinstance(o, dict):
        for k, v in o.items(): yield from walk(v, p + '/' + k)
    elif isinstance(o, (int, float)): yield p, o
items = [(k, v) for k, v in walk(s) if any(t in k for t in ('depth', 'native', 'train_seconds', 'nll', 'r1', 'r4', 'r8', 'r16', 'r32'))]
print('$a', [(k[-40:], round(v, 4)) for k, v in items[:40]])" 2>&1 | cut -c1-1500; done
for a in m2b2 m6b2; do f=$p2/diag_$a.log; [ -f $f ] && { echo "== diag $a"; grep -E "^(edu|opc) " $f | python3 -c "
import sys, json
for l in sys.stdin:
    k, j = l.split(' ', 1); d = json.loads(j); lip = d['lip'][1:8]
    print(k, 'lip R2-8 %.3f' % (sum(lip) / len(lip)), 'nll', [round(x, 4) for x in d['nll'][:12]])"; }; done
for s in 4 5; do for t in m2b2 u38b2; do f=$h1/run/s$s/${P}${t}_sph1_cmpre_1x/progress.json; [ -f $f ] && echo "H1 s$s $t: $(tr -d '\n ' < $f | cut -c1-140)"; done; done
tmux ls | grep -E "dot_r4"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
