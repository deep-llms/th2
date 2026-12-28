#1 +30+a
#th2-o35g-dot-r37state-20261229-a05
printf 'o35g read-only: R37 D / CM progress and summaries, base / D evaluations so far, PTA progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
r=$O/dot_o35g_r37_20261229
for f in $r/direct_1.log $r/direct_6.log $r/direct2_0.log $r/direct2_5.log $r/direct_7.log; do echo "$(basename $f): $(tail -3 $f | tr '\n' ' ' | sed "s/$P//g" | cut -c1-200)"; done
for f in $r/run/s*/*/progress.json; do echo "$(echo $f | sed "s|$r/run/||; s|$P||") $(tr -d '\n ' < $f | cut -c1-140)"; done
for f in $r/run/s*/*/downstream_summary_r*.json; do echo "$(echo $f | sed "s|$r/run/||; s|$P||") $($PY -I -c "import json,sys; d=json.load(open(sys.argv[1]))['tasks']; print(' '.join(f'{t[:4]} {100*v[\"accuracy\"]:.2f}' for t,v in d.items()))" $f)"; done
for f in $r/run/s*/*/summary.json; do echo "$(echo $f | sed "s|$r/run/||; s|$P||") $($PY -I -c "
import json,sys; d=json.load(open(sys.argv[1])); n=d['nll']; print('train_s', round(d.get('train_seconds',0)), ' '.join(f'{k} {n[k]:.4f}' for k in ('r1','r2','r4','r8','r16','r32') if k in n))" $f)"; done
for s in 4 5; do for t in D CM; do f=$r/eval_s${s}_$t.log; [ -f $f ] && { echo "== eval s$s $t"; grep -E "^R[0-9]" $f | sed 's/nll_arithmetic_/a/g' | cut -c1-330; }; done; done
p=$O/dot_o35g_r34pta_20261228; for f in $p/run/s*/*/progress.json; do echo "$(echo $f | sed "s|$p/run/||; s|$P||") $(tr -d '\n ' < $f | cut -c1-120)"; done
tmux ls | grep -E "dot_r3"
for f in $p/run/s*/*/summary.json; do echo "PTA $(echo $f | sed "s|$p/run/||; s|$P||") $($PY -I -c "
import json,sys; d=json.load(open(sys.argv[1])); n=d['nll']; print('train_s', round(d.get('train_seconds',0)), ' '.join(f'{k} {n[k]:.4f}' for k in ('r1','r2','r4','r8','r16','r32') if k in n))" $f)"; done
for i in 2 3 4; do echo "PTA GPU $i: $(tail -2 $p/direct_$i.log | tr '\n' ' ' | cut -c1-200)"; done
