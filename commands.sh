#1 +40+a
#th2-o35g-dot-r38read-20261229-a01
printf 'o35g read-only: R38 answer-loss pilot state / evaluations (A / B s4 / s5, CM sources), R38b progress, and a small pack of the R38 eval outputs (json / npz) for export; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
r=$O/dot_o35g_r38_20261229
b=$O/dot_o35g_r38b_20261229
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
for i in 0 1 5 6 7; do echo "GPU $i: $(tail -3 $r/direct_$i.log | tr '\n' ' ' | cut -c1-220)"; done
for f in $r/train_s*_*.log; do echo "== $(basename $f): $(grep -c '"step"' $f) logs; $(tail -1 $f | cut -c1-260)"; done
for f in $r/eval38_s*_*.log; do echo "== $(basename $f)"; grep -E "^R[0-9]|Error|Traceback" $f | cut -c1-260; done
for f in $r/eval37_s*_*.log; do echo "== $(basename $f)"; grep -E "^R[0-9]|Error|Traceback" $f | sed 's/nll_arithmetic_/a/g' | cut -c1-300; done
python3 -c "import json;r=json.load(open('/mnt/local/_data/deep-llms_th2/dot_r38_data_20261229/report.json'));print({k:(v if k in ('dropped','refs') else {kk:vv for kk,vv in v.items() if kk!='types'}) for k,v in r.items() if k!='source'})" | cut -c1-900
[ -d $r/eval ] && tar -czf $r/r38_eval_a01.tar.gz -C $r eval $(cd $r && ls run/s*/*/train_log.json 2>/dev/null) && ls -l $r/r38_eval_a01.tar.gz | cut -c25- && sha256sum $r/r38_eval_a01.tar.gz
for i in 2 3 4 7; do echo "R38b GPU $i: $(tail -2 $b/direct_$i.log | tr '\n' ' ' | cut -c1-200)"; done
for s in 4 5 6; do for a in dc_r37CM_ft r37CM_ft; do f=$b/run/s$s/${P}tr_m2b2_sph1_$a/progress.json; [ -f $f ] && echo "R38b s$s $a: $(cut -c1-160 $f)"; done; done
tmux ls | grep -E "dot_r38"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
