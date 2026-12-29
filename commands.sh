#1 +30+a
#th2-o35g-dot-r41read-20261229-a01
printf 'o35g read-only: R41 H2 fit / evaluation state, R41 H1 prepared data (manifest, report), P1 loop dynamics, P2 progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
h2=$O/dot_o35g_r41h2_20261229; p1=$O/dot_o35g_r40p1_20261229; p2=$O/dot_o35g_r40p2_20261229
D41=/mnt/local/_data/deep-llms_th2/dot_r41_data_20261229
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
for f in $h2/direct_s*.log; do echo "H2 $(basename $f): $(tail -2 $f | tr '\n' ' ' | cut -c1-200)"; done
for f in $h2/eval_s*.log; do echo "== $(basename $f)"; grep -E "^R[0-9]|Error|Traceback" $f | sed 's/nll_arithmetic_/a/g' | cut -c1-200; done
echo "== H1 data: $(tail -2 $O/dot_o35g_r41prep_20261229/r41prep.log | tr '\n' ' ' | cut -c1-200)"; python3 -c "import json;m=json.load(open('$D41/manifest.json'));print({k:v for k,v in m['files'].items() if 'train' in k})" 2>&1 | cut -c1-600
for f in $p1/diag_s*.log; do echo "== $(basename $f)"; grep -E "^(edu|opc) |Error|Trace" $f | cut -c1-400; done
for a in m2b2 m6b2; do f=$p2/run/s4/${P}${a}_sph1_d1536_eqt_2x/progress.json; [ -f $f ] && echo "P2 $a: $(tr -d '\n ' < $f | cut -c1-140)"; done
tmux ls | grep -E "dot_r4"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
