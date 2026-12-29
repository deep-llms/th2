#1 +40+a
#th2-o35g-dot-r39read-20261229-a01
printf 'o35g read-only: R39 SBR / ASM training and evaluations, R38b downstream / r37_eval state, and a small pack (eval json / npz, downstream item files, train logs) for export; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
r=$O/dot_o35g_r39_20261229
b=$O/dot_o35g_r38b_20261229
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_m2b2_sph1
for i in 0 1 5 6; do echo "R39 GPU $i: $(tail -4 $r/direct_$i.log | tr '\n' ' ' | cut -c1-260)"; done
for f in $r/train_s*_*.log; do echo "== $(basename $f): $(grep -E 'R39 load' $f | cut -c1-120) | $(tail -1 $f | cut -c1-200)"; done
for f in $r/eval_s*.log; do echo "== $(basename $f)"; grep -E "^R[0-9]|Error|Traceback" $f | cut -c1-200; done
for i in 2 3 4 7; do echo "R38b GPU $i: $(tail -3 $b/direct_$i.log | tr '\n' ' ' | cut -c1-260)"; done
for f in $b/eval_s*.log; do echo "== $(basename $f)"; grep -E "^R[0-9]|Error|Traceback" $f | sed 's/nll_arithmetic_/a/g' | cut -c1-330; done
cd $O && tar -czf $r/r39_pack_a01.tar.gz $(ls -d dot_o35g_r39_20261229/eval 2>/dev/null) $(ls dot_o35g_r39_20261229/run/s*/*/train_log.json 2>/dev/null) $(ls -d dot_o35g_r38b_20261229/eval 2>/dev/null) $(ls dot_o35g_r38b_20261229/run/s*/*/downstream_items*.npz dot_o35g_r38b_20261229/run/s*/*/summary.json 2>/dev/null) $(ls dot_o35g_r37_20261229/run/s[45]/${P}_r37CM_ft/downstream_items*.npz dot_o35g_r37_20261229/run/s[45]/${P}_r37CM_ft/summary.json 2>/dev/null) $(ls -d dot_o35g_r38_20261229/eval dot_o35g_r39diag_20261229/res 2>/dev/null) && ls -l $r/r39_pack_a01.tar.gz | cut -c25- && sha256sum $r/r39_pack_a01.tar.gz
tmux ls | grep -E "dot_r3"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
