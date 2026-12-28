#1 +30+a
#th2-o35g-dot-r37read-20261229-a01
printf 'o35g read-only: R37 CM evaluations (all depths), the PTA downstream progress, and a small pack of the R37 eval outputs (json / npz) for export; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
r=$O/dot_o35g_r37_20261229
for i in 0 5; do echo "GPU $i: $(tail -2 $r/direct2_$i.log | tr '\n' ' ' | cut -c1-200)"; done
for s in 4 5; do echo "== eval s$s CM"; grep -E "^R[0-9]" $r/eval_s${s}_CM.log | sed 's/nll_arithmetic_/a/g' | cut -c1-420; done
tar -czf $r/r37_eval_a01.tar.gz -C $r eval && ls -l $r/r37_eval_a01.tar.gz | cut -c25- && sha256sum $r/r37_eval_a01.tar.gz
p=$O/dot_o35g_r34pta_20261228; for i in 2 3 4; do echo "PTA GPU $i: $(tail -2 $p/direct_$i.log | tr '\n' ' ' | cut -c1-200)"; done
tmux ls | grep -E "dot_r3"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
