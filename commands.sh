#1 +30+a
#th2-o35g-dot-r40read-20261229-a01
printf 'o35g read-only: R40 d1536 step times, SVL / P1 progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
b=$O/dot_o35g_r40b_20261229; p1=$O/dot_o35g_r40p1_20261229
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_m2b2_sph1
echo "== timing: $(tail -2 $b/direct_0.log | tr '\n' ' ')"; cat $b/timing_d1536.json 2>/dev/null | head -c 1500; echo; tail -4 $b/timing.log | cut -c1-300
for i in 5 6; do echo "SVL GPU $i: $(tail -3 $b/direct_$i.log | tr '\n' ' ' | cut -c1-200)"; done
for f in $b/train_s*_svl.log; do echo "== $(basename $f): $(grep 'R39 load' $f | cut -c1-90) | $(tail -1 $f | cut -c1-160)"; done
for f in $b/eval_s*_svl*.log; do echo "== $(basename $f)"; grep -E "^R[0-9]|Error|Traceback" $f | cut -c1-200; done
echo "P1 s6: $(cat $b/p1s6.log 2>/dev/null | tr '\n' ' ')"
for s in 4 5 6; do f=$p1/run/s$s/${P}_r37CMdeep_ft/progress.json; [ -f $f ] && echo "P1 s$s: $(tr -d '\n ' < $f | cut -c1-160)"; done
tmux ls | grep -E "dot_r4"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
