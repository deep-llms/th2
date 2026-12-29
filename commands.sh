#1 +30+a
#th2-o35g-dot-r40read-20261229-a03
printf 'o35g read-only: R40 P1 fit / downstream state and DCLM NLL by depth, SVL loop dynamics, P2 progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
b=$O/dot_o35g_r40b_20261229; p1=$O/dot_o35g_r40p1_20261229; p2=$O/dot_o35g_r40p2_20261229
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
for s in 4 5 6; do echo "P1 s$s: $(tail -3 $p1/direct_s$s.log 2>/dev/null | tr '\n' ' ' | cut -c1-240)"; d=$p1/run/s$s/${P}m2b2_sph1_r37CMdeep_ft; [ -f $d/summary.json ] && python3 -c "
import json;s=json.load(open('$d/summary.json'));v=s.get('values',s.get('measurement',{}))
print('   train_s', round(s.get('train_seconds',0)), {k:round(float(x),4) for k,x in (v.items() if isinstance(v,dict) else []) if isinstance(x,(int,float))})" 2>&1 | cut -c1-500; done
for f in $b/diag_s*.log; do echo "== $(basename $f)"; grep -E "^(edu|opc|finemath) |Error|Trace" $f | cut -c1-600; done
for a in m2b2 m6b2; do f=$p2/run/s4/${P}${a}_sph1_d1536_eqt_2x/progress.json; [ -f $f ] && echo "P2 $a: $(tr -d '\n ' < $f | cut -c1-140)"; done
tmux ls | grep -E "dot_r4"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
