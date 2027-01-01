#1 +20+a
#th2-o35g-dot-r52chk-20260101-a01
printf 'o35g read-only: R52 timing / steps / dispatch, eqw2 path sweep; never signals a process\n'
date -u
d=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r52wca_20260101
cat $d/queue.log; grep -v Warn $d/timing.log 2>/dev/null | grep -E "mean|steps|_WCA|timing on" | cut -c60-200
cat $d/sweep.log 2>/dev/null
for s in 4 5; do f=$d/ev/sweep_eqw2_s$s.json; [ -f $f ] && python3 -c "
import json; r=json.load(open('$f')); m=r['meas']; print('SWEEP s$s', {k: round(m[k],4) for k in ('6','12','18')}, r.get('sweep'))"; done
for p in $d/run/s*/*/progress.json; do echo "$p: $(tr -d '\n ' < $p | cut -c1-110)"; done | sed "s|$d/run/||; s|dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_||"
for f in $d/direct_s*.log; do echo "$(basename $f): $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-300)"; done
tmux ls 2>/dev/null | grep -E "dot_r52"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
