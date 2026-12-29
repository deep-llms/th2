#1 +30+a
#th2-o35g-dot-r41read-20261230-a04
printf 'o35g read-only: R41 H1 s4 fit summaries (DCLM NLL by depth), stage / evaluation state, s5 progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2; h1=$O/dot_o35g_r41h1_20261229
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
for f in $h1/direct_s*.log; do echo "$(basename $f): $(tail -3 $f | tr '\n' ' ' | cut -c1-220)"; done
for s in 4 5; do for t in m2b2 u38b2; do d=$h1/run/s$s/${P}${t}_sph1_cmpre_1x; [ -f $d/summary.json ] && python3 -c "
import json
s = json.load(open('$d/summary.json'))
n = s.get('nll', {}); print('s$s $t', 'train_s', round(s.get('train_seconds', 0)), {k: round(v, 4) for k, v in n.items()})" 2>&1 | cut -c1-400; [ -f $d/progress.json ] && echo "   progress $(tr -d '\n ' < $d/progress.json | cut -c1-120)"; done; done
for f in $h1/eval_s*.log; do echo "== $(basename $f)"; grep -E "^R[0-9]|Error|Traceback" $f | awk '{printf "%s fm %s opc %s cio %s edu %s pairs %s\n", $1, $3, $7, $11, $15, $21}' | cut -c1-140; done
tmux ls | grep -E "dot_r4"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
