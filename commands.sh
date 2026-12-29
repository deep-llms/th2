#1 +45+a
#th2-o35g-dot-r38bstop-20261229-a01
printf 'o35g (R38b rule, cancel-offgoal-runs pre-authorised): DC-CM fails gate 1 on s4 (code / math NLL R4-R6 -0.0005 vs CM; the gate needs <= -0.010 on all three seeds), so the DC-CM s6 job cannot change the verdict; stop ONLY my own session dot_r38b_7 (DC-CM s6), check that no DC-CM s6 process is left (read-only listing); R39 state; nothing else is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
if tmux has-session -t dot_r38b_7 2>/dev/null; then tmux kill-session -t dot_r38b_7 && echo "stopped my session dot_r38b_7"; else echo "no session dot_r38b_7"; fi
sleep 20
echo "DC-CM s6 processes left (should be none):"; ps -eo pid,etime,args | grep -E "job 6:.*tr_m2b2_sph1_dc_r37CM_ft|s6/.*dc_r37CM_ft" | grep -v grep | cut -c1-160
r=$O/dot_o35g_r39_20261229
for i in 0 1 5 6; do echo "R39 GPU $i: $(tail -3 $r/direct_$i.log | tr '\n' ' ' | cut -c1-200)"; done
for f in $r/eval_s*.log; do echo "== $(basename $f): $(grep -cE '^R[0-9]' $f) depths; $(grep -E '^R(5|6):' $f | tr '\n' ' ' | cut -c1-260)"; done
tmux ls | grep -E "dot_r3"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
