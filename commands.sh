#1 +40+a
#th2-o35g-dot-r30stop-20261228-a01
printf 'o35g (council R30 / R33 rule; cancel-offgoal-runs pre-authorised): DC-full fails the registered downstream gate (pooled 3-task r8 -0.51 [-0.94, -0.05]), DC-DOT closed on the LM; stop ONLY my own DC-shared s4 control (tmux dot_r31w_7), list any process left (read-only); the timing runs finish as they are; nothing else is touched\n'
date -u
if tmux has-session -t dot_r31w_7 2>/dev/null; then tmux kill-session -t dot_r31w_7 && echo "stopped my session dot_r31w_7"; else echo "no session dot_r31w_7"; fi
sleep 20
echo "DC-shared processes left (should be none):"; ps -eo pid,etime,args | grep -E "tr_m2b2_sph1_dcsh_eqt_2x" | grep -v grep | cut -c1-160
tmux ls 2>/dev/null
for i in 0 1; do echo "timing GPU $i: $(tail -1 /mnt/local/_outputs/deep-llms_th2/dot_o35g_r33timing_20261228/log_$i.txt 2>/dev/null | cut -c1-120)"; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
