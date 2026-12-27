#1 +150+a
#th2-o35g-dot-stop-step0-20261227-a01
printf 'o35g: stop my own tmux session dot_r26step0 (the remaining R26 step-0 evaluations no longer change the decision: chg0 on the donor s4 / s5 checkpoints moved quad by under 3 points, so the convergence-signal reading is closed) so the waiting pool helper can start the DCLM reruns; touches no other session or process\n'
date -u
tmux has-session -t dot_r26step0 2>/dev/null && tmux kill-session -t dot_r26step0 && echo STOPPED_dot_r26step0
sleep 120
tmux ls 2>&1 | head -12
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | wc -l
tail -20 /mnt/local/_outputs/deep-llms_th2/dot_o35g_poolstart_a02_20261227/helper.log 2>/dev/null | cut -c1-220
