#1 +40+a
#th2-o35g-dot-r39read-20261229-a02
printf 'o35g read-only: R39 SBR / ASM evaluations (R1-R6, link off, R38-A rescored on the full sets) and a pack for export; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
r=$O/dot_o35g_r39_20261229
for i in 0 1 5 6; do echo "R39 GPU $i: $(tail -4 $r/direct_$i.log | tr '\n' ' ' | cut -c1-260)"; done
for f in $r/eval_s*.log; do echo "== $(basename $f)"; grep -E "^R[0-9]|Error|Traceback" $f | cut -c1-200; done
cd $O && tar -czf $r/r39_pack_a02.tar.gz dot_o35g_r39_20261229/eval $(ls dot_o35g_r39_20261229/run/s*/*/train_log.json 2>/dev/null) && ls -l $r/r39_pack_a02.tar.gz | cut -c25- && sha256sum $r/r39_pack_a02.tar.gz
tmux ls | grep -E "dot_r3"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
