#1 +20+a
#th2-o35g-dot-r61dotwm-20260102-a01
printf 'o35g R61 DOT-WM seeds s3/s4 (council R57/20-22): W (private operator blocks), A (shared blocks, same FLOPs), P (A widened to W params) with scripts/dotwm_pilot.py unchanged (d256, 20k steps, batch 128), queued on GPUs free of R58, then scripts/dotwm_fresh_eval.py (4096 fresh boards, same boards for W/A/P, paired bootstrap) per seed. Small pilot, no LM. Never signals a process.\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
out=$O/dot_o35g_r61dotwm_20260102
src=$out/src
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep -E "dot_r61"; cat $out/queue.log 2>/dev/null; exit 0; fi
[ -f scripts/dotwm_pilot.py ] && [ -f scripts/dotwm_env.py ] && [ -f scripts/dotwm_fresh_eval.py ] || { echo OLD_SRC; exit 0; }
mkdir -p "$src/scripts" "$out/runs"
cp scripts/dotwm_pilot.py scripts/dotwm_env.py scripts/dotwm_fresh_eval.py "$src/scripts/"
cat > $out/job.sh <<J
i=\$1; arm=\$2; s=\$3
cd $src
CUDA_VISIBLE_DEVICES=\$i OMP_NUM_THREADS=4 $PY -u scripts/dotwm_pilot.py --arm \$arm --seed \$s --steps 20000 --out $out/runs > $out/runs/log_\${arm}_s\${s}.txt 2>&1
echo "END \$arm s\$s rc \$? \$(date -u +%H:%M)"
J
cat > $out/queue.sh <<Q
cd $src
for jb in W:3 A:3 P:3 W:4 A:4 P:4; do
  arm=\${jb%%:*}; s=\${jb#*:}
  while true; do
    g=""
    for i in 0 1 2 3 4 5 6 7; do
      busy=0
      for ss in dot_r58_g\$i dot_r59_g\$i dot_r60_g\$i dot_r61_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
      if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then g=\$i; break; fi
    done
    [ -n "\$g" ] && break
    sleep 60
  done
  tmux new-session -d -s dot_r61_g\$g "bash $out/job.sh \$g \$arm \$s > $out/direct_\${arm}_s\$s.log 2>&1"
  echo "\$arm s\$s -> GPU \$g at \$(date -u +%H:%M)"
  sleep 30
done
while tmux ls 2>/dev/null | grep -q "^dot_r61_g"; do sleep 60; done
echo "R61 training done \$(date -u +%H:%M)"
for s in 3 4; do
  g=""
  for i in 7 6 5 4 3 2 1 0; do
    busy=0; tmux has-session -t dot_r58_g\$i 2>/dev/null && busy=1
    if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then g=\$i; break; fi
  done
  [ -z "\$g" ] && g=7
  CUDA_VISIBLE_DEVICES=\$g $PY -u scripts/dotwm_fresh_eval.py --seed \$s --dir $out/runs --out $out/runs/fresh_eval_s\$s.json > $out/runs/log_fresh_eval_s\$s.txt 2>&1
  echo "END fresh_eval s\$s rc \$? \$(date -u +%H:%M)"
done
Q
tmux new-session -d -s dot_r61_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 100
cat $out/queue.log
tmux ls 2>/dev/null | grep -E "dot_r5|dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
