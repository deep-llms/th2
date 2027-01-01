#1 +40+a
#th2-o35g-dot-r62pbal-20260102-a01
printf 'o35g R62 DOT-WM P_bal (arm Q: 2 shared blocks, 22 heads x 64 + FFN 4224 = W attention + FFN params, 11.37M; council R57/26 agy + R57/27 Codex) s3/s4, 20k steps, queued on GPUs free of R58/R61; after R61 training ends, fresh eval W/A/P/Q per seed on 4096 boards. Never signals a process.\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
r61=$O/dot_o35g_r61dotwm_20260102
out=$O/dot_o35g_r62pbal_20260102
src=$out/src
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep -E "dot_r62"; cat $out/queue.log 2>/dev/null; exit 0; fi
grep -q "Q_DATTN" scripts/dotwm_pilot.py && grep -q "reenc_at_step4_L8" scripts/dotwm_fresh_eval.py || { echo OLD_SRC; exit 0; }
mkdir -p "$src/scripts"
cp scripts/dotwm_pilot.py scripts/dotwm_env.py scripts/dotwm_fresh_eval.py "$src/scripts/"
cat > $out/job.sh <<J
i=\$1; s=\$2
cd $src
CUDA_VISIBLE_DEVICES=\$i OMP_NUM_THREADS=4 $PY -u scripts/dotwm_pilot.py --arm Q --seed \$s --steps 20000 --out $r61/runs > $r61/runs/log_Q_s\${s}.txt 2>&1
echo "END Q s\$s rc \$? \$(date -u +%H:%M)"
J
cat > $out/queue.sh <<Q
cd $src
for s in 3 4; do
  while true; do
    g=""
    for i in 0 1 2 3 4 5 6 7; do
      busy=0
      for ss in dot_r58_g\$i dot_r61_g\$i dot_r62_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
      if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then g=\$i; break; fi
    done
    [ -n "\$g" ] && break
    sleep 60
  done
  tmux new-session -d -s dot_r62_g\$g "bash $out/job.sh \$g \$s > $out/direct_Q_s\$s.log 2>&1"
  echo "Q s\$s -> GPU \$g at \$(date -u +%H:%M)"
  sleep 30
done
while tmux ls 2>/dev/null | grep -qE "^dot_r6[12]_g"; do sleep 60; done
echo "R61+R62 training done \$(date -u +%H:%M)"
for s in 3 4; do
  CUDA_VISIBLE_DEVICES=7 $PY -u scripts/dotwm_fresh_eval.py --seed \$s --dir $r61/runs --arms W A P Q --out $r61/runs/fresh_eval_q_s\$s.json > $r61/runs/log_fresh_eval_q_s\$s.txt 2>&1
  echo "END fresh_eval_q s\$s rc \$? \$(date -u +%H:%M)"
done
Q
tmux new-session -d -s dot_r62_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 5
cat $out/queue.log
cat $r61/queue.log 2>/dev/null
tmux ls 2>/dev/null | grep -E "dot_r5|dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
