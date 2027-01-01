#1 +60+a
#th2-o35g-dot-r59p5diag-20260101-a01
printf 'o35g R59 P5 learnability / order diagnostic (council R57: Codex 08 agreed; user 1 Jan: find why before closing): on the 3 GPUs free of R58, s0, 18k steps, same data: lookup_2sched causal pair (0,1), fixed_single idx 8 (Sym-Grid-Geom-Sym), early_fusion. Small pilot (d192), no LM. Never signals a process.\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
out=$O/dot_o35g_r59p5diag_20260101
src=$out/src
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r59; exit 0; fi
[ -f scripts/p5_net.py ] && [ -f scripts/p5_workspace.py ] && grep -q "final_step_locked_r55" scripts/p5_net.py || { echo OLD_SRC; exit 0; }
mkdir -p "$src" "$out/runs"
cp -r efficient_llm scripts "$src/"
cat > $out/job.sh <<J
i=\$1; arm=\$2; extra=\$3
cd $src
CUDA_VISIBLE_DEVICES=\$i OMP_NUM_THREADS=4 $PY -u scripts/p5_net.py --train --arm \$arm \$extra --seed 0 --steps 18000 --batch-size 256 --device cuda --cache-dir $out/cache --out $out/runs/\${arm}_s0.json > $out/runs/log_\${arm}_s0.txt 2>&1
echo "END \$arm rc \$? \$(date -u +%H:%M)"
J
cat > $out/queue.sh <<Q
cd $src
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 $PY -u scripts/p5_net.py --prep-only --seeds 0 --workers 16 --cache-dir $out/cache > $out/prep.log 2>&1
echo "END prep rc \$? \$(date -u +%H:%M)"
for jb in "lookup_2sched|--lookup-fwd-idx 0 --lookup-inv-idx 1" "fixed_single|--fixed-sched-idx 8" "early_fusion|"; do
  arm=\${jb%%|*}; extra=\${jb#*|}
  while true; do
    g=""
    for i in 0 1 2 3 4 5 6 7; do
      busy=0
      for ss in dot_r58_g\$i dot_r59_g\$i dot_r54_g\$i dot_r52_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
      if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then g=\$i; break; fi
    done
    [ -n "\$g" ] && break
    sleep 60
  done
  tmux new-session -d -s dot_r59_g\$g "bash $out/job.sh \$g \$arm '\$extra' > $out/direct_\$arm.log 2>&1"
  echo "\$arm -> GPU \$g at \$(date -u +%H:%M)"
  sleep 30
done
Q
tmux new-session -d -s dot_r59_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 50
cat $out/queue.log
tmux ls | grep -E "dot_r5"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
