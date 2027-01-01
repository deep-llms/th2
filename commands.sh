#1 +20+a
#th2-o35g-dot-r60p5data-20260101-a01
printf 'o35g R60 P5 data-size check (council R57/13 Codex + R57/15 agy agreed): prep 480k train scenes on CPU now; after R59 ends, IF no R59 arm passes the ID-dev learning bar (fwd >= 22.109, inv >= 24.453), run lookup (0,1) / fixed 8 / early_fusion with --n-train 480000 (s0, 18k x 256, same LR) on the 3 GPUs free of R58, save checkpoints, then score each on 4096 fresh ID scenes vs the 48k frequency table. Also reads R59. Never signals a process.\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
r59=$O/dot_o35g_r59p5diag_20260101
out=$O/dot_o35g_r60p5data_20260101
src=$out/src
C=$r59/cache
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep -E "dot_r59|dot_r60"; cat $out/queue.log 2>/dev/null; exit 0; fi
[ -f scripts/p5_net.py ] && [ -f scripts/p5_u12_diag.py ] && grep -q "fresh-id" scripts/p5_u12_diag.py || { echo OLD_SRC; exit 0; }
mkdir -p "$src" "$out/runs"
cp -r efficient_llm scripts "$src/"
cat > $out/job.sh <<J
i=\$1; arm=\$2; extra=\$3
cd $src
CUDA_VISIBLE_DEVICES=\$i OMP_NUM_THREADS=4 $PY -u scripts/p5_net.py --train --arm \$arm \$extra --seed 0 --steps 18000 --batch-size 256 --n-train 480000 --device cuda --cache-dir $C --ckpt-out $out/runs/\${arm}_s0.pt --out $out/runs/\${arm}_s0.json > $out/runs/log_\${arm}_s0.txt 2>&1
echo "END \$arm train rc \$? \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=\$i OMP_NUM_THREADS=4 $PY -u scripts/p5_u12_diag.py --ckpt $out/runs/\${arm}_s0.pt --n-train 480000 --fresh-id 4096 --workers 8 --cache-dir $C --device cuda --out $out/runs/diag_\${arm}_s0.json > $out/runs/log_diag_\${arm}_s0.txt 2>&1
echo "END \$arm diag rc \$? \$(date -u +%H:%M)"
J
cat > $out/gate.py <<'G'
import json, os, sys
r59 = sys.argv[1]
ok = True; learned = []
for a in ("lookup_2sched", "fixed_single", "early_fusion"):
    p = os.path.join(r59, "runs", a + "_s0.json")
    if not os.path.exists(p):
        print("R59_MISSING", a); ok = False; continue
    d = json.load(open(p))["id_dev"]
    f, v = d["acc_forward_pct"], d["acc_inverse_pct"]
    print("R59", a, "id_dev fwd %.2f inv %.2f" % (f, v))
    if f >= 22.109 and v >= 24.453:
        learned.append(a)
if not ok:
    print("GATE SKIP (missing R59 result)"); sys.exit(1)
if learned:
    print("GATE SKIP (R59 learned: %s)" % ",".join(learned)); sys.exit(1)
print("GATE RUN (no R59 arm passes the bar)"); sys.exit(0)
G
cat > $out/queue.sh <<Q
cd $src
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 $PY -u scripts/p5_net.py --prep-only --seeds 0 --n-train 480000 --workers 24 --cache-dir $C > $out/prep.log 2>&1
echo "END prep rc \$? \$(date -u +%H:%M)"
while tmux ls 2>/dev/null | grep -q "^dot_r59_g"; do sleep 60; done
echo "R59 sessions gone \$(date -u +%H:%M)"
$PY $out/gate.py $r59 || exit 0
for jb in "lookup_2sched|--lookup-fwd-idx 0 --lookup-inv-idx 1" "fixed_single|--fixed-sched-idx 8" "early_fusion|"; do
  arm=\${jb%%|*}; extra=\${jb#*|}
  while true; do
    g=""
    for i in 0 1 2 3 4 5 6 7; do
      busy=0
      for ss in dot_r58_g\$i dot_r59_g\$i dot_r60_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
      if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then g=\$i; break; fi
    done
    [ -n "\$g" ] && break
    sleep 60
  done
  tmux new-session -d -s dot_r60_g\$g "bash $out/job.sh \$g \$arm '\$extra' > $out/direct_\$arm.log 2>&1"
  echo "\$arm -> GPU \$g at \$(date -u +%H:%M)"
  sleep 30
done
Q
tmux new-session -d -s dot_r60_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 40
cat $out/queue.log
echo "--- R59 ---"
cat $r59/queue.log 2>/dev/null
for f in $r59/direct_*.log; do echo "$(basename $f): $(grep -E 'END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-200)"; done
for a in lookup_2sched fixed_single early_fusion; do tail -n 2 $r59/runs/log_${a}_s0.txt 2>/dev/null | cut -c1-220; done
tmux ls 2>/dev/null | grep -E "dot_r5|dot_r60"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
