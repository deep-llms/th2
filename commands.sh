#1 +40+a
#th2-o35g-dot-r65p5c-20260102-a01
printf 'o35g R65 P5prime seeds (R64 s0 did not hit the stop rule: early_fusion beat the frequency table by +46 / +65 pts on fresh ID). s2: dot_router, lookup_2sched (0,1), early_fusion now on GPUs free of R63/R64; then fixed_single s1 and s2 with the single schedule that R64 dot_uniform6 s0 picked on ID-dev (plus lookup_2sched_sel s1/s2 if its best per-direction pair is not 0,1). s1 of the first three arms runs on the local A100s. Same script/settings as R64 (18k x 256, lr 1e-3). Never signals a process.\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
r64=$O/dot_o35g_r64p5c_20260102
out=$O/dot_o35g_r65p5c_20260102
src=$r64/src
C=$out/cache
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep -E "dot_r65"; cat $out/queue.log 2>/dev/null; exit 0; fi
[ -f $src/scripts/p5c_workspace.py ] || { echo NO_R64_SRC; exit 0; }
mkdir -p "$out/runs" "$C"
cat > $out/job.sh <<J
i=\$1; arm=\$2; tag=\$3; s=\$4; extra=\$5
cd $src
CUDA_VISIBLE_DEVICES=\$i OMP_NUM_THREADS=4 $PY -u scripts/p5c_workspace.py --train --arm \$arm \$extra --seed \$s --steps 18000 --batch-size 256 --n-train 480000 --n-fresh-id 4096 --device cuda --cache-dir $C --ckpt-out $out/runs/\${tag}_s\${s}.pt --out $out/runs/\${tag}_s\${s}.json > $out/runs/log_\${tag}_s\${s}.txt 2>&1
echo "END \$tag s\$s rc \$? \$(date -u +%H:%M)"
J
cat > $out/queue.sh <<Q
cd $src
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' $PY -u scripts/p5c_workspace.py --prep-only --seeds 1,2 --n-train 480000 --n-fresh-id 4096 --workers 16 --cache-dir $C > $out/log_prep.txt 2>&1
echo "END prep rc \$? \$(date -u +%H:%M)"
launch() {
  tag=\$1; arm=\$2; s=\$3; extra=\$4
  while true; do
    g=""
    for i in 2 5 6 7 0 1 3 4; do
      busy=0
      for ss in dot_r63_g\$i dot_r64_g\$i dot_r65_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
      if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then g=\$i; break; fi
    done
    [ -n "\$g" ] && break
    sleep 60
  done
  tmux new-session -d -s dot_r65_g\$g "bash $out/job.sh \$g \$arm \$tag \$s '\$extra' > $out/direct_\${tag}_s\${s}.log 2>&1"
  echo "\$tag s\$s -> GPU \$g at \$(date -u +%H:%M)"
  sleep 20
}
launch dot_router dot_router 2 ""
launch lookup_2sched lookup_2sched 2 "--lookup-fwd-idx 0 --lookup-inv-idx 1"
launch early_fusion early_fusion 2 ""
while [ ! -f $r64/runs/dot_uniform6_s0.json ]; do grep -q "END dot_uniform6" $r64/direct_dot_uniform6_s0.log 2>/dev/null && break; sleep 60; done
sel=\$($PY -c "import json; d=json.load(open('$r64/runs/dot_uniform6_s0.json'))['dev_all_6_schedules_sweep']; print(d['best_single_sched_idx'], d['best_lookup_fwd_idx'], d['best_lookup_inv_idx'])" 2>/dev/null)
echo "R64 uniform6 s0 ID-dev selection (best single, best fwd, best inv): \$sel"
set -- \$sel
if [ \$# -ne 3 ]; then echo "NO_SELECTION: fixed_single falls back to schedule 0"; set -- 0 0 1; fi
for s in 1 2; do
  launch fixed_single fixed_single \$s "--fixed-sched-idx \$1"
  if [ "\$2 \$3" != "0 1" ]; then launch lookup_2sched_sel lookup_2sched \$s "--lookup-fwd-idx \$2 --lookup-inv-idx \$3"; fi
done
echo "QUEUE DONE \$(date -u +%H:%M)"
Q
tmux new-session -d -s dot_r65_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 30
cat $out/queue.log; tail -n 2 $out/log_prep.txt 2>/dev/null | cut -c1-200
tmux ls | grep -E "dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
