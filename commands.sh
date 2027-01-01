#1 +40+a
#th2-o35g-dot-r64p5c-20260102-a01
printf 'o35g R64 P5prime (scripts/p5c_workspace.py: 3-call heterogeneous workspace + aux component loss 0.70/0.30 + 1/sqrt(fan_in) init, 480k pool; council R57/53 agy; code review R57/50 no training blocker) s0 only, 18k steps x 256, lr 1e-3. Phase 1 in parallel: dot_uniform6, dot_router, early_fusion, lookup_2sched (causal pair 0,1). Phase 2 (review S3): fixed_single with the best single schedule picked by dot_uniform6 on ID-dev; plus lookup_2sched_sel if the ID-dev best per-direction pair is not (0,1). One job per GPU free of R63 (memory < 8000 MiB). Stop rule: no s1/s2 unless an arm beats the frequency table by 10 pts in both directions on fresh ID. Never signals a process.\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
out=$O/dot_o35g_r64p5c_20260102
src=$out/src
C=$out/cache
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep -E "dot_r64"; cat $out/queue.log 2>/dev/null; exit 0; fi
[ -f scripts/p5c_workspace.py ] && [ -f scripts/p5b_workspace.py ] && grep -q "best_single_sched_idx" scripts/p5c_workspace.py || { echo OLD_SRC; exit 0; }
mkdir -p "$src" "$out/runs" "$C"
cp -r efficient_llm scripts "$src/"
cat > $out/job.sh <<J
i=\$1; arm=\$2; tag=\$3; extra=\$4
cd $src
CUDA_VISIBLE_DEVICES=\$i OMP_NUM_THREADS=4 $PY -u scripts/p5c_workspace.py --train --arm \$arm \$extra --seed 0 --steps 18000 --batch-size 256 --n-train 480000 --n-fresh-id 4096 --device cuda --cache-dir $C --ckpt-out $out/runs/\${tag}_s0.pt --out $out/runs/\${tag}_s0.json > $out/runs/log_\${tag}_s0.txt 2>&1
echo "END \$tag s0 rc \$? \$(date -u +%H:%M)"
J
cat > $out/queue.sh <<Q
cd $src
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' $PY -u scripts/p5c_workspace.py --prep-only --seeds 0 --n-train 480000 --n-fresh-id 4096 --workers 16 --cache-dir $C > $out/log_prep.txt 2>&1
echo "END prep rc \$? \$(date -u +%H:%M)"
launch() {
  tag=\$1; arm=\$2; extra=\$3
  while true; do
    g=""
    for i in 0 1 2 4 3 5 6 7; do
      busy=0
      for ss in dot_r63_g\$i dot_r64_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
      if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then g=\$i; break; fi
    done
    [ -n "\$g" ] && break
    sleep 60
  done
  tmux new-session -d -s dot_r64_g\$g "bash $out/job.sh \$g \$arm \$tag '\$extra' > $out/direct_\${tag}_s0.log 2>&1"
  echo "\$tag s0 -> GPU \$g at \$(date -u +%H:%M)"
  sleep 20
}
launch dot_uniform6 dot_uniform6 ""
launch dot_router dot_router ""
launch early_fusion early_fusion ""
launch lookup_2sched lookup_2sched "--lookup-fwd-idx 0 --lookup-inv-idx 1"
while [ ! -f $out/runs/dot_uniform6_s0.json ]; do grep -q "END dot_uniform6" $out/direct_dot_uniform6_s0.log 2>/dev/null && break; sleep 60; done
sel=\$($PY -c "import json; d=json.load(open('$out/runs/dot_uniform6_s0.json'))['dev_all_6_schedules_sweep']; print(d['best_single_sched_idx'], d['best_lookup_fwd_idx'], d['best_lookup_inv_idx'])" 2>/dev/null)
echo "uniform6 ID-dev selection (best single, best fwd, best inv): \$sel"
set -- \$sel
if [ \$# -ne 3 ]; then echo "NO_SELECTION: fixed_single falls back to schedule 0"; set -- 0 0 1; fi
launch fixed_single fixed_single "--fixed-sched-idx \$1"
if [ "\$2 \$3" != "0 1" ]; then launch lookup_2sched_sel lookup_2sched "--lookup-fwd-idx \$2 --lookup-inv-idx \$3"; fi
echo "QUEUE DONE \$(date -u +%H:%M)"
Q
tmux new-session -d -s dot_r64_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 25
cat $out/queue.log; tail -n 3 $out/log_prep.txt 2>/dev/null
tmux ls | grep -E "dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
