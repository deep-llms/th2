#1 +30+a
#th2-o35g-dot-r71p1b-20260102-a01
printf 'o35g R71 (council 3/3: R57/85-87): cross-machine replication of P1prime (16-register composition), same scripts and protocol as the local copy: 5 arms (dot_elastic, dot_tin_only, chen_scalar, dense_inject, dense_norm) + joint_oracle_d6, seeds 0-2 first then 3-4, 12k pretrain + 2x5k fine-tune, fixed-path heal grid (spec, LR 5e-4..8e-3, cal + test, steps 200..1000 as local) + pre control LR 2e-3; analysis on CPU: LR on cal by paired-EM AUC, DOT - max dense (max recomputed per bootstrap) and - cal-selected dense at step 500; GPUs 1-6; never signals a process\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
out=$O/dot_o35g_r71p1b_20260102
src=$out/src
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r71; tail -n 5 $out/queue.log 2>/dev/null; exit 0; fi
mkdir -p $src/scripts $out/runs $out/lock
cp scripts/p1b_reg16.py scripts/p1b_heal_fixed.py scripts/p1b_heal_an.py $src/scripts/
sha256sum $src/scripts/p1b_reg16.py $src/scripts/p1b_heal_fixed.py | sed 's#  .*/#  #'
: > $out/jobs.txt
for grp in "0 1 2" "3 4"; do
  for s in $grp; do for a in joint_oracle_d6 dot_elastic dot_tin_only chen_scalar dense_inject dense_norm; do echo "train $s $a" >> $out/jobs.txt; done; done
  for s in $grp; do for a in dot_elastic dot_tin_only chen_scalar dense_inject dense_norm; do echo "pre $s $a 2e-3 test" >> $out/jobs.txt; for lr in 1e-3 2e-3 4e-3 5e-4 8e-3; do for sp in cal test; do echo "heal $s $a $lr $sp" >> $out/jobs.txt; done; done; done; done
done
cat > $out/run_job.sh <<'J'
g=$1; kind=$2; s=$3; arm=$4; lr=${5:-}; sp=${6:-}; out=$7; PY=$8
R=$out/runs; cd $out/src
if [ "$kind" = train ]; then
  if [ "$arm" = joint_oracle_d6 ]; then
    CUDA_VISIBLE_DEVICES=$g $PY -u scripts/p1b_reg16.py --train --arm $arm --seed $s --pretrain-steps 12000 --batch-size 256 --device cuda --out $R/${arm}_s${s}.json > $R/log_${arm}_s${s}.txt 2>&1
  else
    CUDA_VISIBLE_DEVICES=$g $PY -u scripts/p1b_reg16.py --train --arm $arm --seed $s --pretrain-steps 12000 --finetune-steps 5000 --batch-size 256 --run-healing --device cuda --out $R/${arm}_s${s}.json > $R/log_${arm}_s${s}.txt 2>&1
  fi
  echo "END train $arm s$s rc $? $(date -u +%H:%M)"; exit 0
fi
while [ ! -s $R/${arm}_s${s}.json ] || [ ! -s $R/${arm}_s${s}.pt ]; do sleep 60; done; sleep 20
if [ "$kind" = pre ]; then
  CUDA_VISIBLE_DEVICES=$g $PY -u scripts/p1b_heal_fixed.py --ckpt $R/${arm}_s$s.pt --source pre --steps 500,1000 --path A0,A1,A2,B1,B2,B3 --lr $lr --eval-split test --out $R/healpre_${arm}_lr${lr}_s$s.json > $R/log_healpre_${arm}_s$s.txt 2>&1
  echo "END pre $arm s$s rc $? $(date -u +%H:%M)"; exit 0
fi
CUDA_VISIBLE_DEVICES=$g $PY -u scripts/p1b_heal_fixed.py --ckpt $R/${arm}_s$s.pt --source spec --steps 200,250,300,350,400,450,500,550,600,650,700,1000 --path A0,A1,A2,B1,B2,B3 --lr $lr --eval-split $sp --out $R/heallr_${arm}_lr${lr}_${sp}_s$s.json > $R/log_heallr_${arm}_lr${lr}_${sp}_s$s.txt 2>&1
echo "END heal $arm lr$lr $sp s$s rc $? $(date -u +%H:%M)"
J
cat > $out/worker.sh <<'W'
g=$1; slot=$2; out=$3; PY=$4
n=0
while read -r line; do
  n=$((n+1))
  mkdir $out/lock/job$n 2>/dev/null || continue
  set -- $line
  if [ "$1" = train ]; then bash $out/run_job.sh $g train $2 $3 "" "" $out $PY < /dev/null; else bash $out/run_job.sh $g $1 $2 $3 $4 $5 $out $PY < /dev/null; fi
done < $out/jobs.txt
echo "[g$g.$slot] WORKER_DONE $(date -u +%H:%M)"
W
cat > $out/queue.sh <<Q
for i in 1 2 3 4 5 6; do
  busy=0
  for ss in dot_r67_g\$i dot_r68_g\$i dot_r69_g\$i dot_r70_g\$i dot_r71_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
  mem=\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ \$busy = 0 ] && [ "\$mem" -lt 8000 ]; then
    tmux new-session -d -s dot_r71_g\$i "for k in 1 2 3; do bash $out/worker.sh \$i \\\$k $out $PY > $out/worker_g\${i}_\\\$k.log 2>&1 & sleep 5; done; wait"
    echo "GPU \$i: 3 workers at \$(date -u +%H:%M)"
  else echo "GPU \$i busy (mem \$mem), skipped"; fi
done
while tmux ls 2>/dev/null | grep -q "^dot_r71_g"; do sleep 60; done
echo "ALL JOBS DONE \$(date -u +%H:%M)"
for sd in 0,1,2 0,1,2,3,4; do for rf in dot_elastic dot_tin_only; do
  cd $src && P1B_SEEDS=\$sd P1B_RUNS=$out/runs $PY -u $src/scripts/p1b_heal_an.py heallr dot_elastic,dot_tin_only,chen_scalar,dense_inject,dense_norm \$rf 1e-3,2e-3,4e-3,5e-4,8e-3 > $out/analysis_\${rf}_s\${sd//,/}.txt 2>&1
done; done
echo "ANALYSIS DONE \$(date -u +%H:%M)"
Q
tmux new-session -d -s dot_r71_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 15
cat $out/queue.log
wc -l < $out/jobs.txt
tmux ls | grep -E "dot_r6|dot_r7"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
