#1 +30+a
#th2-o35g-dot-r69p1c-20260102-a01
printf 'o35g R69: P1-second-composition (P1c) confirmation seeds s1/s2, same protocol as local s0 (12k pretrain + 2x20k fine-tune, 6 arms; then decode-reencode + heal grid spec/pre/seam x 4 LR; then compare-heal per DOT arm) on GPUs 3-6 (idle since 04:06 UTC); CPU unit test first; never signals a process\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
out=$O/dot_o35g_r69p1c_20260102
src=$out/src
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r69; tail -n 5 $out/queue.log 2>/dev/null; exit 0; fi
mkdir -p $src/scripts $out/runs $out/lock
cp scripts/p1c_phase16.py scripts/p1b_reg16.py $src/scripts/
sha256sum $src/scripts/p1c_phase16.py $src/scripts/p1b_reg16.py | sed 's#  .*/#  #'
# job list: 12 train jobs first, then 20 heal parts (each waits for its own train checkpoint)
: > $out/jobs.txt
for s in 1 2; do for a in joint_oracle_d6 dot_elastic dot_tin_only chen_scalar dense_inject dense_norm; do echo "train $s $a" >> $out/jobs.txt; done; done
for s in 1 2; do for a in dot_elastic dot_tin_only chen_scalar dense_inject dense_norm; do echo "heal $s $a a" >> $out/jobs.txt; echo "heal $s $a b" >> $out/jobs.txt; done; done
cat > $out/run_job.sh <<'J'
g=$1; kind=$2; s=$3; arm=$4; part=${5:-}; out=$6; PY=$7
R=$out/runs; cd $out/src
run() { CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 $PY -u scripts/p1c_phase16.py "$@" > $R/log_$(basename ${@: -1} .json).txt 2>&1; echo "END $(basename ${@: -1}) rc $? $(date -u +%H:%M)"; }
if [ "$kind" = train ]; then
  ft="--finetune-steps 20000"; [ "$arm" = joint_oracle_d6 ] && ft=""
  run --train --arm $arm --seed $s $ft --device cuda --out $R/train_${arm}_s${s}_ft20k.json
  exit 0
fi
CK=$R/train_${arm}_s${s}_ft20k.pt
while [ ! -s $R/train_${arm}_s${s}_ft20k.json ] || [ ! -s $CK ]; do sleep 60; done; sleep 20
ST="50,100,150,200,250,300,350,400,450,500,700,1000"
if [ "$part" = a ]; then
  run --decode-reencode --ckpt $CK --eval-split test --bridge-steps 500 --lrs 1e-3,2e-3,4e-3,8e-3 --decode-eval-pairs 1024 --device cuda --out $R/decre_${arm}_s${s}_ft20k.json
  for LR in 1e-3 2e-3 4e-3 8e-3; do run --heal-fixed --ckpt $CK --path A0,A1,A2,B1,B2,B3 --source spec --lr $LR --heal-eval-pairs 1024 --steps $ST --device cuda --out $R/heal_spec_${arm}_s${s}_ft20k_lr${LR}.json; done
else
  for LR in 1e-3 2e-3 4e-3 8e-3; do run --heal-fixed --ckpt $CK --path A0,A1,A2,B1,B2,B3 --source pre --lr $LR --heal-eval-pairs 1024 --steps $ST --device cuda --out $R/heal_pre_${arm}_s${s}_ft20k_lr${LR}.json; done
  for LR in 1e-3 2e-3 4e-3 8e-3; do run --heal-fixed --ckpt $CK --path A0,A1,A2,B1,B2,B3 --source spec --seam-only --lr $LR --heal-eval-pairs 1024 --steps $ST --device cuda --out $R/heal_seam_${arm}_s${s}_ft20k_lr${LR}.json; done
fi
J
cat > $out/worker.sh <<'W'
g=$1; slot=$2; out=$3; PY=$4
n=0
while read -r line; do
  n=$((n+1))
  mkdir $out/lock/job$n 2>/dev/null || continue
  echo "[g$g.$slot] START job$n: $line $(date -u +%H:%M)"
  set -- $line
  if [ "$1" = train ]; then bash $out/run_job.sh $g train $2 $3 "" $out $PY < /dev/null; else bash $out/run_job.sh $g heal $2 $3 $4 $out $PY < /dev/null; fi
done < $out/jobs.txt
echo "[g$g.$slot] WORKER_DONE $(date -u +%H:%M)"
W
cat > $out/queue.sh <<Q
cd $src
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 timeout 900 $PY -u scripts/p1c_phase16.py --test > $out/unit_test.log 2>&1; rc=\$?
grep -E "^Ran|^OK|FAILED" $out/unit_test.log
[ \$rc = 0 ] || { echo "UNIT_TEST_FAIL rc \$rc"; tail -n 20 $out/unit_test.log; exit 0; }
echo "UNIT_TEST_OK \$(date -u +%H:%M)"
for i in 3 4 5 6; do
  busy=0
  for ss in dot_r66_g\$i dot_r67_g\$i dot_r68_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
  mem=\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ \$busy = 0 ] && [ "\$mem" -lt 8000 ]; then
    tmux new-session -d -s dot_r69_g\$i "for k in 1 2 3; do bash $out/worker.sh \$i \\\$k $out $PY > $out/worker_g\${i}_\\\$k.log 2>&1 & sleep 5; done; wait"
    echo "GPU \$i: 3 workers at \$(date -u +%H:%M)"
  else echo "GPU \$i busy (mem \$mem), skipped"; fi
done
while tmux ls 2>/dev/null | grep -q "^dot_r69_g"; do sleep 60; done
echo "ALL JOBS DONE \$(date -u +%H:%M)"
R=$out/runs
for s in 1 2; do for da in dot_elastic dot_tin_only; do
  CUDA_VISIBLE_DEVICES='' $PY -u scripts/p1c_phase16.py --compare-heal --dot-arm \$da --train-jsons "\$R/train_*_s\${s}_ft20k.json" --heal-jsons "\$R/heal_spec_*_s\${s}_ft20k_lr*.json" --pre-jsons "\$R/heal_pre_*_s\${s}_ft20k_lr*.json" --seam-jsons "\$R/heal_seam_*_s\${s}_ft20k_lr*.json" --decode-jsons "\$R/decre_*_s\${s}_ft20k.json" --out \$R/compare_heal_\${da}_s\${s}.json > \$R/log_compare_\${da}_s\${s}.txt 2>&1
  echo "compare \$da s\$s rc \$? \$(date -u +%H:%M)"
done; done
Q
tmux new-session -d -s dot_r69_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 15
cat $out/queue.log
wc -l < $out/jobs.txt
tmux ls | grep -E "dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
