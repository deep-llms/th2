#1 +60+a
#th2-o35g-dot-r52wca-20260101-a01
printf 'o35g R52 WCA-DOT (council R52, agreed 3/3: temp/council/R52/decision.md; user 1 Jan "DOT thu tu linh hoat layer"): d768 (1,6,1) eqw2 recipe, DCLM, 1x, equal time with eqw2 (steps = 72,960 / same-GPU step ratio, 600-step timing first), s4 / s5; block budgets M = core block passes, gradient through the last 2 passes, depth_p1 off: A0 P(M=6,12,18)=.6/.3/.1; A1 P(6,9,12,18)=.5/.2/.2/.1 with the half pass along 024 / 135; A2 = A1 + rank-32 codec per block (+589,824 params, identity at init); A3p = codec + paths 024 / 204 / 135 / 315; plus one eval-only path sweep on eqw2 s4 / s5 (20 increasing + 20 swapped half-pass paths); each fit + downstream (r1, native, R2 = M12, R3 = M18, M9 via ev:wca_path) + wca_eval (M 6 / 9 paths incl. held-out 035 145 305 415 / 12 / 18); only fully free GPUs; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
out=$O/dot_o35g_r52wca_20260101
src=$out/src
P0=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
r48=$O/dot_o35g_r48stat_20261231_a03
META=$src/resources/downstream_math_20261216/downstream_3task_meta.npz
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r52; exit 0; fi
grep -q "_WCA_STEPS" efficient_llm/warm_order/loop_screen.py && [ -f scripts/wca_links.py ] && [ -f scripts/wca_eval.py ] && grep -q tag-extra scripts/local_downstream.py || { echo OLD_SRC; exit 0; }
mkdir -p "$src/docs/results/local_rows_20261126" "$out/ev"
cp -r efficient_llm scripts eval resources run_experiments.py tests "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
base="--base $out/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-r1 --downstream-depths 2 3 --downstream-meta $META --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1"
cat > $out/job.sh <<J
s=\$1; i=\$2; k=\$3; A=${P0}wca_\${k}_eqw2
cd $src
$PY -u scripts/node_direct_jobs.py $base --gpu \$i --job \$s:\$A
echo "END s\$s \$k fit+downstream rc \$? \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=\$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/wca_eval.py --rows $data/norm/local_rows_e2x --run $out/run \$s \$A --out $out/ev/wca_s\${s}_\$k.json > $out/ev/wca_s\${s}_\$k.log 2>&1
echo "END s\$s \$k wca_eval rc \$? \$(date -u +%H:%M)"
if [ "\$k" = a3p ]; then PS="p315 p135"; else PS="p135"; fi
for pp in \$PS; do
  CUDA_VISIBLE_DEVICES=\$i CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 $PY -u scripts/node_depth_items.py node-score --base $out/run --seed \$s --arm \$A --requests $data/downstream/requests.json --meta $META --steps 2 --cfg ev:wca_path=\$pp > $out/ev/ds_s\${s}_\${k}_m9\$pp.log 2>&1
  echo "END s\$s \$k downstream M9 \$pp rc \$? \$(date -u +%H:%M)"
done
J
cat > $out/sweep.sh <<S
i=\$1
cd $src
for s in 4 5; do
  CUDA_VISIBLE_DEVICES=\$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/wca_eval.py --rows $data/norm/local_rows_e2x --run $r48/run \$s ${P0}eqw2 --out $out/ev/sweep_eqw2_s\$s.json --sweep > $out/ev/sweep_eqw2_s\$s.log 2>&1
  echo "END sweep eqw2 s\$s rc \$? \$(date -u +%H:%M)"
done
S
cat > $out/timing.sh <<W
i=\$1
cd $src
echo "timing on GPU \$i at \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=\$i DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r33_timing.py --arms ${P0}eqw2 ${P0}wca_a0_eqw2 ${P0}wca_a1_eqw2 ${P0}wca_a2_eqw2 ${P0}wca_a3p_eqw2 --steps 600 --warm 100 --out $out/timing.json
D=""
for k in a0 a1 a2 a3p; do
  case \$k in a0) fb=1.0917;; a1) fb=1.0927;; a2) fb=1.1971;; a3p) fb=1.1981;; esac
  N=\$($PY -c "import json; r=json.load(open('$out/timing.json'))['ratio']['${P0}wca_'+'\$k'+'_eqw2']; r = r if 1.0 <= r <= 1.4 else \$fb; print(int(round(72960 / r / 64)) * 64)" 2>/dev/null || $PY -c "print(int(round(72960 / \$fb / 64)) * 64)")
  echo "\$k steps \$N"
  D="\$D'\$k': \$N, "
done
sed -i "s/^_WCA_STEPS = {}/_WCA_STEPS = {\$D}/" $src/efficient_llm/warm_order/loop_screen.py
grep -n "^_WCA_STEPS" $src/efficient_llm/warm_order/loop_screen.py
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
W
cat > $out/queue.sh <<Q
freegpu() {
  while true; do
    for i in 4 5 6 7 0 1 2 3; do
      busy=0
      for ss in dot_r52_g\$i dot_r50_g\$i dot_r49_g\$i dot_dra_g\$i dot_r48_g\$i dot_r47_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
      if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then
        sleep 60
        if [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then g=\$i; return; fi
      fi
    done
    sleep 60
  done
}
freegpu
tmux new-session -d -s dot_r52_g\$g "bash $out/sweep.sh \$g > $out/sweep.log 2>&1"
echo "sweep -> GPU \$g at \$(date -u +%H:%M)"
sleep 20
freegpu
bash $out/timing.sh \$g > $out/timing.log 2>&1
for jb in "4 a2" "4 a3p" "4 a1" "4 a0" "5 a2" "5 a3p" "5 a1" "5 a0"; do
  set -- \$jb
  freegpu
  if [ "\$2" = sweep ]; then
    tmux new-session -d -s dot_r52_g\$g "bash $out/sweep.sh \$g > $out/sweep.log 2>&1"
  else
    tmux new-session -d -s dot_r52_g\$g "bash $out/job.sh \$1 \$g \$2 > $out/direct_s\$1_\$2.log 2>&1"
  fi
  echo "s\$1 \$2 -> GPU \$g at \$(date -u +%H:%M)"
  sleep 20
done
Q
tmux new-session -d -s dot_r52_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 40
cat $out/queue.log
tmux ls | grep -E "dot_r52"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
