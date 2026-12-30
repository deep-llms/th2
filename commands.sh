#1 +60+a
#th2-o35g-dot-r48stat-20261231-a03
printf 'o35g (paper claim C6, no new idea): extra seeds s4 / s5 for the stationarity / gradient-conflict diagnostic of DOT_PAPER_NOTES section 1 - base eqw2, scalar highway (hwscalar_eqw2), multires (mres_eqw2); same specs and steps as the 11 Dec runs (72,960 steps, d768, 1x); each fit + native downstream, then scripts/loop_stationarity.py (CKA of the core input vs loop 1, truncated-backprop gradient cosine r1 vs r2 / r3); uses only GPUs not taken by R47; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
out=$O/dot_o35g_r48stat_20261231_a03
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r48; exit 0; fi
mkdir -p "$src/docs/results/local_rows_20261126" "$out/stat"
cp -r efficient_llm scripts eval resources run_experiments.py tests "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "parsched_mres_eqw2" "$src/efficient_llm/warm_order/loop_screen.py" && [ -f "$src/scripts/loop_stationarity.py" ] || { echo OLD_SRC; exit 0; }
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
base="--base $out/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1"
cat > $out/job.sh <<J
s=\$1; i=\$2; t=\$3; A=${P}\$t
cd $src
$PY -u scripts/node_direct_jobs.py $base --gpu \$i --job \$s:\$A
echo "END s\$s \$t fit+downstream rc \$? \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=\$i $PY -I scripts/loop_stationarity.py --rows $data/norm/local_rows_e2x --run $out/run \$s \$A > $out/stat/s\${s}_\$t.jsonl 2> $out/stat/s\${s}_\$t.err
echo "END s\$s \$t stationarity rc \$? \$(date -u +%H:%M)"
J
cat > $out/queue.sh <<Q
for jb in "4 eqw2" "4 hwscalar_eqw2" "4 mres_eqw2" "5 hwscalar_eqw2" "5 mres_eqw2" "5 eqw2"; do
  set -- \$jb
  while true; do
    for i in 4 5 6 7 0 1 2 3; do
      busy=0
      for ss in dot_r48_g\$i dot_r47_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
      if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then
        tmux new-session -d -s dot_r48_g\$i "bash $out/job.sh \$1 \$i \$2 > $out/direct_s\$1_\$2.log 2>&1"
        echo "s\$1 \$2 -> GPU \$i at \$(date -u +%H:%M)"; sleep 20; break 2
      fi
    done
    sleep 60
  done
done
Q
tmux new-session -d -s dot_r48_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 150
cat $out/queue.log
tmux ls | grep -E "dot_r4[78]"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
