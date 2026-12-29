#1 +60+a
#th2-o35g-dot-r40p2-20261229-a01
printf 'o35g (R40 P2, temp/council/R39/07_claude_r40.md): DOT (1,6,1) d1536 (MHA 12 x 128, SwiGLU 4096) M3 + sph1 vs M7 + sph1, Muon peak 2e-3, backprop 2, 2x, equal time 18,600 s (measured 0.3152 / 0.4600 s per step -> 59,008 / 40,384 steps), seed 4, on GPUs 0 / 1; each fit + downstream (r1 / native / r4 / r8) + loop-dynamics probe; SVL / P1 state; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
R37D=/mnt/local/_data/deep-llms_th2/dot_r37_data_20261229
out=$O/dot_o35g_r40p2_20261229
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r40p2; exit 0; fi
mkdir -p "$src/docs/results/local_rows_20261126" "$out/diag"
cp -r efficient_llm scripts eval resources run_experiments.py tests "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "steps=59008" "$src/efficient_llm/warm_order/loop_screen.py" || { echo OLD_SRC; exit 0; }
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
common="--base $out/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-r1 --downstream-depths 4 8 --downstream-meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1"
for gj in "0 m2b2" "1 m6b2"; do
  set -- $gj; i=$1; A=${P}${2}_sph1_d1536_eqt_2x
  cat > $out/wait_$i.sh <<W
n=0
while [ \$n -lt 3 ]; do
  if [ "\$(nvidia-smi --id=$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 30
done
echo "GPU $i free at \$(date -u +%H:%M)"
cd $src
$PY -u scripts/node_direct_jobs.py $common --gpu $i --job 4:$A
echo "END fit+downstream rc \$? \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r39_contraction.py --run $out/run/s4/$A --arm $A --rows $R37D --out $out/diag/$2 --rmax 12 --n 32 --sources edu opc finemath > $out/diag_$2.log 2>&1
echo "END diag rc \$? \$(date -u +%H:%M)"
W
  tmux new-session -d -s dot_r40p2_$i -c "$src" "bash $out/wait_$i.sh > $out/direct_$i.log 2>&1" && echo "WAITING GPU $i $2 d1536"
done
sleep 30
b=$O/dot_o35g_r40b_20261229; for i in 5 6; do echo "SVL GPU $i: $(tail -2 $b/direct_$i.log | tr '\n' ' ' | cut -c1-200)"; done
tmux ls | grep -E "dot_r4"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
