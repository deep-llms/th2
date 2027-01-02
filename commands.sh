#1 +30+a
#th2-o35g-dot-r66lmbase-20260102-a01
printf 'o35g R66 (agy R57/62; B200 idle, Codex silent > 30 min): bases for the LM-scale P1prime composition pilot, s4, eqw2 recipe, d768 (1,6,1), DCLM, 1x, 72,960 steps, all from the same source in one batch: DOT eqw2, Chen-style boundary bo_all_eqw2 (Norm(s) + alpha e), no-translator xA_eqw2. Fit + downstream + r39 contraction only. Queued on GPUs free of R63/R64/R65/R66 sessions. Never signals a process.\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
R37D=/mnt/local/_data/deep-llms_th2/dot_r37_data_20261229
out=$O/dot_o35g_r66lmbase_20260102
src=$out/src
P0=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r66; cat $out/queue.log 2>/dev/null; exit 0; fi
[ -f $R37D/manifest.json ] || ls $R37D >/dev/null 2>&1 || { echo NO_R37_DATA; exit 0; }
mkdir -p "$src/docs/results/local_rows_20261126" "$out/diag"
cp -r efficient_llm scripts eval resources run_experiments.py tests "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "'bo_all', dict(final_t=False, tin_off=True" "$src/efficient_llm/warm_order/loop_screen.py" && grep -q "('xA', dict(tin_off=True, final_t=False))" "$src/efficient_llm/warm_order/loop_screen.py" || { echo OLD_SRC; exit 0; }
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
base="--base $out/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-r1 --downstream-depths 4 8 --downstream-meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz --env OMP_NUM_THREADS=2 DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1"
cat > $out/job.sh <<J
s=\$1; i=\$2; tag=\$3; A=\$4
cd $src
$PY -u scripts/node_direct_jobs.py $base --gpu \$i --job \$s:\$A
echo "END s\$s \$tag fit+downstream rc \$? \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=\$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r39_contraction.py --run $out/run/s\$s/\$A --arm \$A --rows $R37D --out $out/diag/s\$s/\$tag --rmax 12 --n 32 --sources edu opc finemath > $out/diag_s\${s}_\$tag.log 2>&1
echo "END s\$s \$tag diag rc \$? \$(date -u +%H:%M)"
J
cat > $out/queue.sh <<Q
for jb in "4 dot ${P0}eqw2" "4 bo_all ${P0}bo_all_eqw2" "4 xA ${P0}xA_eqw2"; do
  set -- \$jb
  while true; do
    for i in 1 2 5 6 7 0 3 4; do
      busy=0
      for ss in dot_r63_g\$i dot_r64_g\$i dot_r65_g\$i dot_r66_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
      if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then
        tmux new-session -d -s dot_r66_g\$i "bash $out/job.sh \$1 \$i \$2 \$3 > $out/direct_s\$1_\$2.log 2>&1"
        echo "s\$1 \$2 -> GPU \$i at \$(date -u +%H:%M)"; sleep 20; break 2
      fi
    done
    sleep 60
  done
done
Q
tmux new-session -d -s dot_r66_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 20
cat $out/queue.log
ls $O | grep -E "r48|r50|eqw2" | head
tmux ls | grep -E "dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
