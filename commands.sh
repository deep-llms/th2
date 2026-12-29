#1 +60+a
#th2-o35g-dot-r40p1-20261229-a01
printf 'o35g (R40 P1, user chose all three options; council R39/04-06): anti-contraction by the depth schedule - the R37 CM continued training (16,384 steps from M3 + sph1, the CM code / math mix, LR 10%%) with no 1- or 2-loop steps, R ~ U{3..8}, gradient through every pass; s4 / s5 on the first free GPUs of 7 / 2 / 3 / 4; each fit + downstream (native / r4 / r8) + r37_eval (R1-R16) + loop-dynamics probe; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
R36=/mnt/local/_data/deep-llms_th2/dot_r36_data_20261229
R37D=/mnt/local/_data/deep-llms_th2/dot_r37_data_20261229
out=$O/dot_o35g_r40p1_20261229
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
A=${P}tr_m2b2_sph1_r37CMdeep_ft
TOKJ=$data/tokenizer/tokenizer.json
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r40p1; exit 0; fi
mkdir -p "$src/docs/results/local_rows_20261126" "$out/eval" "$out/diag"
cp -r efficient_llm scripts eval resources run_experiments.py tests "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "tr_m2b2_sph1_r37CMdeep_ft" "$src/efficient_llm/warm_order/loop_screen.py" || { echo OLD_SRC; exit 0; }
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
common="--base $out/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-depths 4 8 --downstream-meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DOT_R37_DATA=$R37D"
EV="--data $R37D --cruxeval $R36/cruxeval-org--cruxeval/test.jsonl --math-requests $src/resources/downstream_math_20261216/requests_math.json.gz --math-meta $src/resources/downstream_math_20261216/requests_math_meta.npz --tokenizer $TOKJ"
# one shared queue: the first of GPUs 7 / 2 / 3 / 4 that has 3 free minutes takes the next seed
cat > $out/job.sh <<J
s=\$1; i=\$2
cd $src
$PY -u scripts/node_direct_jobs.py $common --gpu \$i --job \$s:$A
echo "END s\$s fit+downstream rc \$? \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=\$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r37_eval.py --run $out/run/s\$s/$A --arm $A --out $out/eval/s\$s --depths 1 2 3 4 5 6 8 12 16 $EV > $out/eval_s\$s.log 2>&1
echo "END s\$s r37_eval rc \$? \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=\$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r39_contraction.py --run $out/run/s\$s/$A --arm $A --rows $R37D --out $out/diag/s\$s --rmax 12 --n 32 --sources edu opc finemath > $out/diag_s\$s.log 2>&1
echo "END s\$s diag rc \$? \$(date -u +%H:%M)"
J
cat > $out/queue.sh <<Q
for s in 4 5; do
  while true; do
    for i in 7 2 3 4; do
      if ! tmux has-session -t dot_r40p1_g\$i 2>/dev/null && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then
        sleep 120
        if [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then
          tmux new-session -d -s dot_r40p1_g\$i "bash $out/job.sh \$s \$i > $out/direct_s\$s.log 2>&1"
          echo "s\$s -> GPU \$i at \$(date -u +%H:%M)"; break 2
        fi
      fi
    done
    sleep 60
  done
done
Q
tmux new-session -d -s dot_r40p1_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 40
cat $out/queue.log
tmux ls | grep -E "dot_r"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
