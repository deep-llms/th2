#1 +60+a
#th2-o35g-dot-r37-20261229-a01
printf 'o35g (council R37, all three agree): continued training of the finished M3 + sph1 fits (16,384 steps, R ~ U{1..6} with gradient through every pass, LR 10%% of the old peak): CM (19 DCLM + 6 OpenCoder algorithmic + 2 CodeI/O + 5 FineMath-4+ rows per step, decontaminated and packed by scripts/r37_prep.py) and D (32 DCLM rows) for s4 / s5 on GPUs 0 / 1 / 5 / 6 (fit, native downstream, downstream r4 / r8, then scripts/r37_eval.py); GPU 7: r37_eval of the source checkpoints s4 / s5; every job waits for the prepared data (manifest.json) and 5 free minutes under 8 GB; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
R36=/mnt/local/_data/deep-llms_th2/dot_r36_data_20261229
R37D=/mnt/local/_data/deep-llms_th2/dot_r37_data_20261229
out=$O/dot_o35g_r37_20261229
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
B=${P}tr_m2b2_sph1_eqt_2x
TOKJ=$data/tokenizer/tokenizer.json
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r37_; exit 0; fi
mkdir -p "$src/docs/results/local_rows_20261126" "$out/eval"
cp -r efficient_llm scripts eval resources run_experiments.py tests "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "r37_mix" "$src/scripts/loop_screen_study.py" && grep -q "tr_m2b2_sph1_r37CM_ft" "$src/efficient_llm/warm_order/loop_screen.py" && grep -q "def resolve" "$src/scripts/r37_prep.py" || { echo OLD_SRC; exit 0; }
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
common="--base $out/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-depths 4 8 --downstream-meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DOT_R37_DATA=$R37D"
EV="--data $R37D --cruxeval $R36/cruxeval-org--cruxeval/test.jsonl --math-requests $src/resources/downstream_math_20261216/requests_math.json.gz --math-meta $src/resources/downstream_math_20261216/requests_math_meta.npz --tokenizer $TOKJ"
waitall() {
  cat <<W
until [ -f $R37D/manifest.json ]; do sleep 60; done
n=0
while [ \$n -lt 5 ]; do
  if [ "\$(nvidia-smi --id=$1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 60
done
echo "GPU $1 free at \$(date -u +%H:%M), data ready"
W
}
for gj in "0 4 CM" "1 4 D" "5 5 CM" "6 5 D"; do
  set -- $gj; i=$1; s=$2; t=$3; A=${P}tr_m2b2_sph1_r37${t}_ft
  {
    waitall $i
    echo "cd $src"
    echo "$PY -u scripts/node_direct_jobs.py $common --gpu $i --job $s:$A"
    echo "echo \"END fit+downstream rc \$? \$(date -u +%H:%M)\""
    echo "CUDA_VISIBLE_DEVICES=$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r37_eval.py --run $out/run/s$s/$A --arm $A --out $out/eval/s$s/$t $EV > $out/eval_s${s}_$t.log 2>&1"
    echo "echo \"END r37_eval rc \$? \$(date -u +%H:%M)\""
  } > "$out/wait_$i.sh"
  tmux new-session -d -s dot_r37_$i -c "$src" "bash $out/wait_$i.sh > $out/direct_$i.log 2>&1"
  echo "WAITING GPU $i r37$t s$s"
done
{
  waitall 7
  echo "cd $src"
  for s in 4 5; do
    echo "CUDA_VISIBLE_DEVICES=7 CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r37_eval.py --run $O/dot_o35g_r30dc_20261228/run/s$s/$B --arm $B --out $out/eval/s$s/base $EV > $out/eval_s${s}_base.log 2>&1"
    echo "echo \"END base eval s$s rc \$? \$(date -u +%H:%M)\""
  done
} > "$out/wait_7.sh"
tmux new-session -d -s dot_r37_7 -c "$src" "bash $out/wait_7.sh > $out/direct_7.log 2>&1" && echo "WAITING GPU 7 base evals s4 / s5"
sleep 5
tmux ls | grep -E "dot_r37"
tail -3 $O/dot_o35g_r37prep_20261229/r37prep.log | cut -c1-200
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
