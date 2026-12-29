#1 +90+a
#th2-o35g-dot-r38-20261229-a01
printf 'o35g (R38 answer-loss pilot, user-chosen 29 Dec; gate inside the trained range R1-R6, temp/council/R38/03_claude_plan.md): build the educational_instruct call->value data (scripts/r38_prep.py, CPU), then from the R37 CM checkpoints s4 / s5: 4,096 steps, batch 16, R ~ U{1..6} full gradient, arm A = loss on the answer only, arm B = loss on the whole example (GPUs 0 / 1 / 5 / 6), each followed by scripts/r38_eval.py and scripts/r37_eval.py; GPU 7: r38_eval of the CM sources; every job waits for the data and 5 free minutes under 8 GB; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
R36=/mnt/local/_data/deep-llms_th2/dot_r36_data_20261229
R37D=/mnt/local/_data/deep-llms_th2/dot_r37_data_20261229
R38D=/mnt/local/_data/deep-llms_th2/dot_r38_data_20261229
out=$O/dot_o35g_r38_20261229
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
A=${P}tr_m2b2_sph1_r37CM_ft
CM=$O/dot_o35g_r37_20261229/run
TOKJ=$data/tokenizer/tokenizer.json
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r38; exit 0; fi
for s in 4 5; do [ -f $CM/s$s/$A/terminal.pt ] || { echo "NO CM s$s"; exit 0; }; done
mkdir -p "$src/docs/results/local_rows_20261126" "$out/eval" "$out/eval37"
cp -r efficient_llm scripts eval resources run_experiments.py tests "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "masked_token_losses" "$src/scripts/r38_sft.py" && grep -q "def parse_case" "$src/scripts/r38_prep.py" || { echo OLD_SRC; exit 0; }
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
EDU=$R36/sft/OpenCoder-LLM--opc-sft-stage2/educational_instruct/train-00000-of-00001.parquet
CRUX=$R36/cruxeval-org--cruxeval/test.jsonl
ls -d $EDU $CRUX $R37D/codeio_cal_pairs.jsonl $R37D/codeio_test_pairs.jsonl | sed "s#$R36#R36#; s#$R37D#R37D#"
tmux new-session -d -s dot_r38_prep -c "$src" "$PY -u scripts/r38_prep.py --edu $EDU --cruxeval $CRUX --r37 $R37D --tokenizer $TOKJ --out $R38D > $out/r38prep.log 2>&1" && echo "PREP STARTED"
EV37="--data $R37D --cruxeval $CRUX --math-requests $src/resources/downstream_math_20261216/requests_math.json.gz --math-meta $src/resources/downstream_math_20261216/requests_math_meta.npz --tokenizer $TOKJ"
ENV="CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
waitall() {
  cat <<W
until [ -f $R38D/manifest.json ]; do sleep 30; done
n=0
while [ \$n -lt 5 ]; do
  if [ "\$(nvidia-smi --id=$1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 60
done
echo "GPU $1 free at \$(date -u +%H:%M), data ready"
W
}
for gj in "0 4 A answer" "1 4 B full" "5 5 A answer" "6 5 B full"; do
  set -- $gj; i=$1; s=$2; t=$3; m=$4
  {
    waitall $i
    echo "cd $src"
    echo "CUDA_VISIBLE_DEVICES=$i $ENV $PY -u scripts/r38_sft.py --src $CM/s$s/$A --arm $A --data $R38D --mode $m --seed $s --out $out/run/s$s/$t > $out/train_s${s}_$t.log 2>&1"
    echo "echo \"END train rc \$? \$(date -u +%H:%M)\""
    echo "CUDA_VISIBLE_DEVICES=$i $ENV $PY -u scripts/r38_eval.py --run $out/run/s$s/$t --arm $A --data $R38D --tokenizer $TOKJ --out $out/eval/s$s/$t > $out/eval38_s${s}_$t.log 2>&1"
    echo "echo \"END r38_eval rc \$? \$(date -u +%H:%M)\""
    echo "CUDA_VISIBLE_DEVICES=$i $ENV $PY -u scripts/r37_eval.py --run $out/run/s$s/$t --arm $A --out $out/eval37/s$s/$t $EV37 > $out/eval37_s${s}_$t.log 2>&1"
    echo "echo \"END r37_eval rc \$? \$(date -u +%H:%M)\""
  } > "$out/wait_$i.sh"
  tmux new-session -d -s dot_r38_$i -c "$src" "bash $out/wait_$i.sh > $out/direct_$i.log 2>&1" && echo "WAITING GPU $i r38$t s$s"
done
{
  waitall 7
  echo "cd $src"
  for s in 4 5; do
    echo "CUDA_VISIBLE_DEVICES=7 $ENV $PY -u scripts/r38_eval.py --run $CM/s$s/$A --arm $A --data $R38D --tokenizer $TOKJ --out $out/eval/s$s/CM > $out/eval38_s${s}_CM.log 2>&1"
    echo "echo \"END CM r38_eval s$s rc \$? \$(date -u +%H:%M)\""
  done
} > "$out/wait_7.sh"
tmux new-session -d -s dot_r38_7 -c "$src" "bash $out/wait_7.sh > $out/direct_7.log 2>&1" && echo "WAITING GPU 7 CM evals"
sleep 75
tail -c 1500 $out/r38prep.log
tmux ls | grep -E "dot_r38"
p=$O/dot_o35g_r34pta_20261228; for i in 2 3 4; do echo "PTA GPU $i: $(tail -1 $p/direct_$i.log | cut -c1-160)"; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
