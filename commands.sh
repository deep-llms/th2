#1 +60+a
#th2-o35g-dot-r35-20261228-a01
printf 'o35g (council R35, all three agree, temp/council/R35/08_claude_final.md): continued training of the finished M3 + sph1 fits (16,384 steps on fresh DCLM rows, R ~ U{1..6} with gradient through every pass, LR 10%% of the old peak) with lookup tables in 5 of the 32 rows per step: M (multi-step queries) and S (one-step queries, the same tables) for s4 / s5 on GPUs 0 / 1 / 5 / 6 (fit, native downstream, downstream r4 / r8, then the table evaluation scripts/r35_eval.py); GPU 7: the table evaluation of the source checkpoints s4 / s5 (step 0); every job waits for 5 free minutes under 8 GB; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
out=$O/dot_o35g_r35_20261228
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
B=${P}tr_m2b2_sph1_eqt_2x
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r35; exit 0; fi
TOKJ=$(ls $data/tokenizer/tokenizer.json 2>/dev/null || find $data /mnt/local/_data -maxdepth 4 -name tokenizer.json 2>/dev/null | head -1)
echo "tokenizer: $TOKJ"
[ -n "$TOKJ" ] || { echo NO_TOKENIZER; exit 0; }
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py tests "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "r35_mix" "$src/scripts/loop_screen_study.py" && grep -q "tr_m2b2_sph1_r35{_tag}_ft" "$src/efficient_llm/warm_order/loop_screen.py" || { echo OLD_SRC; exit 0; }
(cd "$src" && DOT_TOKENIZER=$TOKJ CUDA_VISIBLE_DEVICES= $PY -I -c "
import sys; sys.path.insert(0, '.')
sys.path.insert(0, 'tests')
import test_r35_tables as t
t.test_train_rows_canonical_and_shared(); t.test_quads_swap_and_answers(); t.test_single_rows(); print('R35 TABLE TESTS PASS on the node tokenizer')
") || { echo TABLE_TESTS_FAIL; exit 0; }
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
ls -l $O/dot_o35g_r30dc_20261228/run/s4/$B/terminal.pt $O/dot_o35g_r30dc_20261228/run/s5/$B/terminal.pt | cut -c25-
common="--base $out/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-depths 4 8 --downstream-meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DOT_TOKENIZER=$TOKJ"
(cd "$src" && "$PY" scripts/node_direct_jobs.py $common --gpu 0 --job "4:${P}tr_m2b2_sph1_r35M_ft" --dry-run 2>/dev/null | head -3 | cut -c1-160)
wait5() {
  cat <<W
n=0
while [ \$n -lt 5 ]; do
  if [ "\$(nvidia-smi --id=$1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 60
done
echo "GPU $1 free at \$(date -u +%H:%M)"
W
}
for gj in "0 4 M" "1 4 S" "5 5 M" "6 5 S"; do
  set -- $gj; i=$1; s=$2; t=$3; A=${P}tr_m2b2_sph1_r35${t}_ft
  {
    wait5 $i
    echo "cd $src"
    echo "$PY -u scripts/node_direct_jobs.py $common --gpu $i --job $s:$A"
    echo "echo \"END fit+downstream rc \$? \$(date -u +%H:%M)\""
    echo "CUDA_VISIBLE_DEVICES=$i DOT_TOKENIZER=$TOKJ CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r35_eval.py --run $out/run/s$s/$A --arm $A --out $out/eval/s$s/$t > $out/eval_s${s}_$t.log 2>&1"
    echo "echo \"END r35_eval rc \$? \$(date -u +%H:%M)\""
  } > "$out/wait_$i.sh"
  tmux new-session -d -s dot_r35_$i -c "$src" "bash $out/wait_$i.sh > $out/direct_$i.log 2>&1"
  echo "WAITING GPU $i r35$t s$s"
done
mkdir -p $out/eval
{
  wait5 7
  echo "cd $src"
  for s in 4 5; do
    echo "CUDA_VISIBLE_DEVICES=7 DOT_TOKENIZER=$TOKJ CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r35_eval.py --run $O/dot_o35g_r30dc_20261228/run/s$s/$B --arm $B --out $out/eval/s$s/base > $out/eval_s${s}_base.log 2>&1"
    echo "echo \"END base eval s$s rc \$? \$(date -u +%H:%M)\""
  done
} > "$out/wait_7.sh"
tmux new-session -d -s dot_r35_7 -c "$src" "bash $out/wait_7.sh > $out/direct_7.log 2>&1" && echo "WAITING GPU 7 base evals s4 / s5"
sleep 5
tmux ls | grep -E "dot_r3"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
