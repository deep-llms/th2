#1 +60+a
#th2-o35g-dot-r39-20261229-a01
printf 'o35g (council R39, temp/council/R39/03_claude_plan.md): the R38-A answer-loss recipe (4,096 steps from R37 CM, R ~ U{1..6} full gradient) with two inter-loop links: SBR (mid-core minus end-core, 49k params) s4 / s5 on GPUs 1 / 5, ASM (antisymmetric doubling segment merge, 98k params) s4 on GPU 6 and s5 on GPU 0 after the R39 diagnostic; each scored on the full R38 cal / test at R1-R6 and with the link off at R4-R6; GPUs 1 / 5 then rescore R38-A s4 / s5 on the same full sets; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
R38D=/mnt/local/_data/deep-llms_th2/dot_r38_data_20261229
out=$O/dot_o35g_r39_20261229
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_m2b2_sph1
CMA=${P}_r37CM_ft
CM=$O/dot_o35g_r37_20261229/run
R38=$O/dot_o35g_r38_20261229
TOKJ=$data/tokenizer/tokenizer.json
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r39_; exit 0; fi
mkdir -p "$src/docs/results/local_rows_20261126" "$out/eval"
cp -r efficient_llm scripts eval resources run_experiments.py tests "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "def install_link" "$src/scripts/r39_links.py" && grep -q "src-arm" "$src/scripts/r38_sft.py" && grep -q "link-off" "$src/scripts/r38_eval.py" || { echo OLD_SRC; exit 0; }
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
ENV="CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
EVF="--data $R38D --tokenizer $TOKJ --limit 100000 --pairs 100000"
waitgpu() {
  cat <<W
n=0
while [ \$n -lt 3 ]; do
  if [ "\$(nvidia-smi --id=$1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 30
done
echo "GPU $1 free at \$(date -u +%H:%M)"
W
}
for gj in "1 4 sbr" "5 5 sbr" "6 4 asm" "0 5 asm"; do
  set -- $gj; i=$1; s=$2; k=$3; A=${P}_r37CM_${k}_ft
  {
    [ "$i" = 0 ] && echo "while tmux has-session -t dot_r39diag_0 2>/dev/null; do sleep 30; done"
    waitgpu $i
    echo "cd $src"
    echo "CUDA_VISIBLE_DEVICES=$i $ENV $PY -u scripts/r38_sft.py --src $CM/s$s/$CMA --src-arm $CMA --arm $A --data $R38D --mode answer --seed $s --out $out/run/s$s/$k > $out/train_s${s}_$k.log 2>&1"
    echo "echo \"END train rc \$? \$(date -u +%H:%M)\""
    echo "CUDA_VISIBLE_DEVICES=$i $ENV $PY -u scripts/r38_eval.py --run $out/run/s$s/$k --arm $A $EVF --depths 1 2 3 4 5 6 --out $out/eval/s$s/$k > $out/eval_s${s}_$k.log 2>&1"
    echo "echo \"END eval rc \$? \$(date -u +%H:%M)\""
    echo "CUDA_VISIBLE_DEVICES=$i $ENV $PY -u scripts/r38_eval.py --run $out/run/s$s/$k --arm $A $EVF --depths 4 5 6 --link-off --out $out/eval/s$s/${k}_off > $out/eval_s${s}_${k}_off.log 2>&1"
    echo "echo \"END eval off rc \$? \$(date -u +%H:%M)\""
    if [ "$k" = sbr ]; then
      echo "CUDA_VISIBLE_DEVICES=$i $ENV $PY -u scripts/r38_eval.py --run $R38/run/s$s/A --arm $CMA $EVF --depths 1 2 3 4 5 6 --out $out/eval/s$s/A > $out/eval_s${s}_A.log 2>&1"
      echo "echo \"END eval A rc \$? \$(date -u +%H:%M)\""
    fi
  } > "$out/wait_$i.sh"
  tmux new-session -d -s dot_r39_$i -c "$src" "bash $out/wait_$i.sh > $out/direct_$i.log 2>&1" && echo "WAITING GPU $i $k s$s"
done
sleep 30
d=$O/dot_o35g_r39diag_20261229; echo "== diag: $(tail -2 $d/direct_0.log | tr '\n' ' ')"; for f in $d/diag_*.log; do echo "-- $(basename $f)"; grep -E "^(edu|opc|finemath) |Error|Trace" $f | cut -c1-900; done
b=$O/dot_o35g_r38b_20261229; for i in 2 3 4 7; do echo "R38b GPU $i: $(tail -2 $b/direct_$i.log | tr '\n' ' ' | cut -c1-200)"; done
tmux ls | grep -E "dot_r3"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
