#1 +60+a
#th2-o35g-dot-r38b-20261229-a01
printf 'o35g (R38b, user 29 Dec: DC-DOT was never trained with code / math data): the R37 CM continued training (16,384 steps, R ~ U{1..6} full gradient, LR 10%%, 19 DCLM + 7 OpenCoder + 1 CodeI/O + 5 FineMath rows) from the R30 DC-full fits: s4 / s5 on GPUs 2 / 3; the paired control R37 CM s6 on GPU 4; DC-CM s6 on GPU 7 after the R38 CM evaluations end; each fit + downstream (native / r4 / r8) + r37_eval; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
R36=/mnt/local/_data/deep-llms_th2/dot_r36_data_20261229
R37D=/mnt/local/_data/deep-llms_th2/dot_r37_data_20261229
out=$O/dot_o35g_r38b_20261229
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
DCA=${P}tr_m2b2_sph1_dc_r37CM_ft
CMA=${P}tr_m2b2_sph1_r37CM_ft
TOKJ=$data/tokenizer/tokenizer.json
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r38b; exit 0; fi
for s in 4 5 6; do [ -f $O/dot_o35g_r30dc_20261228/run/s$s/${P}tr_m2b2_sph1_dc_eqt_2x/terminal.pt ] || { echo "NO DC-full s$s"; exit 0; }; done
[ -f $O/dot_o35g_r30dc_20261228/run/s6/${P}tr_m2b2_sph1_eqt_2x/terminal.pt ] || { echo "NO M3 s6"; exit 0; }
mkdir -p "$src/docs/results/local_rows_20261126" "$out/eval"
cp -r efficient_llm scripts eval resources run_experiments.py tests "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "tr_m2b2_sph1_dc_r37CM_ft" "$src/efficient_llm/warm_order/loop_screen.py" || { echo OLD_SRC; exit 0; }
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
common="--base $out/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-depths 4 8 --downstream-meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DOT_R37_DATA=$R37D"
EV="--data $R37D --cruxeval $R36/cruxeval-org--cruxeval/test.jsonl --math-requests $src/resources/downstream_math_20261216/requests_math.json.gz --math-meta $src/resources/downstream_math_20261216/requests_math_meta.npz --tokenizer $TOKJ"
waitgpu() {
  cat <<W
n=0
while [ \$n -lt 5 ]; do
  if [ "\$(nvidia-smi --id=$1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 60
done
echo "GPU $1 free at \$(date -u +%H:%M)"
W
}
for gj in "2 4 $DCA DC" "3 5 $DCA DC" "4 6 $CMA CM" "7 6 $DCA DC"; do
  set -- $gj; i=$1; s=$2; A=$3; t=$4
  {
    [ "$i" = 7 ] && echo "while tmux has-session -t dot_r38_7 2>/dev/null; do sleep 60; done"
    waitgpu $i
    echo "cd $src"
    echo "$PY -u scripts/node_direct_jobs.py $common --gpu $i --job $s:$A"
    echo "echo \"END fit+downstream rc \$? \$(date -u +%H:%M)\""
    echo "CUDA_VISIBLE_DEVICES=$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r37_eval.py --run $out/run/s$s/$A --arm $A --out $out/eval/s$s/$t $EV > $out/eval_s${s}_$t.log 2>&1"
    echo "echo \"END r37_eval rc \$? \$(date -u +%H:%M)\""
  } > "$out/wait_$i.sh"
  tmux new-session -d -s dot_r38b_$i -c "$src" "bash $out/wait_$i.sh > $out/direct_$i.log 2>&1" && echo "WAITING GPU $i $t s$s"
done
sleep 20
r38=$O/dot_o35g_r38_20261229
echo "== r38 prep"; tail -c 1500 $r38/r38prep.log; ls /mnt/local/_data/deep-llms_th2/dot_r38_data_20261229 2>/dev/null | tr '\n' ' '; echo
for i in 0 1 5 6 7; do echo "R38 GPU $i: $(tail -2 $r38/direct_$i.log | tr '\n' ' ' | cut -c1-160)"; done
tmux ls | grep -E "dot_r38"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
