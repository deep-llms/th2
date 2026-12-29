#1 +60+a
#th2-o35g-dot-r40b-20261229-a01
printf 'o35g (R40, temp/council/R39/07_claude_r40.md): P2 step-time probe of d1536 M3 / M7 + sph1 on GPU 0; P3 SVL-DOT (Stormer-Verlet loop update, 0 params) on the R38-A recipe s4 / s5 on GPUs 5 / 6 + full-set scoring + momentum-cut ablation + loop-dynamics probe; P1 CM-deep s6 on the first free of GPUs 3 / 4 / 1; P1 queue state; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
R37D=/mnt/local/_data/deep-llms_th2/dot_r37_data_20261229
R38D=/mnt/local/_data/deep-llms_th2/dot_r38_data_20261229
out=$O/dot_o35g_r40b_20261229
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_m2b2_sph1
CMA=${P}_r37CM_ft
SVA=${P}_r37CM_svl_ft
CM=$O/dot_o35g_r37_20261229/run
TOKJ=$data/tokenizer/tokenizer.json
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r40b; exit 0; fi
mkdir -p "$src/docs/results/local_rows_20261126" "$out/eval" "$out/diag"
cp -r efficient_llm scripts eval resources run_experiments.py tests "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "kind == 'svl'" "$src/scripts/r39_links.py" && grep -q "sph1_d1536_eqt_2x" "$src/efficient_llm/warm_order/loop_screen.py" && grep -q "svl-mode" "$src/scripts/r38_eval.py" || { echo OLD_SRC; exit 0; }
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
# P2 timing (GPU 0)
{
  waitgpu 0
  echo "cd $src"
  echo "CUDA_VISIBLE_DEVICES=0 DOT_NO_CKPT_MAX=8 $ENV $PY -u scripts/r33_timing.py --arms ${P}_d1536_eqt_2x dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_m6b2_sph1_d1536_eqt_2x --steps 300 --warm 60 --out $out/timing_d1536.json > $out/timing.log 2>&1"
  echo "echo \"END timing rc \$? \$(date -u +%H:%M)\""
} > $out/wait_0.sh
tmux new-session -d -s dot_r40b_0 -c "$src" "bash $out/wait_0.sh > $out/direct_0.log 2>&1" && echo "WAITING GPU 0 timing"
# P3 SVL (GPUs 5 / 6)
for gj in "5 4" "6 5"; do
  set -- $gj; i=$1; s=$2
  {
    waitgpu $i
    echo "cd $src"
    echo "CUDA_VISIBLE_DEVICES=$i $ENV $PY -u scripts/r38_sft.py --src $CM/s$s/$CMA --src-arm $CMA --arm $SVA --data $R38D --mode answer --seed $s --out $out/run/s$s/svl > $out/train_s${s}_svl.log 2>&1"
    echo "echo \"END train rc \$? \$(date -u +%H:%M)\""
    echo "CUDA_VISIBLE_DEVICES=$i $ENV $PY -u scripts/r38_eval.py --run $out/run/s$s/svl --arm $SVA $EVF --depths 1 2 3 4 5 6 --out $out/eval/s$s/svl > $out/eval_s${s}_svl.log 2>&1"
    echo "echo \"END eval rc \$? \$(date -u +%H:%M)\""
    echo "CUDA_VISIBLE_DEVICES=$i $ENV $PY -u scripts/r38_eval.py --run $out/run/s$s/svl --arm $SVA $EVF --depths 4 5 6 --svl-mode cut --out $out/eval/s$s/svl_cut > $out/eval_s${s}_svl_cut.log 2>&1"
    echo "echo \"END eval cut rc \$? \$(date -u +%H:%M)\""
    echo "CUDA_VISIBLE_DEVICES=$i $ENV $PY -u scripts/r39_contraction.py --run $out/run/s$s/svl --arm $SVA --rows $R37D --out $out/diag/s$s --rmax 8 --n 32 --sources edu opc finemath > $out/diag_s$s.log 2>&1"
    echo "echo \"END diag rc \$? \$(date -u +%H:%M)\""
  } > "$out/wait_$i.sh"
  tmux new-session -d -s dot_r40b_$i -c "$src" "bash $out/wait_$i.sh > $out/direct_$i.log 2>&1" && echo "WAITING GPU $i svl s$s"
done
# P1 s6 (paired with R38b CM s6): the R40 P1 batch's own job script, on the first free of GPUs 3 / 4 / 1
p1=$O/dot_o35g_r40p1_20261229
cat > $out/p1s6.sh <<Q
while true; do
  for i in 3 4 1; do
    if ! tmux has-session -t dot_r40p1_g\$i 2>/dev/null && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then
      sleep 90
      if [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then
        tmux new-session -d -s dot_r40p1_g\$i "bash $p1/job.sh 6 \$i > $p1/direct_s6.log 2>&1"; echo "s6 -> GPU \$i at \$(date -u +%H:%M)"; exit 0
      fi
    fi
  done
  sleep 60
done
Q
tmux new-session -d -s dot_r40b_p1s6 "bash $out/p1s6.sh > $out/p1s6.log 2>&1" && echo "P1 s6 QUEUED"
sleep 30
echo "== P1 queue: $(cat $p1/queue.log | tr '\n' ' ')"; for s in 4 5; do echo "P1 s$s: $(tail -2 $p1/direct_s$s.log 2>/dev/null | tr '\n' ' ' | cut -c1-200)"; f=$p1/run/s$s/${P}_r37CMdeep_ft/progress.json; [ -f $f ] && echo "   $(tr -d '\n ' < $f | cut -c1-160)"; done
tmux ls | grep -E "dot_r4"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
