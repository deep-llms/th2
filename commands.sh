#1 +60+a
#th2-o35g-dot-r37-20261229-a02
printf 'o35g (council R37): the CM fits stopped at start (the prepared CodeI/O train split holds 20,749 rows < 2 x 16,384; the loader refuses repeats); per Codex R36 make up with OpenCoder: CM = 19 DCLM + 7 OpenCoder + 1 CodeI/O + 5 FineMath (code share 25%%). Move the failed CM run folders aside (mv, nothing deleted), update the batch source copy, rerun CM s4 / s5 on GPUs 0 / 5 (2 free minutes first); the D jobs (GPUs 1 / 6) and the base evaluation (GPU 7) keep running; stops nothing\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
R36=/mnt/local/_data/deep-llms_th2/dot_r36_data_20261229
R37D=/mnt/local/_data/deep-llms_th2/dot_r37_data_20261229
out=$O/dot_o35g_r37_20261229
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
A=${P}tr_m2b2_sph1_r37CM_ft
TOKJ=$data/tokenizer/tokenizer.json
grep -q "('opc', 7), ('codeio', 1)" efficient_llm/warm_order/loop_screen.py || { echo OLD_CHECKOUT; exit 0; }
cp efficient_llm/warm_order/loop_screen.py "$src/efficient_llm/warm_order/loop_screen.py" && grep -c "('opc', 7), ('codeio', 1)" "$src/efficient_llm/warm_order/loop_screen.py"
for s in 4 5; do
  for d in $out/run/s$s/$A $out/run/s$s/qualification-$A $out/run/direct_s${s}_$A.json; do [ -e "$d" ] && mv "$d" "${d}_a01_failed" && echo "moved $(basename $d | sed "s/$P//")"; done
done
mv $out/eval_s4_CM.log $out/eval_s4_CM_a01_failed.log 2>/dev/null; mv $out/eval_s5_CM.log $out/eval_s5_CM_a01_failed.log 2>/dev/null
common="--base $out/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-depths 4 8 --downstream-meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DOT_R37_DATA=$R37D"
EV="--data $R37D --cruxeval $R36/cruxeval-org--cruxeval/test.jsonl --math-requests $src/resources/downstream_math_20261216/requests_math.json.gz --math-meta $src/resources/downstream_math_20261216/requests_math_meta.npz --tokenizer $TOKJ"
for gs in "0 4" "5 5"; do
  set -- $gs; i=$1; s=$2
  if tmux has-session -t dot_r37b_$i 2>/dev/null; then echo "dot_r37b_$i exists"; continue; fi
  cat > "$out/wait2_$i.sh" <<RUN
n=0
while [ \$n -lt 2 ]; do
  if [ "\$(nvidia-smi --id=$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 60
done
echo "GPU $i free at \$(date -u +%H:%M)"
cd $src
$PY -u scripts/node_direct_jobs.py $common --gpu $i --job $s:$A
echo "END fit+downstream rc \$? \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r37_eval.py --run $out/run/s$s/$A --arm $A --out $out/eval/s$s/CM $EV > $out/eval_s${s}_CM.log 2>&1
echo "END r37_eval rc \$? \$(date -u +%H:%M)"
RUN
  tmux new-session -d -s dot_r37b_$i -c "$src" "bash $out/wait2_$i.sh > $out/direct2_$i.log 2>&1" && echo "WAITING GPU $i CM s$s"
done
sleep 5
tmux ls | grep -E "dot_r37"
for i in 1 6; do echo "D GPU $i: $(tail -1 $out/direct_$i.log | cut -c1-150)"; done
tail -2 $out/eval_s4_base.log | cut -c1-200
