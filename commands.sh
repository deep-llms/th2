#1 +60+a
#th2-o35g-dot-r58c6-20260101-a01
printf 'o35g R58 (councils R56 agy 02 + Codex 01: repeat the five R49 loop-varying C6 arms on s5 so the C6 scatter is not one seed per arm; user 1 Jan: judge fairly): cpostpre / cprepost / corderalt / head3_f10 / bank_qkv_f10, eqw2 recipe, d768 (1,6,1), DCLM, 1x, s5, then r39 contraction, r44 sublayer gain, loop_stationarity. Never signals a process.\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
R36=/mnt/local/_data/deep-llms_th2/dot_r36_data_20261229
R37D=/mnt/local/_data/deep-llms_th2/dot_r37_data_20261229
D41=/mnt/local/_data/deep-llms_th2/dot_r41_data_20261229
out=$O/dot_o35g_r58c6_20260101
src=$out/src
P0=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
P=${P0}tr_
TOKJ=$data/tokenizer/tokenizer.json
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r58; exit 0; fi
[ -f $D41/manifest.json ] || { echo NO_R41_DATA; exit 0; }
mkdir -p "$src/docs/results/local_rows_20261126" "$out/eval" "$out/diag" "$out/gain"
cp -r efficient_llm scripts eval resources run_experiments.py tests "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "m6b2_sph1_d1536_eqt_2x" "$src/efficient_llm/warm_order/loop_screen.py" && grep -q "head3_f10\|_tag in (.tail3., .head3." "$src/efficient_llm/warm_order/loop_screen.py" && grep -q core_in_len "$src/scripts/loop_stationarity.py" || { echo OLD_SRC; exit 0; }
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
base="--base $out/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-r1 --downstream-depths 4 8 --downstream-meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1"
EV="--data $D41 --cruxeval $R36/cruxeval-org--cruxeval/test.jsonl --math-requests $src/resources/downstream_math_20261216/requests_math.json.gz --math-meta $src/resources/downstream_math_20261216/requests_math_meta.npz --tokenizer $TOKJ"
cat > $out/job.sh <<J
s=\$1; i=\$2; tag=\$3; A=\$4; kind=\$5
cd $src
if [ "\$kind" = h1 ]; then extra="DOT_R37_DATA=$D41"; rows=$D41; else extra=""; rows=$R37D; fi
$PY -u scripts/node_direct_jobs.py $base \$extra --gpu \$i --job \$s:\$A
echo "END s\$s \$tag fit+downstream rc \$? \$(date -u +%H:%M)"
if [ "\$kind" = h1 ]; then
  CUDA_VISIBLE_DEVICES=\$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r37_eval.py --run $out/run/s\$s/\$A --arm \$A --out $out/eval/s\$s/\$tag --depths 1 2 3 4 5 6 8 12 16 $EV > $out/eval_s\${s}_\$tag.log 2>&1
  echo "END s\$s \$tag r37_eval rc \$? \$(date -u +%H:%M)"
fi
CUDA_VISIBLE_DEVICES=\$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r39_contraction.py --run $out/run/s\$s/\$A --arm \$A --rows \$rows --out $out/diag/s\$s/\$tag --rmax 12 --n 32 --sources edu opc finemath > $out/diag_s\${s}_\$tag.log 2>&1
echo "END s\$s \$tag diag rc \$? \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=\$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r44_sublayer_gain.py --run $out/run/s\$s/\$A --arm \$A --rows $D41 --out $out/gain/s\$s/\$tag --rmax 6 --n 32 --sources edu opc finemath > $out/gain_s\${s}_\$tag.log 2>&1
echo "END s\$s \$tag gain rc \$? \$(date -u +%H:%M)"
if [ "\$kind" = stat ]; then
  mkdir -p $out/stat
  CUDA_VISIBLE_DEVICES=\$i $PY -I scripts/loop_stationarity.py --rows $data/norm/local_rows_e2x --run $out/run \$s \$A > $out/stat/s\${s}_\$tag.jsonl 2> $out/stat/s\${s}_\$tag.err
  echo "END s\$s \$tag stationarity rc \$? \$(date -u +%H:%M)"
fi
J
cat > $out/queue.sh <<Q
for jb in "5 cpostpre ${P0}cpostpre_eqw2 stat" "5 cprepost ${P0}cprepost_eqw2 stat" "5 corderalt ${P0}corderalt_eqw2 stat" "5 head3 ${P0}head3_f10_eqw2 stat" "5 bank_qkv ${P0}bank_qkv_f10_eqw2 stat"; do
  set -- \$jb
  while true; do
    for i in 0 1 2 3 4 5 6 7; do
      busy=0
      for ss in dot_r58_g\$i dot_r54_g\$i dot_r52_g\$i dot_r49_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
      if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then
        tmux new-session -d -s dot_r58_g\$i "bash $out/job.sh \$1 \$i \$2 \$3 \$4 > $out/direct_s\$1_\$2.log 2>&1"
        echo "s\$1 \$2 -> GPU \$i at \$(date -u +%H:%M)"; sleep 20; break 2
      fi
    done
    sleep 60
  done
done
Q
tmux new-session -d -s dot_r58_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 45
cat $out/queue.log
tmux ls | grep -E "dot_r5"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
