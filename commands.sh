#1 +60+a
#th2-o35g-dot-r45-20261230-a01
printf 'o35g (R45, council R45 rounds 1-3): two cross-token links between loops inside attention, pretrained FROM SCRATCH on the R41 H1 mix (20 DCLM + 7 OPC + 5 FineMath rows per step), 1x, M3 + sph1, backprop 2: I7 MVR (36 parameters) and I4 PDV (4,608 parameters); s4 / s5 each; steps = 85,376 / (same-GPU step ratio to H1 M3, measured first in this job); control = the existing R41 H1 M3 s4 / s5; each fit + downstream (r1 / native / r4 / r8) + r37_eval (R1-R16) + loop dynamics + test-time mechanism controls (DOT_R45_MODE); waits for GPUs the R43 jobs leave free; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
R36=/mnt/local/_data/deep-llms_th2/dot_r36_data_20261229
D41=/mnt/local/_data/deep-llms_th2/dot_r41_data_20261229
out=$O/dot_o35g_r45_20261230
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
TOKJ=$data/tokenizer/tokenizer.json
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r45; exit 0; fi
[ -f $D41/manifest.json ] || { echo NO_R41_DATA; exit 0; }
mkdir -p "$src/docs/results/local_rows_20261126" "$out/eval" "$out/diag"
cp -r efficient_llm scripts eval resources run_experiments.py tests "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "r45='pdv'" "$src/efficient_llm/warm_order/loop_screen.py" || { echo OLD_SRC; exit 0; }
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
common="--base $out/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-r1 --downstream-depths 4 8 --downstream-meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DOT_R37_DATA=$D41"
EV="--data $D41 --cruxeval $R36/cruxeval-org--cruxeval/test.jsonl --math-requests $src/resources/downstream_math_20261216/requests_math.json.gz --math-meta $src/resources/downstream_math_20261216/requests_math_meta.npz --tokenizer $TOKJ"
cat > $out/job.sh <<J
s=\$1; i=\$2; t=\$3; A=${P}m2b2_sph1_\${t}_cmpre_1x
cd $src
$PY -u scripts/node_direct_jobs.py $common --gpu \$i --job \$s:\$A
echo "END s\$s \$t fit+downstream rc \$? \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=\$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r37_eval.py --run $out/run/s\$s/\$A --arm \$A --out $out/eval/s\$s/\$t --depths 1 2 3 4 5 6 8 12 16 $EV > $out/eval_s\${s}_\$t.log 2>&1
echo "END s\$s \$t r37_eval rc \$? \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=\$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r39_contraction.py --run $out/run/s\$s/\$A --arm \$A --rows $D41 --out $out/diag/s\$s/\$t --rmax 12 --n 32 --sources edu opc finemath > $out/diag_s\${s}_\$t.log 2>&1
echo "END s\$s \$t diag rc \$? \$(date -u +%H:%M)"
if [ "\$t" = mvr ]; then MODES="off self frz1 frz3"; else MODES="off freeze source dest"; fi
for m in \$MODES; do
  DOT_R45_MODE=\$m CUDA_VISIBLE_DEVICES=\$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r37_eval.py --run $out/run/s\$s/\$A --arm \$A --out $out/eval_ctrl/s\$s/\$t/\$m --depths 1 2 3 4 6 8 --crux-limit 100 --arith-limit 50 $EV > $out/ctrl_s\${s}_\${t}_\$m.log 2>&1
  echo "END s\$s \$t ctrl \$m rc \$? \$(date -u +%H:%M)"
done
J
cat > $out/timing.sh <<W
# Codex R43/01, Gemini R45/12: measure the MVR / PDV step-time ratios to H1 M3 on one free GPU before locking the steps
for i in 0 1 2 3 4 5 6 7; do
  if [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then g=\$i; break; fi
done
[ -z "\${g:-}" ] && { echo "no free GPU"; exit 1; }
echo "timing on GPU \$g at \$(date -u +%H:%M)"
cd $src
CUDA_VISIBLE_DEVICES=\$g DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r33_timing.py --arms ${P}m2b2_sph1_cmpre_1x ${P}m2b2_sph1_mvr_cmpre_1x ${P}m2b2_sph1_pdv_cmpre_1x --steps 300 --warm 60 --out $out/timing.json || exit 1
for t in mvr pdv; do
  N=\$($PY -c "import json; r=json.load(open('$out/timing.json'))['ratio']['${P}m2b2_sph1_'+'\$t'+'_cmpre_1x']; print(int(round(85376 / r / 64)) * 64)")
  echo "ratio-based \$t steps \$N"
  [ "\$N" -ge 78000 ] && [ "\$N" -le 87000 ] || { echo "steps out of range, not launching"; exit 1; }
  sed -i "s/dict(_H1M3, r45='\$t')/dict(_H1M3, r45='\$t', steps=\$N)/" $src/efficient_llm/warm_order/loop_screen.py
  grep -c "r45='\$t', steps=\$N)" $src/efficient_llm/warm_order/loop_screen.py
done
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
W
cat > $out/queue.sh <<Q
bash $out/timing.sh > $out/timing.log 2>&1 || { echo "timing failed at \$(date -u +%H:%M)"; exit 0; }
for st in "4 mvr" "4 pdv" "5 mvr" "5 pdv"; do
  set -- \$st
  while true; do
    for i in 2 3 4 5 6 7 0 1; do
      busy=0
      for ss in dot_r45_g\$i dot_r43_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
      if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then
        sleep 90
        if [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then
          tmux new-session -d -s dot_r45_g\$i "bash $out/job.sh \$1 \$i \$2 > $out/direct_s\$1_\$2.log 2>&1"
          echo "s\$1 \$2 -> GPU \$i at \$(date -u +%H:%M)"; break 2
        fi
      fi
    done
    sleep 60
  done
done
Q
tmux new-session -d -s dot_r45_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 45
cat $out/queue.log
tmux ls | grep -E "dot_r45"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
