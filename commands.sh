#1 +60+a
#th2-o35g-dot-r26-step0-20261227-a01
printf 'o35g, R26 step 0 (Gemini): read R25 seeds 4 / 5 / 6 with quad tables (scripts/r25_analysis.py on both batches); launch evaluation-only forced-gate checks on the donor-control and VPub checkpoints (chg0: change feature removed at test; g1: gate open at test; chgrow / chgmean: the feature from an independent problem / its batch mean, Codex R26) in tmux on one free GPU; data rebuild state; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
B=$O/dot_r25_20261227; B6=$O/dot_r25s6_20261227; E=$O/dot_r26_step0_20261227
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
cat $B6/log_w*.txt 2>/dev/null | grep -E "END|WORKER_DONE" | cut -c1-100
for f in $B6/*.log; do tail -c 400 $f | grep -q "Error\|Traceback" && { echo "ERR $f"; tail -4 $f | cut -c1-200; }; done
"$PY" -I scripts/r25_analysis.py $B $B6 2>&1 | cut -c1-260
if [ ! -e "$E" ]; then
  mkdir -p "$E/src"; cp -r efficient_llm scripts eval resources run_experiments.py "$E/src/"
  cat > "$E/run.sh" <<RUN
cd $E/src
for r in $B/carryL_vperm_s4 $B/carryL_vperm_s5 $B6/carryL_vperm_s6 $B/carryL_vpub_s4 $B/carryL_vpub_s5 $B6/carryL_vpub_s6; do
  while [ ! -s \$r/summary.json ]; do sleep 60; done
  n=\$(basename \$r)
  CUDA_VISIBLE_DEVICES=\$1 $PY -u -m scripts.dot_carry_pilot --arm chain24_sph1 --device cuda --linked --depths 1 2 4 6 8 10 12 16 32 --post chg0 g1 chgrow chgmean --eval-sets calibration measurement --eval-run \$r --out $E/\$n > $E/\$n.log 2>&1
  echo "EVAL_DONE \$n rc \$? \$(date -u +%H:%M)"
done
RUN
  g=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
  tmux new-session -d -s dot_r26step0 "bash $E/run.sh $g > $E/log_run.txt 2>&1"
  echo "STEP0_EVAL_STARTED GPU $g"
else
  echo STEP0_ALREADY_STARTED; cat $E/log_run.txt 2>/dev/null
fi
P=$O/dot_rebuild_prep_20261227_o35g_a01
cat $P/exit.txt 2>/dev/null; tail -2 $P/e2x/driver.log 2>/dev/null | cut -c1-160
