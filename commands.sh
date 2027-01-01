#1 +60+a
#th2-o35g-dot-r54-20260101-a01
printf 'o35g R54 (council R54 agreed 3/3: temp/council/R54/decision.md): after R52 ends on each GPU: (1) inference latency of the R52 arms at M 6/9/12 (lambda), (2) eval-only P7 path disagreement on R52 A3prime s4/s5, (3) R52 gate check on s4+s5 and s6 training ONLY for the arms that pass (none pass -> no training). Never signals a process.\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
R52=$O/dot_o35g_r52wca_20260101
out=$O/dot_o35g_r54_20260101
src=$out/src
P0=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r54; exit 0; fi
[ -f scripts/r54_latency.py ] && [ -f scripts/r54_gate.py ] && [ -f scripts/r54_p7.py ] && [ -f "$R52/job.sh" ] || { echo OLD_SRC_OR_NO_R52; exit 0; }
mkdir -p "$src" "$out/ev"
cp -r efficient_llm scripts eval resources run_experiments.py tests "$src/"
cat > $out/queue.sh <<Q
freegpu() {
  while true; do
    for i in 0 1 2 3 4 5 6 7; do
      busy=0
      for ss in dot_r52_g\$i dot_r54_g\$i dot_r50_g\$i dot_r49_g\$i dot_dra_g\$i dot_r48_g\$i dot_r47_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
      if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then
        sleep 60
        if [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then g=\$i; return; fi
      fi
    done
    sleep 60
  done
}
r52_done() { ! tmux ls 2>/dev/null | grep -q "^dot_r52_g"; }
cd $src
freegpu
echo "latency -> GPU \$g at \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=\$g CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r54_latency.py --rows $data/norm/local_rows_e2x --arms ${P0}wca_a1_eqw2 ${P0}wca_a2_eqw2 ${P0}wca_a3p_eqw2 --out $out/ev/latency.json > $out/ev/latency.log 2>&1
echo "END latency rc \$? \$(date -u +%H:%M)"
for s in 4 5; do
  until [ -f $R52/ev/wca_s\${s}_a3p.json ] && [ -f $R52/run/s\$s/${P0}wca_a0_eqw2/terminal.pt ]; do
    if r52_done; then break; fi
    sleep 60
  done
  if [ ! -f $R52/ev/wca_s\${s}_a3p.json ]; then echo "P7 s\$s SKIPPED: no A3prime eval"; continue; fi
  freegpu
  tmux new-session -d -s dot_r54_g\$g "cd $src; CUDA_VISIBLE_DEVICES=\$g CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r54_p7.py --rows $data/norm/local_rows_e2x --base $R52/run --seed \$s --arm ${P0}wca_a3p_eqw2 --a0 ${P0}wca_a0_eqw2 --out $out/ev/p7_s\$s.json > $out/ev/p7_s\$s.log 2>&1; echo END p7 s\$s rc \\\$? >> $out/ev/p7_s\$s.log"
  echo "P7 s\$s -> GPU \$g at \$(date -u +%H:%M)"
  sleep 20
done
until [ \$(ls $R52/ev/wca_s[45]_a*.json 2>/dev/null | wc -l) -ge 8 ]; do
  if r52_done; then break; fi
  sleep 120
done
if [ \$(ls $R52/ev/wca_s[45]_a*.json 2>/dev/null | wc -l) -lt 8 ] || [ ! -f $out/ev/latency.json ]; then echo "GATE SKIPPED: missing R52 evals or latency \$(date -u +%H:%M)"; exit 0; fi
$PY scripts/r54_gate.py --ev $R52/ev --latency $out/ev/latency.json --prefix $P0 --out $out/ev/gate.json > $out/ev/gate.log 2>&1
cat $out/ev/gate.log
ARMS=\$(grep '^S6_ARMS' $out/ev/gate.log | cut -d' ' -f2-)
echo "S6 arms: [\$ARMS] at \$(date -u +%H:%M)"
for k in \$ARMS; do
  freegpu
  tmux new-session -d -s dot_r54_g\$g "bash $R52/job.sh 6 \$g \$k > $out/direct_s6_\$k.log 2>&1"
  echo "s6 \$k -> GPU \$g at \$(date -u +%H:%M)"
  sleep 20
done
echo "QUEUE DONE \$(date -u +%H:%M)"
Q
tmux new-session -d -s dot_r54_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 30
cat $out/queue.log
tmux ls | grep -E "dot_r5"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
