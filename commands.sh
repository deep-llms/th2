#1 +60+a
#th2-o35g-dot-r31dbf-20261228-a01
printf 'o35g (council R31, all three agree): DBF-DOT (dual-bus hand-off / exit sub-layer fork, +18,432 params) on M3 + sph1 d768, 2x, 170,752 steps, seeds 4 / 5 on GPUs 3 / 4 in place of the R30 DC-shared s4 / DC-exit s4 waiters (those controls now wait for DC-full to pass); a waiter that already started its job is kept; results go to the R30 run folder next to the M3 + sph1 base; stops only my own not-yet-started waiter sessions dot_r30w_3 / dot_r30w_4\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
r30=$O/dot_o35g_r30dc_20261228
out=$O/dot_o35g_r31dbf_20261228
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep -E "dot_r31w|dot_r30w"; exit 0; fi
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "def install_dbf" "$src/scripts/dbf_dot.py" && grep -q "tr_m2b2_sph1_{_tag}_eqt_2x" "$src/efficient_llm/warm_order/loop_screen.py" && grep -q "only at the" "$src/scripts/dbf_dot.py" || { echo OLD_SRC; exit 0; }
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
common="--base $r30/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1"
(cd "$src" && "$PY" scripts/node_direct_jobs.py $common --gpu 3 --job "4:${P}tr_m2b2_sph1_dbf_eqt_2x" --dry-run 2>/dev/null | head -1 | cut -c1-160)
s1=$O/dot_o35g_sph1_20261227/run
for gj in "3 4:${P}tr_m2b2_sph1_dbf_eqt_2x $s1/direct_s5_${P}tr_cap2_sph1_eqtx_2x.json" "4 5:${P}tr_m2b2_sph1_dbf_eqt_2x $s1/direct_s6_${P}tr_cap2_sph1_eqtx_2x.json"; do
  set -- $gj; i=$1; j=$2; st=$3
  if grep -q "starting" "$r30/direct_$i.log" 2>/dev/null; then echo "GPU $i: the R30 waiter already started its job, kept: $(tail -1 $r30/direct_$i.log | cut -c1-100)"; continue; fi
  tmux has-session -t dot_r30w_$i 2>/dev/null && tmux kill-session -t dot_r30w_$i && echo "stopped my waiter dot_r30w_$i (it had not started a job)"
  cat > "$out/wait_$i.sh" <<RUN
until grep -q '"ended"' "$st" 2>/dev/null; do sleep 60; done
n=0
while [ \$n -lt 5 ]; do
  if [ "\$(nvidia-smi --id=$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 60
done
echo "GPU $i free at \$(date -u +%H:%M), starting $j"
cd $src
exec $PY -u scripts/node_direct_jobs.py $common --gpu $i --job $j
RUN
  tmux new-session -d -s dot_r31w_$i -c "$src" "bash $out/wait_$i.sh > $out/direct_$i.log 2>&1"
  echo "WAITING GPU $i $j" | sed "s/$P//"
done
sleep 5
tmux ls | grep -E "dot_r31w|dot_r30w|dot_r25dclm"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
