#1 +60+a
#th2-o35g-dot-r30dc-20261228-a01
printf 'o35g (council R30, all three agree; user: switch to DC-DOT): on the M3 + sph1 base (mean R 3, backprop 2, 170,752 steps, 2x budget, d768): DC-DOT full (draft / commit phases, rank 32) s4 / s5 / s6 on GPUs 5-7; the M3 + sph1 base s4 / s5 / s6, DC-shared s4 and DC-exit s4 on GPUs 0-4; every job waits in its own tmux until its GPU holds under 8 GB (the burn holds 2.5 GB), then runs the pool stage commands (scripts/node_direct_jobs.py: fit, downstream, downstream r1..r32); stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
out=$O/dot_o35g_r30dc_20261228
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r25dclm; exit 0; fi
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "def core_modules" "$src/scripts/dc_dot.py" && grep -q "tr_m2b2_sph1_{_tag}_eqt_2x" "$src/efficient_llm/warm_order/loop_screen.py" && grep -q "Gemini R30: draw once" "$src/scripts/dc_dot.py" || { echo OLD_SRC; exit 0; }
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
common="--base $out/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1"
(cd "$src" && "$PY" scripts/node_direct_jobs.py $common --gpu 5 --job "4:${P}tr_m2b2_sph1_dc_eqt_2x" --dry-run 2>/dev/null | head -2 | cut -c1-160)
# GPUs 0-4 now run the R19 / sph1 DCLM jobs: wait for each one's status file to record the end, then (every GPU) for five
# consecutive minutes under 8 GB, so a gap between two stages of a running job never counts as free
r19=$O/dot_o35g_r19c_20261227/run; s1=$O/dot_o35g_sph1_20261227/run
for gj in "5 4:${P}tr_m2b2_sph1_dc_eqt_2x -" "6 5:${P}tr_m2b2_sph1_dc_eqt_2x -" "7 6:${P}tr_m2b2_sph1_dc_eqt_2x -" \
          "0 4:${P}tr_m2b2_sph1_eqt_2x $r19/direct_s5_${P}tr_cap2_sph_eqtx_2x.json" "1 5:${P}tr_m2b2_sph1_eqt_2x $r19/direct_s6_${P}tr_cap2_eqtx_2x.json" \
          "2 6:${P}tr_m2b2_sph1_eqt_2x $r19/direct_s6_${P}tr_cap2_sph_eqtx_2x.json" "3 4:${P}tr_m2b2_sph1_dcsh_eqt_2x $s1/direct_s5_${P}tr_cap2_sph1_eqtx_2x.json" \
          "4 4:${P}tr_m2b2_sph1_dcex_eqt_2x $s1/direct_s6_${P}tr_cap2_sph1_eqtx_2x.json"; do
  set -- $gj; i=$1; j=$2; st=$3
  cat > "$out/wait_$i.sh" <<RUN
if [ "$st" != "-" ]; then until grep -q '"ended"' "$st" 2>/dev/null; do sleep 60; done; fi
n=0
while [ \$n -lt 5 ]; do
  if [ "\$(nvidia-smi --id=$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 60
done
echo "GPU $i free at \$(date -u +%H:%M), starting $j"
cd $src
exec $PY -u scripts/node_direct_jobs.py $common --gpu $i --job $j
RUN
  tmux new-session -d -s dot_r25dclm_$i -c "$src" "bash $out/wait_$i.sh > $out/direct_$i.log 2>&1"
  echo "WAITING GPU $i $j"
done
sleep 30
tmux ls | grep dot_r25dclm
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
