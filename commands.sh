#1 +60+a
#th2-o35g-dot-r34diag-20261228-a01
printf 'o35g (council R34, all three agree; eval only, no training): DC-full diagnostic - for s4 / s5 / s6 on GPUs 5 / 6 / 7, rescore the M3 + sph1 base and DC-full at r1 / r4 / r8, and DC-full with the commit pass forced to the draft phase (NLL on the 512 measurement rows + per-item 3-task / LAMBADA correct and margin; scripts/r34_dc_diag.py); each job waits in its own tmux until its GPU holds under 8 GB for 2 minutes (the burn holds 2.5 GB); stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
out=$O/dot_o35g_r34diag_20261228
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r34d; exit 0; fi
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "force_draft" "$src/scripts/r34_dc_diag.py" || { echo OLD_SRC; exit 0; }
ls -d $O/dot_o35g_r30dc_20261228/run/s{4,5,6}/${P}tr_m2b2_sph1_{eqt,dc_eqt}_2x/terminal.pt 2>&1 | sed "s|$P||"
for gs in "5 4" "6 5" "7 6"; do
  set -- $gs; i=$1; s=$2
  cat > "$out/wait_$i.sh" <<RUN
n=0
while [ \$n -lt 2 ]; do
  if [ "\$(nvidia-smi --id=$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 60
done
echo "GPU $i free at \$(date -u +%H:%M), starting s$s"
cd $src
CUDA_VISIBLE_DEVICES=$i CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  $PY -u scripts/r34_dc_diag.py --base $O/dot_o35g_r30dc_20261228/run --rows $data/norm/local_rows_e2x \
  --requests $data/downstream/requests.json --meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz \
  --seed $s --base-arm ${P}tr_m2b2_sph1_eqt_2x --dc-arm ${P}tr_m2b2_sph1_dc_eqt_2x --depths 1 4 8 --out $out/s$s
echo "END s$s rc \$? \$(date -u +%H:%M)"
RUN
  tmux new-session -d -s dot_r34d_$i -c "$src" "bash $out/wait_$i.sh > $out/log_$i.txt 2>&1"
  echo "WAITING GPU $i s$s"
done
sleep 45
tmux ls | grep dot_r34d
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
