#1 +40+a
#th2-o35g-dot-r31w567-20261228-a01
printf 'o35g (council R31 schedule): waiters for DBF-DOT s6 (GPU 5) and DBF-shared s4 (GPU 6), each starting when the R30 DC-full job on that GPU has ended and the GPU is free for five minutes; GPU 7 stays for the DC controls if DC-full passes; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
r30=$O/dot_o35g_r30dc_20261228
out=$O/dot_o35g_r31dbf_20261228
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
[ -d "$src" ] || { echo NO_R31_SRC; exit 0; }
common="--base $r30/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1"
for gj in "5 6:${P}tr_m2b2_sph1_dbf_eqt_2x $r30/run/direct_s4_${P}tr_m2b2_sph1_dc_eqt_2x.json" "6 4:${P}tr_m2b2_sph1_dbfsh_eqt_2x $r30/run/direct_s5_${P}tr_m2b2_sph1_dc_eqt_2x.json"; do
  set -- $gj; i=$1; j=$2; st=$3
  if tmux has-session -t dot_r31w_$i 2>/dev/null; then echo "ALREADY dot_r31w_$i"; continue; fi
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
sleep 3
tmux ls | grep -E "dot_r31w"
for f in $r30/run/s*/*/progress.json; do echo "${f#$r30/run/} $(tr -d '\n ' < $f | grep -o '"elapsed":[0-9.]*\|"step":[0-9]*' | tr '\n' ' ')" | sed "s/$P//"; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
