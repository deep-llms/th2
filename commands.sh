#1 +40+a
#th2-o35g-dot-r68d2cap2-20260102-a01
printf 'o35g R68 (council R57/67-68: Codex + agy agree): D2-Cap2 replication s6 on o35g, paired with Cap2 s6 from the same machine (R19c). Job 1: per-row NLL of the existing Cap2 s6 terminal.pt on the DCLM measurement rows (new scripts/lm_row_nll.py; if the checkpoint is missing, train Cap2 s6 first). Job 2: train D2-Cap2 s6 (tr_cap2_cac_eqtx_2x, 195,904 steps, 2x, same recipe / data as R19 Cap2), then per-row NLL and 3-task downstream at test tau 1. Primary metric (locked): mean paired per-row dNLL at R1/R2; R4/R8 and downstream reported for stability. Leaves >= 6 GPUs for R67. Never signals a process.\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
r19=$O/dot_o35g_r19c_20261227
out=$O/dot_o35g_r68d2cap2_20260102
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r68; cat $out/queue.log 2>/dev/null; exit 0; fi
[ -f scripts/lm_row_nll.py ] && grep -q "cac-tau" scripts/lm_row_nll.py || { echo OLD_SRC; exit 0; }
mkdir -p "$src/docs/results/local_rows_20261126" "$out/rownll" "$out/ds"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
ls -la $r19/run/s6/${P}tr_cap2_eqtx_2x/terminal.pt 2>&1 | tail -1
common="--base $out/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1"
meta=$src/resources/downstream_math_20261216/downstream_3task_meta.npz
cat > $out/job_cap2.sh <<J
i=\$1
cd $src
run=$r19/run/s6/${P}tr_cap2_eqtx_2x; base=$r19/run
if [ ! -f \$run/terminal.pt ]; then
  echo "Cap2 s6 checkpoint missing -> training it in R68"
  $PY -u scripts/node_direct_jobs.py $common --gpu \$i --job "6:${P}tr_cap2_eqtx_2x"
  echo "END cap2 s6 fit rc \$? \$(date -u +%H:%M)"
  run=$out/run/s6/${P}tr_cap2_eqtx_2x; base=$out/run
fi
CUDA_VISIBLE_DEVICES=\$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u -m scripts.lm_row_nll --rows $data/norm/local_rows_e2x --run \$run --arm ${P}tr_cap2_eqtx_2x --seed 6 --device cuda --output $out/rownll/cap2_s6 > $out/log_rownll_cap2_s6.txt 2>&1
echo "END cap2 s6 rownll rc \$? \$(date -u +%H:%M)"
ls \$run/downstream_items_r*.npz 2>/dev/null | head -8
echo "cap2 s6 downstream items above are reused as-is (not rescored, R19 directory not written)"
J
cat > $out/job_d2.sh <<J
i=\$1
cd $src
$PY -u scripts/node_direct_jobs.py $common --gpu \$i --job "6:${P}tr_cap2_cac_eqtx_2x"
echo "END d2 s6 fit+downstream rc \$? \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=\$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u -m scripts.lm_row_nll --rows $data/norm/local_rows_e2x --run $out/run/s6/${P}tr_cap2_cac_eqtx_2x --arm ${P}tr_cap2_cac_eqtx_2x --seed 6 --cac-tau 1 --device cuda --output $out/rownll/d2_s6_tau1 > $out/log_rownll_d2_s6.txt 2>&1
echo "END d2 s6 rownll tau1 rc \$? \$(date -u +%H:%M)"
for R in 1 2 4 8; do
  CUDA_VISIBLE_DEVICES=\$i $PY -u scripts/node_depth_items.py node-score --base $out/run --seed 6 --arm ${P}tr_cap2_cac_eqtx_2x --requests $data/downstream/requests.json --meta $meta --steps \$R --cfg ev:cac_tau=1 > $out/ds/log_d2_s6_r\$R.txt 2>&1
  echo "END d2 s6 downstream tau1 r\$R rc \$? \$(date -u +%H:%M)"
done
J
cat > $out/queue.sh <<Q
pick() {
  while true; do
    for i in 7 6 4 3 0 2 5 1; do
      busy=0
      for ss in dot_r63_g\$i dot_r64_g\$i dot_r65_g\$i dot_r66_g\$i dot_r67_g\$i dot_r68_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
      if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then echo \$i; return; fi
    done
    sleep 60
  done
}
g=\$(pick); tmux new-session -d -s dot_r68_g\$g "bash $out/job_d2.sh \$g > $out/direct_d2_s6.log 2>&1"; echo "d2 s6 -> GPU \$g at \$(date -u +%H:%M)"; sleep 30
g=\$(pick); tmux new-session -d -s dot_r68_g\$g "bash $out/job_cap2.sh \$g > $out/direct_cap2_s6.log 2>&1"; echo "cap2 s6 rownll -> GPU \$g at \$(date -u +%H:%M)"
Q
tmux new-session -d -s dot_r68_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 40
cat $out/queue.log
tail -n 3 $out/log_rownll_cap2_s6.txt 2>/dev/null
tmux ls | grep -E "dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
