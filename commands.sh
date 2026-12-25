#1 +420+a
#th2-wbpa-dot-clpc-depthx4-20261225-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'SUBMIT G3 latent predictive coding (CLPC-Tin; proposed by Gemini, agreed by Codex / Claude): E3 exact + rank-64 prediction of n_e(e_i) from s_(i-1), errors integrated over passes (eta_R = min(1, 8 / R)) into the loop anchor through a zero-init gate; equal time with E3 exact (135,680 steps: the step costs 1.029x), EMA of the errors, predictor trained by its own cosine loss only; seed 4; stops nothing; then EVALUATION ONLY: causal error feedback and predictive-coding probes on E3 exact s4 / s5 again with prefix-only (causal) normalisation, Codex leak fix\n'
date -u
hostname
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
pooldir=$O/dot_pool_20261223
pool=$pooldir/state
out=$O/dot_wbpa_clpc_20261225
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then echo BATCH_ALREADY_SUBMITTED; "$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | tail -n 25; exit 0; fi
test -x "$PY"
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
(cd "$src" && "$PY" -u scripts/node_gpu_pool.py submit --pool "$pool" --base "$out/run" --log "$out/supervisor.log" --rows "$data/norm/local_rows_e2x" --requests "$data/downstream/requests.json" --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta "$src/resources/downstream_math_20261216/downstream_3task_meta.npz" --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 --jobs "4:${P}tr_m4b2_clpc_eqtx_2x") || echo SUBMIT_FAILED
sleep 90
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" 2>/dev/null | grep -E '"[0-9]+": "dot_wbpa_clpc' | sed "s/$P//g" | head -n 3
pout=$O/dot_depthx4_20261225
psrc=$pout/src
if [ -e "$pout" ]; then echo PROBE4_ALREADY_STARTED; tail -n 8 "$pout"/log_s*.txt 2>/dev/null; exit 0; fi
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
grep -q causal_ratio "$psrc/scripts/node_depthx_probe.py" || { echo OLD_SCRIPT_IN_SRC; exit 0; }
r4=$O/dot_wbpa_e3x_20261225/run/s4/${P}tr_m4b2_eqtx_2x
r5=$O/dot_wbpa_seeds_20261225/run/s5/${P}tr_m4b2_eqtx_2x
test -f "$r4/terminal.pt" && test -f "$r5/terminal.pt" && echo found_both || { echo MISSING; exit 0; }
# an idle GPU (no process, the pool queue empty) first; else the GPU of the first probe
gpu=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1024 {print $1}' | head -n 1)
qlen=1; "$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" 2>/dev/null | grep -q '"queue": \[\]' && qlen=0
if [ -n "$gpu" ] && [ "$qlen" = "0" ]; then echo "probe 4 on idle GPU $gpu (pool queue empty)"; else
  gpu=$(grep -o 'CUDA_VISIBLE_DEVICES=[0-9]*' $O/dot_depthx3_20261225/job.sh 2>/dev/null | head -n 1 | cut -d= -f2)
  test -n "$gpu" || { echo NO_FIRST_PROBE_GPU; exit 0; }
  room=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' -v g="$gpu" '$1 == g {print $3 - $2}')
  echo "probe 4 on GPU $gpu next to its job (free MiB $room)"
  [ "${room:-0}" -ge 40960 ] || { echo NOT_ENOUGH_ROOM; exit 0; }
fi
CF="base cef0.01 cef0.03 cef0.1 cefre0.03 cefre0.1 cefperm0.03 cefperm0.1 pc0.1 pcperm0.1"
cat > "$pout/job.sh" <<JOB
cd "$psrc"
CUDA_VISIBLE_DEVICES=$gpu "$PY" -u scripts/node_depthx_probe.py --rows "$data/norm/local_rows_e2x" --run "$r4" --arm ${P}tr_m4b2_eqtx_2x --seed 4 --configs $CF --steps 8 16 32 --sets calibration measurement --batch 8 --device cuda --output "$pout/e3x_s4" > "$pout/log_s4.txt" 2>&1
CUDA_VISIBLE_DEVICES=$gpu "$PY" -u scripts/node_depthx_probe.py --rows "$data/norm/local_rows_e2x" --run "$r5" --arm ${P}tr_m4b2_eqtx_2x --seed 5 --configs $CF --steps 8 16 32 --sets calibration measurement --batch 8 --device cuda --output "$pout/e3x_s5" > "$pout/log_s5.txt" 2>&1
cd "$pout" && tar -czf depthx4_pack_a04.tar.gz e3x_s4/depthx_nll.json e3x_s5/depthx_nll.json log_s4.txt log_s5.txt && sha256sum depthx4_pack_a04.tar.gz > depthx4_pack_a04.sha256 && echo DEPTHX4_PACKED
JOB
tmux new-session -d -s dot_depthx4 "bash $pout/job.sh > $pout/log_job.txt 2>&1"
sleep 200
tail -n 12 "$pout"/log_s4.txt 2>/dev/null
grep -E 'Error|Traceback' "$pout"/log_s*.txt 2>/dev/null | head -5
echo "--- first probe"
tail -n 4 $O/dot_depthx_20261225/log_s4.txt $O/dot_depthx_20261225/log_s5.txt $O/dot_depthx2_20261225/log_s4.txt $O/dot_depthx2_20261225/log_s5.txt 2>/dev/null
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
