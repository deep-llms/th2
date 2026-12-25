#1 +240+a
#th2-wbpa-dot-varbind-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'EVALUATION ONLY (council R09, Codex proposal, Gemini agreed with the k = 1 gate): variable binding on E3 s4 and plain r32 2x s4 - REPL transcripts, four copy chains of length k = 1 / 2 / 4, rank of the queried digit among the four - at 1 / 2 / 4 / 8 / 16 / 32 loops; on the GPU of the chain24 cap-8 pilot (light, shares it); stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
pout=$O/dot_varbind_20261226
psrc=$pout/src
if [ -e "$pout" ]; then echo VARBIND_ALREADY_STARTED; tail -n 8 "$pout"/log_*.txt 2>/dev/null; exit 0; fi
g=$(grep -o 'CUDA_VISIBLE_DEVICES=[0-9]*' $O/dot_chainpilot2_20261226/job_b.sh 2>/dev/null | head -n 1 | cut -d= -f2)
test -n "$g" || { echo NO_PILOT_GPU; exit 0; }
room=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' -v g="$g" '$1 == g {print $3 - $2}')
echo "varbind on GPU $g (free MiB $room)"; [ "${room:-0}" -ge 40960 ] || { echo NOT_ENOUGH_ROOM; exit 0; }
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
test -f "$psrc/resources/varbind_20261226.json" || { echo PROMPTS_MISSING; exit 0; }
cat > "$pout/job.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
CUDA_VISIBLE_DEVICES=$g "$PY" -u -m scripts.varbind_probe score --prompts resources/varbind_20261226.json --run "$O/dot_wbpa_e3x_20261225/run/s4/${P}tr_m4b2_eqtx_2x" --arm ${P}tr_m4b2_eqtx_2x --seed 4 --device cuda --output "$pout/e3" > "$pout/log_e3.txt" 2>&1
CUDA_VISIBLE_DEVICES=$g "$PY" -u -m scripts.varbind_probe score --prompts resources/varbind_20261226.json --run "$O/dot_wbpa_l284_20261224/run/s4/${P}tr_r32b8_eqw2_2x" --arm ${P}tr_r32b8_eqw2_2x --seed 4 --device cuda --output "$pout/plain" > "$pout/log_plain.txt" 2>&1
JOB
tmux new-session -d -s dot_varbind "bash $pout/job.sh > $pout/log_job.txt 2>&1"
sleep 200
cat "$pout"/log_e3.txt "$pout"/log_plain.txt 2>/dev/null | grep -v Warning | tail -n 16
echo '--- chain pilots'
cat $O/dot_chainpilot2_20261226/log_job_a.txt $O/dot_chainpilot2_20261226/log_job_b.txt 2>/dev/null | tail -n 40
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
