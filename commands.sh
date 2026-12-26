#1 +240+a
#th2-wbpa-dot-postcap-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'EVALUATION ONLY (council R12, all three agreed after cross-review): post-cap stabilisers on the finished chain8 cap-4 checkpoint (and chain12 if done) - base, vmean / vhold (Codex), sdc 0.25 (primary) / 0.15 / 0.35 (Gemini E1), rmc / rmcrev (Gemini E2 + Codex control) - at R 1-32; on the chain12 GPU; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
pout=$O/dot_postcap_20261226
psrc=$pout/src
if [ -e "$pout" ]; then echo POSTCAP_ALREADY_STARTED; tail -n 8 "$pout"/log_*.txt 2>/dev/null; exit 0; fi
g=$(grep -o 'CUDA_VISIBLE_DEVICES=[0-9]*' $O/dot_chain12_20261226/job.sh 2>/dev/null | head -n 1 | cut -d= -f2)
test -n "$g" || { echo NO_GPU; exit 0; }
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
grep -q rmcrev "$psrc/scripts/chain_post_cap_eval.py" || { echo OLD_SCRIPT; exit 0; }
echo "post-cap evaluation on GPU $g"
cat > "$pout/job.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
CUDA_VISIBLE_DEVICES=$g "$PY" -u -m scripts.chain_post_cap_eval --run $O/dot_chain8_20261226/cap4/s4 --chain-len 8 --queries 8 --cap 4 --device cuda --output "$pout/chain8" > "$pout/log_chain8.txt" 2>&1
n=0; until test -f $O/dot_chain12_20261226/cap4/chain24_dot/s4/terminal.pt; do n=\$((n+1)); [ \$n -gt 60 ] && break; sleep 30; done
test -f $O/dot_chain12_20261226/cap4/chain24_dot/s4/terminal.pt && CUDA_VISIBLE_DEVICES=$g "$PY" -u -m scripts.chain_post_cap_eval --run $O/dot_chain12_20261226/cap4/chain24_dot/s4 --chain-len 12 --queries 8 --cap 4 --depths 1 2 4 6 8 12 16 24 32 --device cuda --output "$pout/chain12" > "$pout/log_chain12.txt" 2>&1
echo POSTCAP_JOB_DONE
JOB
tmux new-session -d -s dot_postcap "bash $pout/job.sh > $pout/log_job.txt 2>&1"
sleep 200
grep -v Warning "$pout"/log_chain8.txt | grep -E "R(4|16|32) |DONE|Error|Traceback" | head -40
