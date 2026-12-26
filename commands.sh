#1 +240+a
#th2-wbpa-dot-sdclm-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'EVALUATION ONLY (council R12 follow-up): (a) the post-cap stabilisers on the DCLM r2fix s4 fit (always 2 loops in training; NLL explodes past R2) - base / sdc past the cap 0.25 and 0.15 / sdc from pass 2 / rmc - at R 1-16; (b) the past-cap-only sdc on the chain8 and chain12 cap-4 checkpoints; on the two idle GPUs; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
pout=$O/dot_sdclm_20261226
psrc=$pout/src
if [ -e "$pout" ]; then echo SDCLM_ALREADY_STARTED; tail -n 8 "$pout"/log_*.txt 2>/dev/null; exit 0; fi
r2=$O/dot_wbpa_l250_20261217/run/s4/${P}r2fix_eqw2
test -f "$r2/terminal.pt" && echo found_r2fix || { echo R2FIX_MISSING; ls $O/dot_wbpa_l250_20261217/run/s4 2>&1 | head; }
qlen=1; "$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | grep -q '"queue": \[\]' && qlen=0
gpus=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1024 {print $1}' | head -n 2 | tr '\n' ' ')
set -- $gpus
[ $# -ge 1 ] && [ "$qlen" = "0" ] || { echo "NO_IDLE_GPU ($gpus, queue $qlen)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 0; }
ga=$1; gb=${2:-$1}; echo "LM eval on GPU $ga, chain eval on GPU $gb"
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
grep -q sdcm "$psrc/scripts/chain_post_cap_eval.py" && test -f "$psrc/scripts/lm_post_cap_eval.py" || { echo OLD_SCRIPTS; exit 0; }
cat > "$pout/job_lm.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
test -f "$r2/terminal.pt" && CUDA_VISIBLE_DEVICES=$ga "$PY" -u -m scripts.lm_post_cap_eval --rows "$data/norm/local_rows_e2x" --run "$r2" --arm ${P}r2fix_eqw2 --seed 4 --cap 2 --device cuda --output "$pout/r2fix" > "$pout/log_r2fix.txt" 2>&1
JOB
cat > "$pout/job_chain.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
CUDA_VISIBLE_DEVICES=$gb "$PY" -u -m scripts.chain_post_cap_eval --run $O/dot_chain8_20261226/cap4/s4 --chain-len 8 --queries 8 --cap 4 --configs base sdcm0.25 sdcm0.15 sdcm0.35 --device cuda --output "$pout/chain8" > "$pout/log_chain8.txt" 2>&1
CUDA_VISIBLE_DEVICES=$gb "$PY" -u -m scripts.chain_post_cap_eval --run $O/dot_chain12_20261226/cap4/chain24_dot/s4 --chain-len 12 --queries 8 --cap 4 --configs base sdcm0.25 sdcm0.15 sdcm0.35 --depths 1 2 4 6 8 12 16 24 32 --device cuda --output "$pout/chain12" > "$pout/log_chain12.txt" 2>&1
JOB
tmux new-session -d -s dot_sdclm_lm "bash $pout/job_lm.sh"
tmux new-session -d -s dot_sdclm_ch "bash $pout/job_chain.sh"
sleep 210
grep -v Warning "$pout"/log_r2fix.txt 2>/dev/null | tail -n 14
grep -v Warning "$pout"/log_chain8.txt 2>/dev/null | grep -E "R(4|16|32) " | head -12
