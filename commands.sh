#1 +300+a
#th2-wbpa-dot-hfz-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'EVALUATION ONLY (prior check for sdc: Geiping, Yang & Su 2510.14961 freeze a token once its relative change falls below a threshold): one-way hard freeze (0.03 / 0.1 / 0.25) and a hard reversible gate (0.25) beside sdc past the cap, on the chain8 / chain12 cap-4 checkpoints and the DCLM r2fix fit; also prints the earlier sdc results in full; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
s1=$O/dot_sdclm_20261226
echo '=== r2fix (earlier)'; grep -v Warning $s1/log_r2fix.txt 2>/dev/null | grep NLL
echo '=== chain12 sdcm (earlier)'; grep -v Warning $s1/log_chain12.txt 2>/dev/null | grep -E "R(4|8|16|32) "
pout=$O/dot_hfz_20261226
psrc=$pout/src
if [ -e "$pout" ]; then echo HFZ_ALREADY_STARTED; exit 0; fi
ga=$(grep -o 'CUDA_VISIBLE_DEVICES=[0-9]*' $s1/job_lm.sh | head -n 1 | cut -d= -f2); gb=$(grep -o 'CUDA_VISIBLE_DEVICES=[0-9]*' $s1/job_chain.sh | head -n 1 | cut -d= -f2)
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
grep -q hgate "$psrc/scripts/chain_post_cap_eval.py" || { echo OLD_SCRIPT; exit 0; }
echo "hard-freeze controls on GPU $gb (chain) and $ga (r2fix)"
cat > "$pout/job_chain.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
CUDA_VISIBLE_DEVICES=$gb "$PY" -u -m scripts.chain_post_cap_eval --run $O/dot_chain8_20261226/cap4/s4 --chain-len 8 --queries 8 --cap 4 --configs hfz0.03 hfz0.1 hfz0.25 hgate0.25 --device cuda --output "$pout/chain8" > "$pout/log_chain8.txt" 2>&1
CUDA_VISIBLE_DEVICES=$gb "$PY" -u -m scripts.chain_post_cap_eval --run $O/dot_chain12_20261226/cap4/chain24_dot/s4 --chain-len 12 --queries 8 --cap 4 --configs hfz0.03 hfz0.1 hfz0.25 hgate0.25 --depths 1 2 4 6 8 12 16 24 32 --device cuda --output "$pout/chain12" > "$pout/log_chain12.txt" 2>&1
JOB
cat > "$pout/job_lm.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
CUDA_VISIBLE_DEVICES=$ga "$PY" -u -m scripts.lm_post_cap_eval --rows "$data/norm/local_rows_e2x" --run "$O/dot_wbpa_l250_20261217/run/s4/${P}r2fix_eqw2" --arm ${P}r2fix_eqw2 --seed 4 --cap 2 --configs hfz0.03 hfz0.1 hgate0.25 sdcm0.35 --device cuda --output "$pout/r2fix" > "$pout/log_r2fix.txt" 2>&1
JOB
tmux new-session -d -s dot_hfz_ch "bash $pout/job_chain.sh"
tmux new-session -d -s dot_hfz_lm "bash $pout/job_lm.sh"
sleep 240
echo '=== chain8 hard controls'; grep -v Warning "$pout"/log_chain8.txt 2>/dev/null | grep -E "R(4|16|32) "
echo '=== r2fix hard controls'; grep -v Warning "$pout"/log_r2fix.txt 2>/dev/null | grep NLL
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
