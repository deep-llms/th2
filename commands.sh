#1 +60+a
#th2-wbpa-dot-d2s5-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'Council R13 rule (D2 passed the chain12 gate on s4 with the past-cap hard freeze, so replicate on s5): after the P1 / P2 pilots on the same GPUs - GPU A: D2 chain12 cap 4 s5, then the plain base s5; GPU B: the fixed-tau ablation (tau 0.675 in training) s4; each followed by its post-cap evaluation (base / hfzm 0.1 / 0.15); stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
p12=$O/dot_p12_20261226
pout=$O/dot_d2s5_20261226
psrc=$pout/src
if [ -e "$pout" ]; then echo D2S5_ALREADY_STARTED; exit 0; fi
ga=$(grep -o 'CUDA_VISIBLE_DEVICES=[0-9]*' $p12/job_chain24_async.sh | head -n 1 | cut -d= -f2); gb=$(grep -o 'CUDA_VISIBLE_DEVICES=[0-9]*' $p12/job_chain24_grr.sh | head -n 1 | cut -d= -f2)
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
grep -q chain24_cacfix4 "$psrc/scripts/dot_chain_pilot.py" || { echo OLD_PILOT; exit 0; }
echo "after P1 on GPU $ga: D2 s5 + base s5; after P2 on GPU $gb: fixed-tau s4"
run_one='CUDA_VISIBLE_DEVICES=$G "$PY" -u -m scripts.dot_chain_pilot --arm $ARM --seed $SEED --r-train 2 4 --queries 8 --batch 512 --optim muon --chain-len 12 --depths 1 2 3 4 5 6 7 8 10 12 16 24 32 --device cuda --out "$OUT" > "$OUT.log" 2>&1; CUDA_VISIBLE_DEVICES=$G "$PY" -u -m scripts.chain_post_cap_eval --arm-name $ARM --run "$OUT" --chain-len 12 --queries 8 --cap 4 --configs base hfzm0.1 hfzm0.15 --depths 4 8 16 32 --device cuda --output "$OUT/post" > "$OUT.post.log" 2>&1'
cat > "$pout/job_a.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
PY="$PY"
n=0; while tmux has-session -t dot_p12_chain24_async 2>/dev/null; do n=\$((n+1)); [ \$n -gt 80 ] && break; sleep 30; done
for spec in "chain24_cac4 5" "chain24_dot 5"; do set -- \$spec; G=$ga; ARM=\$1; SEED=\$2; OUT=$pout/\$1_s\$2; $run_one; echo "END \$1 s\$2 \$(date -u +%H:%M)"; done
JOB
cat > "$pout/job_b.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
PY="$PY"
n=0; while tmux has-session -t dot_p12_chain24_grr 2>/dev/null; do n=\$((n+1)); [ \$n -gt 80 ] && break; sleep 30; done
G=$gb; ARM=chain24_cacfix4; SEED=4; OUT=$pout/chain24_cacfix4_s4; $run_one; echo "END cacfix s4 \$(date -u +%H:%M)"
JOB
tmux new-session -d -s dot_d2s5_a "bash $pout/job_a.sh > $pout/log_a.txt 2>&1"
tmux new-session -d -s dot_d2s5_b "bash $pout/job_b.sh > $pout/log_b.txt 2>&1"
sleep 10; tmux ls | grep -E "dot_d2s5|dot_p12"
echo '=== P1 / P2 so far'; for a in chain24_async chain24_grr; do grep -v Warning $p12/log_$a.txt 2>/dev/null | grep -E "^R(4|8|16|32) |DONE"; done
grep -v Warning $p12/log_proj.txt 2>/dev/null | grep -E "R(4|8|16|32) " | cut -c1-70
