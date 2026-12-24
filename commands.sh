#1 +40+a
#th2-wbpa-dot-entropy-20261225-a01
set -uo pipefail
printf 'EVALUATION ONLY (no training, never signals a process): per-token NLL / entropy / top-1 at 4 / 8 / 16 / 32 loops of the plain r32 2x fits (s4 L284, s5 L284b), on a GPU that already runs a pool job\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
out=$O/dot_entropy_20261225
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then echo ALREADY_STARTED; tail -n 8 "$out"/log_*.txt 2>/dev/null; cat "$out"/*.sha256 2>/dev/null; exit 0; fi
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
test -f "$src/scripts/node_token_entropy.py" || { echo NO_SCRIPT_IN_SRC; exit 0; }
r4=$O/dot_wbpa_l284_20261224/run/s4/${P}tr_r32b8_eqw2_2x
r5=$O/dot_wbpa_l284b_20261224/run/s5/${P}tr_r32b8_eqw2_2x
test -f "$r4/terminal.pt" && test -f "$r5/terminal.pt" && echo found_both || { echo MISSING; exit 0; }
gpu=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '$2 > 1024 && ($3 - $2) >= 40960 {print $3 - $2, $1}' | sort -n -r | head -n 1 | awk '{print $2}')
test -n "$gpu" || { echo NO_GPU_WITH_ROOM; exit 0; }
echo "on GPU $gpu"
cat > "$out/job.sh" <<JOB
cd "$src"
CUDA_VISIBLE_DEVICES=$gpu "$PY" -u scripts/node_token_entropy.py --rows "$data/norm/local_rows_e2x" --run "$r4" --arm ${P}tr_r32b8_eqw2_2x --seed 4 --steps 4 8 16 32 --device cuda --output "$out/s4_plain2x" > "$out/log_s4.txt" 2>&1
CUDA_VISIBLE_DEVICES=$gpu "$PY" -u scripts/node_token_entropy.py --rows "$data/norm/local_rows_e2x" --run "$r5" --arm ${P}tr_r32b8_eqw2_2x --seed 5 --steps 4 8 16 32 --device cuda --output "$out/s5_plain2x" > "$out/log_s5.txt" 2>&1
cd "$out" && tar -czf entropy_pack_a01.tar.gz s4_plain2x s5_plain2x log_s4.txt log_s5.txt && sha256sum entropy_pack_a01.tar.gz > entropy_pack_a01.sha256 && echo ENTROPY_PACKED
JOB
tmux new-session -d -s dot_entropy "bash $out/job.sh > $out/log_job.txt 2>&1"
for i in $(seq 1 60); do
  grep -q ENTROPY_PACKED "$out/log_job.txt" 2>/dev/null && break
  grep -q -E 'Error|Traceback' "$out"/log_s*.txt 2>/dev/null && break
  sleep 30
done
tail -n 6 "$out"/log_s4.txt "$out"/log_s5.txt "$out"/log_job.txt 2>/dev/null
cat "$out"/entropy_pack_a01.sha256 2>/dev/null
ls -la "$out"
