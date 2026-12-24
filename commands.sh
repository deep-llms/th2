#1 +90+a
#th2-wbpa-dot-token-nll-20261224-a02
set -uo pipefail
printf 'CPU-ONLY EVALUATION (no GPU, no training, never signals a process): per-token NLL at 4 / 8 / 32 loops of the selector fit: plain r32 2x seed 5 (L284b)\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
out=$O/dot_token_nll_20261224
test -d "$out/src" || { echo NO_SRC; exit 0; }


P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
B=$O/dot_wbpa_l284b_20261224/run/s5
for a in tr_r32b8_eqw2_2x; do test -f "$B/$P$a/terminal.pt" && echo "found $a" || echo "MISSING $a"; done
test -f "$B/${P}tr_r32b8_eqw2_2x/terminal.pt" || { echo SELECTOR_NOT_FINISHED; exit 0; }
for a in tr_r32b8_eqw2_2x; do
  cat > "$out/job5_$a.sh" <<JOB
cd "$out/src"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 nice -n 10 "$PY" -u scripts/node_token_nll.py --rows "$data/norm/local_rows_e2x" --run "$B/$P$a" --arm $P$a --seed 5 --steps 4 8 32 --device cpu --threads 12 --output "$out/s5_$a"
JOB
  tmux new-session -d -s "toknll5_$a" "bash $out/job5_$a.sh > $out/log5_$a.txt 2>&1"
done
sleep 70
tmux ls 2>&1 | grep toknll
tail -n 3 "$out"/log_*.txt
