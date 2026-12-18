#1 +60+a
#th2-wbpa-dot-window-gradients-cpu-20261218-a01
set -uo pipefail
printf 'CPU-ONLY ANALYSIS (never signals a process; no GPU; writes only window_gradients* and reads l250e_probe*)\n'
date -u
o250=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l250_20261217
src=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l250h_20261218/src
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
mkdir -p "$o250/window_gradients"
cp scripts/dot_window_gradients.py "$o250/window_gradients/dot_window_gradients.py"
cp "$o250/window_gradients/dot_window_gradients.py" "$src/scripts/dot_window_gradients.py" 2>/dev/null || true
test -e "$o250/window_gradients/results.jsonl" || tmux new-session -d -s window_grad_cpu -c "$src" "CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 nice -n 19 $PY -I -W ignore scripts/dot_window_gradients.py --device cpu --rows $data/norm/local_rows_e2x --depth 4 --batches 4 --batch 2 --run $o250/run 4 ${P}tr_m4full_eqw2 --run $o250/run 4 ${P}tr_m4b1_eqw2 --run $o250/run 5 ${P}tr_m4full_eqw2 --run $o250/run 5 ${P}tr_m4b1_eqw2 > $o250/window_gradients/results.jsonl 2> $o250/window_gradients/results.err; CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 nice -n 19 $PY -I -W ignore scripts/dot_window_gradients.py --device cpu --init --rows $data/norm/local_rows_e2x --depth 4 --batches 4 --batch 2 --run $o250/run 4 ${P}tr_m4full_eqw2 > $o250/window_gradients/init.jsonl 2> $o250/window_gradients/init.err"
tmux ls | grep -E "cpu|probe" || true
echo L250E_PROBE; wc -l "$o250/l250e_probe.jsonl" 2>/dev/null; tail -c 1500 "$o250/l250e_probe.jsonl" 2>/dev/null | cut -c1-1500; tail -n 3 "$o250/l250e_probe.err" 2>/dev/null | cut -c1-200
