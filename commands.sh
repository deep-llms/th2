#1 +60+a
#th2-wbpa-dot-onepass-lm-cpu-20261219-a01
set -uo pipefail
printf 'CPU-ONLY ANALYSIS (never signals a process; no GPU; writes only onepass_* under the L252 output)\n'
date -u
o=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l252_20261218
o250h=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l250h_20261218
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
src=$o/onepass_src
if [ ! -e "$o/onepass_lm.jsonl" ]; then
  mkdir -p "$src"
  cp -r efficient_llm scripts resources run_experiments.py "$src/" 2>/dev/null
  mkdir -p "$src/docs/results/local_rows_20261126" && cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
  runs=""
  for s in 4 5 6; do runs="$runs --run $o/run $s ${P}tr_m4b1_eqw2 --run $o/run $s ${P}tr_m4full_eqw2 --run $o250h/run $s ${P}eqw2"; done
  tmux new-session -d -s onepass_lm_cpu -c "$src" "CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=24 nice -n 19 $PY -I -W ignore scripts/dot_lm_onepass_calib.py --device cpu --rows $data/norm/local_rows_e2x --calib 16 --measure 32 --batch 4 $runs --out $o/onepass_lm.jsonl > $o/onepass_lm.log 2>&1"
fi
tmux ls | grep -E "onepass|dotl253"
ls -la $o/onepass_lm.* 2>/dev/null
