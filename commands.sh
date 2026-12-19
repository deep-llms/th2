#1 +60+a
#th2-wbpa-dot-onepass-lm-sweep-cpu-20261219-a01
set -uo pipefail
printf 'CPU-ONLY ANALYSIS (never signals a process; no GPU; writes only onepass_sweep* under the L252 output)\n'
date -u
o=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l252_20261218
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
cp scripts/dot_lm_onepass_calib.py $o/onepass_src/scripts/dot_lm_onepass_calib.py
test -e "$o/onepass_sweep.jsonl" || tmux new-session -d -s onepass_sweep_cpu -c "$o/onepass_src" "CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=24 nice -n 19 $PY -I -W ignore scripts/dot_lm_onepass_calib.py --device cpu --sweep_r1 --rows $data/norm/local_rows_e2x --calib 16 --measure 32 --batch 4 --run $o/run 4 ${P}tr_m4b1_eqw2 --run $o/run 4 ${P}tr_m4full_eqw2 --out $o/onepass_sweep.jsonl > $o/onepass_sweep.log 2>&1"
echo KL_CURVES; python3 -c "
import json
for l in open('$o/onepass_lm.jsonl'):
    r=json.loads(l); print(r['arm'][-16:], r['seed'], r['kl'])
"
tmux ls | grep -E "onepass|dotl253"
