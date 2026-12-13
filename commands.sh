#1 +600+a
#th2-gepj-dot-l228-router-probe-20261213-a02
set -uo pipefail
printf 'L228_ROUTER_PROBE (CPU only, reads finished checkpoints, writes nothing, never signals a process)\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l225_20261213
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
args=""
for a in tmoesfull tmoesstd tmoeestd tmoes tmoeafter tmoessplit4x2; do args="$args --arm ${P}${a}_eqw2"; done
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 timeout 1500 nice -n 15 "$PY" -I scripts/tmoe_router_probe.py \
  --base "$out/run" --seed 4 $args --rows /mnt/local/_data/deep-llms_th2/dot_data_20261128/norm/local_rows_e2x --n 4 2>&1 | grep "^TMOE_PROBE\|Error" | cut -c1-3000
printf 'PROBE_DONE\n'
