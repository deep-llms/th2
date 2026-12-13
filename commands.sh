#1 +240+a
#th2-gepj-dot-l226-traj-probe-20261213-a01
set -uo pipefail
printf 'L226_TRAJ_PROBE (CPU only, reads finished checkpoints, writes nothing, never signals a process)\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l225_20261213
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
A=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_traj_eqw2
for s in 4 5; do
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout 900 nice -n 15 "$PY" -I scripts/traj_weight_probe.py \
    --base "$out/run" --seed $s --arm $A --rows /mnt/local/_data/deep-llms_th2/dot_data_20261128/norm/local_rows_e2x --n 8 --steps 1 2 4 2>&1 | tail -n 5 | cut -c1-900
done
printf 'PROBE_DONE\n'
