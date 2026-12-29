#1 +60+a
#th2-o35g-dot-r42check-20261229-a03
printf 'o35g read-only: verify the 17 gated R42 files (resources/r42_gated_manifest.json) and the private stack-edu test shard (size + sha256); P2 / H1 state; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
$PY -I scripts/r36_verify.py --manifest resources/r42_gated_manifest.json --out $O/dot_o35g_r42check_20261229/verify_gated.json 2>&1 | tail -2
f=$(find /mnt/local/_data/deep-llms_th2/dot_r42_data_20261229/stack-edu-python-s4 -type f -name '*.parquet' | head -1)
echo "stack-edu shard: size $(stat -c %s $f) (expected 130377327), sha256 $(sha256sum $f | cut -c1-12) (expected 15614439f7f6), magic $(head -c 4 $f)"
h1=$O/dot_o35g_r41h1_20261229; p2=$O/dot_o35g_r40p2_20261229
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
for s in 4 5; do for t in m2b2 u38b2; do f=$h1/run/s$s/${P}${t}_sph1_cmpre_1x/progress.json; [ -f $f ] && echo "H1 s$s $t: $(tr -d '\n ' < $f | cut -c1-140)"; done; done
for i in 0 1; do echo "P2 GPU $i: $(tail -2 $p2/direct_$i.log | tr '\n' ' ' | cut -c1-200)"; done
for a in m2b2 m6b2; do f=$p2/run/s4/${P}${a}_sph1_d1536_eqt_2x/progress.json; [ -f $f ] && echo "P2 $a: $(tr -d '\n ' < $f | cut -c1-140)"; done
tmux ls | grep -E "dot_r4"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
