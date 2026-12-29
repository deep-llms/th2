#1 +30+a
#th2-o35g-dot-r42check-20261229-a02
printf 'o35g read-only: is the gated StarCoderData file a real parquet (size + sha256 vs the HF LFS record)? R41 H1 / P2 state; never signals a process\n'
date -u
f=$(find /mnt/local/_data/deep-llms_th2/dot_r42_data_20261229/bigcode--starcoderdata -type f -name '*.parquet' | head -1)
echo "file: $(basename $f) size $(stat -c %s $f) (expected 399133539)"; echo "sha256 $(sha256sum $f | cut -c1-16) (expected 407cf6628d01fe2d)"; head -c 4 $f | od -c | head -1
O=/mnt/local/_outputs/deep-llms_th2; h1=$O/dot_o35g_r41h1_20261229; p2=$O/dot_o35g_r40p2_20261229
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
echo "== H1 queue: $(cat $h1/queue.log | tr '\n' ' ')"
for s in 4 5; do for t in m2b2 u38b2; do f=$h1/run/s$s/${P}${t}_sph1_cmpre_1x/progress.json; [ -f $f ] && echo "H1 s$s $t: $(tr -d '\n ' < $f | cut -c1-140)"; done; done
for a in m2b2 m6b2; do f=$p2/run/s4/${P}${a}_sph1_d1536_eqt_2x/progress.json; [ -f $f ] && echo "P2 $a: $(tr -d '\n ' < $f | cut -c1-140)"; done
tmux ls | grep -E "dot_r4"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
