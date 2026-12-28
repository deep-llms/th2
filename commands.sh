#1 +60+a
#th2-o35g-dot-r34state-20261228-a01
printf 'o35g read-only state (council R34): fused-PTA timing (GPUs 5 / 6) with its start time against the DC-full diagnostic end, the CUDA parity check (GPU 7), the final diagnostic read (r1 / r4 / r8), PTA training progress (GPUs 2-4) and the carry28 pairs (GPUs 0 / 1); never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
t=$O/dot_o35g_r34ptatime_20261228; d=$O/dot_o35g_r34diag_20261228; p=$O/dot_o35g_r34pta_20261228
for i in 5 6 7; do echo "diag GPU $i end: $(grep END $d/log_$i.txt)"; done
for i in 5 6; do echo "== timing GPU $i"; cat $t/log_$i.txt | sed 's/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_//g' | cut -c1-200; done
echo "== parity"; cat $t/par_7.txt | cut -c1-400
echo "== diag read"; (cd $d/src && $PY -I scripts/r34_dc_diag_read.py $d/s4 $d/s5 $d/s6 | grep -A3 "== R8")
tar -czf $d/r34diag_a02.tar.gz -C $d s4 s5 s6 && ls -l $d/r34diag_a02.tar.gz | cut -c25-
echo "== PTA progress"; for f in $p/run/s*/*/progress.json; do echo "$(echo $f | sed "s|$p/run/||; s|dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_||") $(cut -c1-160 $f)"; done
for i in 2 3 4; do echo "direct $i: $(tail -1 $p/direct_$i.log | cut -c1-160)"; done
echo "== carry"; for f in $p/carry/*/progress.json; do echo "$(basename $(dirname $f)) $(cut -c1-120 $f)"; done; ls $p/carry/
for i in 0 1; do echo "GPU $i: $(tail -2 $p/log_$i.txt | tr '\n' ' ' | cut -c1-200)"; done
tmux ls | grep -E "dot_r34"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
