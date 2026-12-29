#1 +45+a
#th2-o35g-dot-r41time-20261229-a01
printf 'o35g (R41 H1 prep): step-time probe of the two from-scratch arms (M3 + sph1 and R ~ U{3..8} + sph1, both backprop 2) on the first free of GPUs 7 / 3, to set the Deep step count for equal time; stops nothing\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
out=$O/dot_o35g_r41time_20261229
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
if [ -e "$out" ]; then echo ALREADY; cat $out/timing.json 2>/dev/null | head -c 600; exit 0; fi
mkdir -p "$src"; cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
grep -q "u38b2_sph1_cmpre_1x" "$src/efficient_llm/warm_order/loop_screen.py" || { echo OLD_SRC; exit 0; }
cat > $out/run.sh <<W
for i in 7 3; do
  if [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then g=\$i; break; fi
done
[ -z "\${g:-}" ] && { echo "no free GPU"; exit 0; }
echo "GPU \$g at \$(date -u +%H:%M)"
cd $src
CUDA_VISIBLE_DEVICES=\$g DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r33_timing.py --arms ${P}m2b2_sph1_cmpre_1x ${P}u38b2_sph1_cmpre_1x --steps 300 --warm 60 --out $out/timing.json
echo "END timing rc \$? \$(date -u +%H:%M)"
W
tmux new-session -d -s dot_r41time "bash $out/run.sh > $out/run.log 2>&1" && echo STARTED
sleep 30; cat $out/run.log
