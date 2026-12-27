#1 +40+a
#th2-o35g-dot-r30w-20261228-a01
printf 'o35g, council R30: start the GPU 0-4 waiters of the R30 batch (M3 + sph1 base s4-s6, DC-shared s4, DC-exit s4); a01 wrote their wait scripts but tmux refused the session names dot_r25dclm_0..4 (the running DCLM jobs hold them), so they run as dot_r30w_0..4; each waits for its DCLM job to end and five free minutes; stops nothing\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r30dc_20261228
for i in 0 1 2 3 4; do
  if tmux has-session -t dot_r30w_$i 2>/dev/null; then echo "ALREADY dot_r30w_$i"; continue; fi
  [ -s "$out/wait_$i.sh" ] || { echo "NO_WAIT_SCRIPT $i"; continue; }
  tmux new-session -d -s dot_r30w_$i -c "$out/src" "bash $out/wait_$i.sh > $out/direct_$i.log 2>&1"
  echo "WAITING GPU $i: $(grep -o 'job [^ ]*' $out/wait_$i.sh | tail -1 | sed 's/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_//')"
done
sleep 5
tmux ls | grep -E "dot_r30w|dot_r25dclm"
head -3 $out/wait_0.sh | cut -c1-200
cat $out/direct_5.log 2>/dev/null | tail -2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
