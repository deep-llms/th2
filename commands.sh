#1 +60+a
#th2-o35g-dot-r34ptapar-20261228-a01
printf 'o35g (council R34, Codex 07): CUDA BF16 parity of the fused vs eager PTA path (scripts/r34_pta_parity.py: same weights, theta != 0, same batch, R 2 / 4 with backprop 2; loss and theta / gate gradients, an eager repeat as the noise floor) on GPU 7 after the DC-full diagnostic there has ended (its END line) and 2 free minutes; stops nothing\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
out=$O/dot_o35g_r34ptatime_20261228
src=$out/src
cp scripts/r34_pta_parity.py "$src/scripts/" && grep -c "eager2" "$src/scripts/r34_pta_parity.py"
cat > "$out/par_7.sh" <<RUN
until grep -q "END s6" $O/dot_o35g_r34diag_20261228/log_7.txt 2>/dev/null; do sleep 30; done
n=0
while [ \$n -lt 2 ]; do
  if [ "\$(nvidia-smi --id=7 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 60
done
echo "GPU 7 free at \$(date -u +%H:%M), parity"
cd $src
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
$PY -u scripts/r34_pta_parity.py --out $out/parity_gpu7.json
echo "END parity rc \$? \$(date -u +%H:%M)"
RUN
tmux new-session -d -s dot_r34par_7 -c "$src" "bash $out/par_7.sh > $out/par_7.txt 2>&1" && echo "WAITING GPU 7 parity"
for i in 5 6 7; do echo "diag GPU $i: $(tail -1 $O/dot_o35g_r34diag_20261228/log_$i.txt | cut -c1-100)"; done
for i in 5 6; do echo "timing GPU $i: $(tail -2 $out/log_$i.txt 2>/dev/null | tr '\n' ' ' | cut -c1-200)"; done
tmux ls | grep -E "dot_r34"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
