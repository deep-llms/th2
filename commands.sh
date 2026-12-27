#1 +60+a
#th2-o35g-dot-r29patch-20261228-a01
printf 'o35g, council R29 (c) step 2, evaluation only: pass-6 prefix K/V swap G<->K (control G2<->K2) at the query position on the R27 ASOS / replay checkpoints (s4-s6), set 882, 512 quads per k 5-12, on GPU 7 next to the running jobs; also the R29 progress; stops nothing\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
pout=$O/dot_r29ldac_20261228
src=$pout/src
cp scripts/r29_patch.py "$src/scripts/"
R=$O/dot_r27asos_20261227
cat > "$pout/run_patch.sh" <<RUN
cd $src
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES=7
$PY -u -m scripts.r29_patch --run $R/carry28_asos_s5 $R/carry28_asos_s4 $R/carry28_asos_s6 $R/carry28_asosrep_s4 $R/carry28_asosrep_s5 $R/carry28_asosrep_s6 --out $pout/patch/r29_patch.json --quads 512 --set-seed 882 --device cuda --parity > $pout/patch.log 2>&1
echo "END patch rc \$? \$(date -u +%H:%M)"
RUN
[ -e "$pout/patch.log" ] && echo PATCH_ALREADY_STARTED || { tmux new-session -d -s dot_r29patch "bash $pout/run_patch.sh > $pout/log_patch.txt 2>&1"; echo STARTED patch GPU 7; }
sleep 45
tmux ls | grep -E "dot_r29"
head -4 $pout/patch.log 2>/dev/null | cut -c1-200
cat $pout/log_c1.txt 2>/dev/null
for f in $pout/carry28_*/progress.json; do [ -s "$f" ] && echo "$(basename $(dirname $f)) $(tr -d '\n ' < $f | grep -o '"step":[0-9]*,"loss":[0-9.e-]*')"; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
