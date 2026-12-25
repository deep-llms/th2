#1 +300+a
#th2-wbpa-dot-depthx-20261225-a02
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'EVALUATION ONLY on the E3 exact fits s4 / s5 (council-agreed; no training, never signals a process): Codex causal error feedback (once / re / permuted kernel) and YaRN-style depth attention temperature, at 8 / 16 / 32 loops, on an idle GPU (else next to the first probe); stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
pooldir=$O/dot_pool_20261223
pool=$pooldir/state
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
pout=$O/dot_depthx2_20261225
psrc=$pout/src
if [ -e "$pout" ]; then echo PROBE2_ALREADY_STARTED; tail -n 8 "$pout"/log_s*.txt 2>/dev/null; exit 0; fi
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
grep -q cef_grad "$psrc/scripts/node_depthx_probe.py" || { echo OLD_SCRIPT_IN_SRC; exit 0; }
r4=$O/dot_wbpa_e3x_20261225/run/s4/${P}tr_m4b2_eqtx_2x
r5=$O/dot_wbpa_seeds_20261225/run/s5/${P}tr_m4b2_eqtx_2x
test -f "$r4/terminal.pt" && test -f "$r5/terminal.pt" && echo found_both || { echo MISSING; exit 0; }
# an idle GPU (no process, the pool queue empty) first; else the GPU of the first probe
gpu=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1024 {print $1}' | head -n 1)
qlen=$("$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" 2>/dev/null | python3 -c "import sys,json; print(len(json.load(sys.stdin).get('queue', [])))" 2>/dev/null || echo 1)
if [ -n "$gpu" ] && [ "$qlen" = "0" ]; then echo "probe 2 on idle GPU $gpu (pool queue empty)"; else
  gpu=$(grep -o 'CUDA_VISIBLE_DEVICES=[0-9]*' $O/dot_depthx_20261225/job.sh 2>/dev/null | head -n 1 | cut -d= -f2)
  test -n "$gpu" || { echo NO_FIRST_PROBE_GPU; exit 0; }
  room=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' -v g="$gpu" '$1 == g {print $3 - $2}')
  echo "probe 2 on GPU $gpu next to its job (free MiB $room)"
  [ "${room:-0}" -ge 40960 ] || { echo NOT_ENOUGH_ROOM; exit 0; }
fi
CF="base at0.05 at0.1 at0.2 at-0.1 atl0.1 atl0.2 atl-0.1 cef0.01 cef0.03 cef0.1 cefre0.03 cefre0.1 cefperm0.03 cefperm0.1"
cat > "$pout/job.sh" <<JOB
cd "$psrc"
CUDA_VISIBLE_DEVICES=$gpu "$PY" -u scripts/node_depthx_probe.py --rows "$data/norm/local_rows_e2x" --run "$r4" --arm ${P}tr_m4b2_eqtx_2x --seed 4 --configs $CF --steps 8 16 32 --sets calibration measurement --batch 8 --device cuda --output "$pout/e3x_s4" > "$pout/log_s4.txt" 2>&1
CUDA_VISIBLE_DEVICES=$gpu "$PY" -u scripts/node_depthx_probe.py --rows "$data/norm/local_rows_e2x" --run "$r5" --arm ${P}tr_m4b2_eqtx_2x --seed 5 --configs $CF --steps 8 16 32 --sets calibration measurement --batch 8 --device cuda --output "$pout/e3x_s5" > "$pout/log_s5.txt" 2>&1
cd "$pout" && tar -czf depthx2_pack_a02.tar.gz e3x_s4/depthx_nll.json e3x_s5/depthx_nll.json log_s4.txt log_s5.txt && sha256sum depthx2_pack_a02.tar.gz > depthx2_pack_a02.sha256 && echo DEPTHX2_PACKED
JOB
tmux new-session -d -s dot_depthx2 "bash $pout/job.sh > $pout/log_job.txt 2>&1"
sleep 240
tail -n 12 "$pout"/log_s4.txt 2>/dev/null
grep -E 'Error|Traceback' "$pout"/log_s*.txt 2>/dev/null | head -5
echo "--- first probe"
tail -n 6 $O/dot_depthx_20261225/log_s4.txt $O/dot_depthx_20261225/log_s5.txt 2>/dev/null
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
