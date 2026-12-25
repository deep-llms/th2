#1 +420+a
#th2-wbpa-dot-ftsa-fltprobe-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'Council R08 (agreed by Codex / Gemini / Claude): (1) SUBMIT fine-tunes S (E3 + 3,072 steps, its own sampler) and A (E3 + 3,072 steps, depth mix 10/10/10/35/35 %% at R 1/4/8/16/32), fresh rows after 139,712 steps, source optimizer state, LR 5%% of the plateau peak, backprop 2, seed 4; (2) EVALUATION ONLY: the FLT gate probe; stops nothing\n'
date -u
hostname
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
pooldir=$O/dot_pool_20261223
pool=$pooldir/state
out=$O/dot_wbpa_ftsa_20261226
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then echo BATCH_ALREADY_SUBMITTED; else
test -x "$PY"
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
(cd "$src" && "$PY" -u scripts/node_gpu_pool.py submit --pool "$pool" --base "$out/run" --log "$out/supervisor.log" --rows "$data/norm/local_rows_e2x" --requests "$data/downstream/requests.json" --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta "$src/resources/downstream_math_20261216/downstream_3task_meta.npz" --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 --jobs "4:${P}tr_m4b2_ftS_eqtx_2x" "4:${P}tr_m4b2_ftA_eqtx_2x") || echo SUBMIT_FAILED
fi
sleep 60
pout=$O/dot_fltprobe_20261226
psrc=$pout/src
if [ -e "$pout" ]; then echo FLTPROBE_ALREADY_STARTED; tail -n 8 "$pout"/log_s*.txt 2>/dev/null; exit 0; fi
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
grep -q "ev:" "$psrc/scripts/node_depthx_probe.py" || { echo OLD_SCRIPT_IN_SRC; exit 0; }
r4=$O/dot_wbpa_slate7_20261225/run/s4/${P}tr_m4b2_flt_eqtx_2x
test -f "$r4/terminal.pt" && echo found_flt || { echo FLT_NOT_FINISHED; exit 0; }
# an idle GPU (no process, the pool queue empty) first; else the GPU of the first probe
gpu=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1024 {print $1}' | head -n 1)
qlen=1; "$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" 2>/dev/null | grep -q '"queue": \[\]' && qlen=0
if [ -n "$gpu" ] && [ "$qlen" = "0" ]; then echo "flt probe on idle GPU $gpu (pool queue empty)"; else
  gpu=$(grep -o 'CUDA_VISIBLE_DEVICES=[0-9]*' $O/dot_rotprobe2_20261226/job_full.sh 2>/dev/null | head -n 1 | cut -d= -f2)
  test -n "$gpu" || { echo NO_FIRST_PROBE_GPU; exit 0; }
  room=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' -v g="$gpu" '$1 == g {print $3 - $2}')
  echo "flt probe on GPU $gpu next to its job (free MiB $room)"
  [ "${room:-0}" -ge 40960 ] || { echo NOT_ENOUGH_ROOM; exit 0; }
fi
CF="base ev:flt_mode=yarnamp/8/0.25/1,flt_budget=32 ev:flt_mode=yarnamp/8/0.25/1 ev:flt_freeze=8 ev:flt_hold=9 ev:flt_mode=yarnamp/8/0.25/1,flt_budget=32,flt_freeze=8 ev:flt_mode=yarnamp/8/0.25/1,flt_budget=32,flt_hold=9 ev:flt_off=true"
cat > "$pout/job.sh" <<JOB
cd "$psrc"
CUDA_VISIBLE_DEVICES=$gpu "$PY" -u scripts/node_depthx_probe.py --rows "$data/norm/local_rows_e2x" --run "$r4" --arm ${P}tr_m4b2_flt_eqtx_2x --seed 4 --configs $CF --steps 1 2 4 8 10 16 32 --sets calibration measurement --batch 8 --device cuda --output "$pout/flt_s4" > "$pout/log_s4.txt" 2>&1
cd "$pout" && tar -czf fltprobe_pack_a01.tar.gz flt_s4/depthx_nll.json log_s4.txt && sha256sum fltprobe_pack_a01.tar.gz > fltprobe_pack_a01.sha256 && echo FLTPROBE_PACKED
JOB
tmux new-session -d -s dot_fltprobe "bash $pout/job.sh > $pout/log_job.txt 2>&1"
sleep 240
tail -n 30 "$pout"/log_s4.txt 2>/dev/null
grep -E 'Error|Traceback' "$pout"/log_s*.txt 2>/dev/null | head -5
echo "--- first probe"
cat $O/dot_wbpa_slate7_20261225/run/s4/${P}tr_m4b2_flt_eqtx_2x/summary.json 2>/dev/null | head -c 600; echo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
