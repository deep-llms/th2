#1 +420+a
#th2-wbpa-dot-depthx-20261225-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'Depth extrapolation (council-agreed by Codex / Gemini / Claude): (1) SUBMIT seed 6 of both depth-rotation arms (rotg2, rotgeo; equal steps with E3 exact) to the pool; (2) EVALUATION ONLY on the E3 exact fits s4 / s5 (no training, never signals a process): Gemini Depth-YaRN retraction and re-centred anchor at 4 / 8 / 12 / 16 / 32 loops, on the GPU that runs DOT goc near equal time; stops nothing\n'
date -u
hostname
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
pooldir=$O/dot_pool_20261223
pool=$pooldir/state
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
test -x "$PY"
# ---- PART 1: seed 6 of the two rotation arms (a new batch dir; the pool queues them)
out=$O/dot_wbpa_looprot6_20261225
src=$out/src
if [ -e "$out" ]; then echo BATCH6_ALREADY_SUBMITTED; else
  mkdir -p "$src/docs/results/local_rows_20261126"
  cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
  cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
  (cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
  wc -l "$out/src.sha256"
  (cd "$src" && "$PY" -u scripts/node_gpu_pool.py submit --pool "$pool" --base "$out/run" --log "$out/supervisor.log" --rows "$data/norm/local_rows_e2x" --requests "$data/downstream/requests.json" --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta "$src/resources/downstream_math_20261216/downstream_3task_meta.npz" --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 --jobs "6:${P}tr_m4b2_rotg2_eqtx_2x" "6:${P}tr_m4b2_rotgeo_eqtx_2x") || echo SUBMIT_FAILED
fi
# ---- PART 2: evaluation-only probes on E3 exact s4 / s5
pout=$O/dot_depthx_20261225
psrc=$pout/src
if [ -e "$pout" ]; then echo PROBE_ALREADY_STARTED; else
  mkdir -p "$psrc/docs/results/local_rows_20261126"
  cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
  cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
  test -f "$psrc/scripts/node_depthx_probe.py" || { echo NO_SCRIPT_IN_SRC; exit 0; }
  r4=$O/dot_wbpa_e3x_20261225/run/s4/${P}tr_m4b2_eqtx_2x
  r5=$O/dot_wbpa_seeds_20261225/run/s5/${P}tr_m4b2_eqtx_2x
  test -f "$r4/terminal.pt" && test -f "$r5/terminal.pt" && echo found_both || { echo MISSING; ls "$O/dot_wbpa_e3x_20261225/run/s4" "$O/dot_wbpa_seeds_20261225/run/s5" 2>&1 | head; exit 0; }
  # the GPU that runs DOT goc near equal time (equal steps, so its wall time does not matter); else any busy GPU with room
  gpu=$("$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" 2>/dev/null | grep -E '"[0-9]+": "dot_wbpa_dotgoceqt_20261225/run:s4/.*fit"' | head -n 1 | sed -E 's/^ *"([0-9]+)".*/\1/')
  if [ -z "$gpu" ]; then
    gpu=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '$2 > 1024 && ($3 - $2) >= 40960 {print $3 - $2, $1}' | sort -n -r | head -n 1 | awk '{print $2}')
  fi
  test -n "$gpu" || { echo NO_GPU_WITH_ROOM; exit 0; }
  echo "probe on GPU $gpu"
  CF="base dy0.3 dy0.5 dy0.7 dyi0.5 rdc0.05 rdc0.1 rdc0.2 rdc0.35"
  cat > "$pout/job.sh" <<JOB
cd "$psrc"
CUDA_VISIBLE_DEVICES=$gpu "$PY" -u scripts/node_depthx_probe.py --rows "$data/norm/local_rows_e2x" --run "$r4" --arm ${P}tr_m4b2_eqtx_2x --seed 4 --configs $CF --steps 4 8 12 16 32 --sets calibration measurement --device cuda --output "$pout/e3x_s4" > "$pout/log_s4.txt" 2>&1
CUDA_VISIBLE_DEVICES=$gpu "$PY" -u scripts/node_depthx_probe.py --rows "$data/norm/local_rows_e2x" --run "$r5" --arm ${P}tr_m4b2_eqtx_2x --seed 5 --configs $CF --steps 4 8 12 16 32 --sets calibration measurement --device cuda --output "$pout/e3x_s5" > "$pout/log_s5.txt" 2>&1
cd "$pout" && tar -czf depthx_pack_a01.tar.gz e3x_s4/depthx_nll.json e3x_s5/depthx_nll.json e3x_s4/channel_change.npy e3x_s5/channel_change.npy log_s4.txt log_s5.txt && sha256sum depthx_pack_a01.tar.gz > depthx_pack_a01.sha256 && echo DEPTHX_PACKED
JOB
  tmux new-session -d -s dot_depthx "bash $pout/job.sh > $pout/log_job.txt 2>&1"
fi
sleep 330
tail -n 14 "$pout"/log_s4.txt 2>/dev/null
grep -E 'Error|Traceback' "$pout"/log_s*.txt 2>/dev/null | head -5
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" > /tmp/dot_status_depthx.txt 2>&1; sed -n "/\"queue\"/,/\"notes\"/p" /tmp/dot_status_depthx.txt | sed "s/$P//g" | cut -c1-200
tail -n 8 "$pooldir/daemon.log" | sed "s/$P//g" | cut -c1-200
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
