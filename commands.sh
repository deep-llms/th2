#1 +240+a
#th2-gepj-dot-stage2-gates-first-launch-20261203-a01
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
date -u
hostname
prev=/mnt/local/_outputs/deep-llms_th2/dot_gepj_lrsweep_20261203
out=/mnt/local/_outputs/deep-llms_th2/dot_gepj_stage2_20261203
src=$out/src
base=$out/run
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
receipt=$prev/inspection-a01.json
rsha=25c2678ad3266b0754e830b541070ebcc22e7ff01368e41d12de1f0c72b5a1d2
if [ -e "$out" ]; then echo BATCH_ALREADY_LAUNCHED; cat "$base/jobs.json" 2>/dev/null || true; exit 0; fi
python3 -c "import json,sys;t=json.load(open(sys.argv[1]));sys.exit(0 if t.get('native_restored') else 1)" "$prev/run/terminal.json"
echo "$rsha  $receipt" | sha256sum -c -
test -x "$PY"
command -v tmux >/dev/null
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
jobs="0:dotpair_c6_r1_inj_lin_si_coda_wesg_tbp_lr05_d1536_4x 1:dotpair_c6_r1_inj_lin_si_coda_wesg_tbp_lr05_d1536_4x 0:dotpair_c6_r1_inj_lin_si_coda_wesgc_tbp_lr05_d1536_4x 1:dotpair_c6_r1_inj_lin_si_coda_wesgc_tbp_lr05_d1536_4x 0:dotpair_c6_r1_inj_lin_si_coda_wesgl_tbp_lr05_d1536_4x 1:dotpair_c6_r1_inj_lin_si_coda_wesgl_tbp_lr05_d1536_4x 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_wesg_tbp_lr14_4x 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_wesg_tbp_lr14_4x 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_wesgc_tbp_lr14_4x 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_wesgc_tbp_lr14_4x 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_wesgl_tbp_lr14_4x 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_wesgl_tbp_lr14_4x 0:dotpair_c6_r1_inj_lin_si_coda_wedecay_tbp_lr05_d1536_4x 1:dotpair_c6_r1_inj_lin_si_coda_wedecay_tbp_lr05_d1536_4x 0:dotpair_c6_r1_inj_lin_si_coda_wenotout_tbp_lr05_d1536_4x 1:dotpair_c6_r1_inj_lin_si_coda_wenotout_tbp_lr05_d1536_4x 0:dotpair_c6_r1_inj_lin_si_coda_wedecaynotout_tbp_lr05_d1536_4x 1:dotpair_c6_r1_inj_lin_si_coda_wedecaynotout_tbp_lr05_d1536_4x 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_wedecay_tbp_lr14_4x 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_wedecay_tbp_lr14_4x 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_wenotout_tbp_lr14_4x 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_wenotout_tbp_lr14_4x 0:dotpair_c4_p2c2_r1_inj_lin_si_coda_wedecaynotout_tbp_lr14_4x 1:dotpair_c4_p2c2_r1_inj_lin_si_coda_wedecaynotout_tbp_lr14_4x 0:parcae_off_p2c4c2_mu2_lr8e3_d1536_4x 1:parcae_off_p2c4c2_mu2_lr8e3_d1536_4x 0:parcae_gpt8_lr8e3_d1536_4x 1:parcae_gpt8_lr8e3_d1536_4x 0:dense8_sq_lr07_fa_d1536_c125 1:dense8_sq_lr07_fa_d1536_c125 0:dense8_sq_lr07_fa_d1536_4x 1:dense8_sq_lr07_fa_d1536_4x 0:parcae_off_p2c4c2_mu2_lr4e3_4x 1:parcae_off_p2c4c2_mu2_lr4e3_4x 0:parcae_gpt8_lr4e3_4x 1:parcae_gpt8_lr4e3_4x 0:dense8_sq_lr10_fa_c125 1:dense8_sq_lr10_fa_c125"
cmd="DOT_NO_CKPT_MAX=8 $PY -u scripts/node_dot_queue.py --base $base --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --inspection $receipt --inspection-sha256 $rsha --jobs $jobs > $out/supervisor.log 2>&1"
tmux new-session -d -s dotstage2_20261203 -c "$src" "$cmd"
tmux set-option -w -t dotstage2_20261203 remain-on-exit on
echo LAUNCHED_TMUX dotstage2_20261203
sleep 200
tmux ls 2>/dev/null || true
tail -n 30 "$out/supervisor.log" | cut -c1-300
cat "$base/jobs.json" 2>/dev/null | head -c 1500 || echo NO_JOBS_YET
ls -la /mnt/local/_gpu_guard/
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
