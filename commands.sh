#1 +90+a
#th2-wbpa-dot-r7probe-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'EVALUATION ONLY (registered R7 controls, council R07; RV01 F2 budget keys): as each R7 fit (RER, IA-DOT, C1, Lateral, Helix, CQP) writes terminal.pt, probe it on the GPU that held it (beside the pool downstream stage) - off / freeze-after-8 / its own controls / L_{8 | A_32}, at 1-32 loops on calibration and measurement; also prints the real progress of every running fit; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
for f in $O/dot_wbpa_slate7_20261225/run/s4/* $O/dot_wbpa_fixhxcqp_20261225/run/s4/* $O/dot_wbpa_cap2_20261226/run/s4/*; do
  [ -d "$f" ] || continue; printf '%s ' "${f##*${P}}"; "$PY" -c "import json,sys;p=json.load(open(sys.argv[1]));print('step',p.get('step'),'/',p.get('total'),'elapsed',round(p.get('elapsed',0)))" "$f/progress.json" 2>/dev/null || echo 'no progress'; test -f "$f/terminal.pt" && echo "   terminal present"
done
pout=$O/dot_r7probe_20261226
psrc=$pout/src
if [ -e "$pout" ]; then echo R7PROBE_ALREADY_STARTED; tail -n 6 "$pout"/log_job.txt 2>/dev/null; exit 0; fi
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
grep -q "helix_budget" "$psrc/efficient_llm/warm_order/dot_recurrent.py" || { echo OLD_MODEL_IN_SRC; exit 0; }
cat > "$pout/arms.txt" <<'ARMS'
slate7 tr_m4b2_rer_eqtx_2x base ev:rer_off=true ev:rer_freeze=8 ev:rer_r1=true ev:rer_q1=true
slate7 tr_m4b2_iadot_eqtx_2x base ev:ia_off=true ev:ia_freeze=8 ev:ia_eta1=true ev:ia_memless=true ev:ia_budget=32
slate7 tr_m4b2_c1_eqtx_2x base
slate7 tr_m4b2_lat_eqtx_2x base ev:lat_off=true ev:lat_freeze=8 ev:lat_budget=32
fixhxcqp tr_m4b2_helix_eqtx_2x base ev:helix_off=true ev:helix_freeze=8 ev:helix_mode=pi/8 ev:helix_mode=yarn/8/0.25/1 ev:helix_mode=pi/8,helix_budget=32
fixhxcqp tr_m4b2_cqp_eqtx_2x base ev:cqp_off=true ev:cqp_freeze=8 ev:cqp_mu=0.5 ev:cqp_dir=true ev:cqp_scale=true ev:cqp_budget=32
ARMS
cat > "$pout/probe_one.sh" <<JOB
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$psrc"
batch=\$1; arm=\$2; shift 2
case \$batch in slate7) b=dot_wbpa_slate7_20261225;; fixhxcqp) b=dot_wbpa_fixhxcqp_20261225;; esac
run=$O/\$b/run/s4/${P}\$arm
n=0; until test -f "\$run/terminal.pt"; do n=\$((n+1)); [ \$n -gt 1440 ] && { echo "WAIT_TIMEOUT \$arm"; exit 0; }; sleep 30; done
sleep 60
g=\$("$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | "$PY" -c "import json,sys;s=json.load(sys.stdin);r=[k for k,v in s.get('running',{}).items() if sys.argv[1] in v];print(r[0] if r else '')" "\$arm")
[ -n "\$g" ] || g=\$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -n 1 | cut -d, -f1)
echo "PROBE \$arm on GPU \$g \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=\$g "$PY" -u scripts/node_depthx_probe.py --rows "$data/norm/local_rows_e2x" --run "\$run" --arm ${P}\$arm --seed 4 --configs "\$@" --steps 1 2 4 8 10 16 32 --sets calibration measurement --batch 8 --device cuda --output "$pout/\$arm" > "$pout/log_\$arm.txt" 2>&1
echo "END \$arm \$(date -u +%H:%M)"; grep -E "Error|Traceback" "$pout/log_\$arm.txt" | head -3
JOB
while read -r batch arm cfgs; do
  tmux new-session -d -s "dot_r7p_${arm:8:6}" "bash $pout/probe_one.sh $batch $arm $cfgs >> $pout/log_job.txt 2>&1"
done < "$pout/arms.txt"
sleep 20
tmux ls 2>/dev/null | grep dot_r7p
cat "$pout"/log_job.txt 2>/dev/null | tail -n 6
