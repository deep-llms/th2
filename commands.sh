#1 +420+a
#th2-wbpa-dot-rotprobe-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'EVALUATION ONLY on the finished depth-rotation fits (rotg2 / rotgeo, s4 / s5 / s6; council-agreed schemes; no training, never signals a process): absolute / PI / YaRN / G1 co-scaled retraction / isotropic retraction / affine power, with the L_{8 | A_32} budget controls, at 1 / 2 / 4 / 8 / 16 / 32 loops; on a GPU with room; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
pout=$O/dot_rotprobe_20261226
psrc=$pout/src
if [ -e "$pout" ]; then echo ALREADY_STARTED; tail -n 4 "$pout"/log_*.txt 2>/dev/null; exit 0; fi
mkdir -p "$psrc/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$psrc/"
cp docs/results/local_rows_20261126/manifest.json "$psrc/docs/results/local_rows_20261126/"
grep -q "rot_cle" "$psrc/efficient_llm/warm_order/dot_recurrent.py" || { echo OLD_CODE_IN_SRC; exit 0; }
CF="base pi8 yarn8_0.25_1 yarn8_1_4 cle8_0.25_1 iso8_0.25_1_1 iso8_0.25_1_0.5 aff8 pi8@32 yarn8_0.25_1@32 cle8_0.25_1@32 aff8@32"
: > "$pout/job.sh"
n_ok=0
for sd in 4 5 6; do
  for v in rotg2 rotgeo; do
    b=dot_wbpa_looprot_20261225; [ "$sd" = 6 ] && b=dot_wbpa_looprot6_20261225
    r=$O/$b/run/s$sd/${P}tr_m4b2_${v}_eqtx_2x
    if [ -f "$r/terminal.pt" ]; then
      n_ok=$((n_ok + 1))
      echo "CUDA_VISIBLE_DEVICES=__GPU__ \"$PY\" -u scripts/node_depthx_probe.py --rows \"$data/norm/local_rows_e2x\" --run \"$r\" --arm ${P}tr_m4b2_${v}_eqtx_2x --seed $sd --configs $CF --steps 1 2 4 8 16 32 --sets measurement --device cuda --output \"$pout/${v}_s$sd\" > \"$pout/log_${v}_s$sd.txt\" 2>&1" >> "$pout/job.sh"
    else
      echo "NOT_FINISHED $v s$sd"
    fi
  done
done
echo "fits ready: $n_ok"
[ "$n_ok" -gt 0 ] || exit 0
gpu=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '$2 > 1024 && ($3 - $2) >= 61440 {print $3 - $2, $1}' | sort -n -r | head -n 1 | awk '{print $2}')
test -n "$gpu" || { echo NO_GPU_WITH_ROOM; exit 0; }
echo "probe on GPU $gpu (next to its job)"
sed -i "s/__GPU__/$gpu/" "$pout/job.sh"
(echo "cd \"$psrc\""; cat "$pout/job.sh"; echo "cd \"$pout\" && tar -czf rotprobe_pack_a01.tar.gz */depthx_nll.json */theta.npy log_*.txt && sha256sum rotprobe_pack_a01.tar.gz > rotprobe_pack_a01.sha256 && echo ROTPROBE_PACKED") > "$pout/job_full.sh"
tmux new-session -d -s dot_rotprobe "bash $pout/job_full.sh > $pout/log_job.txt 2>&1"
sleep 300
for f in "$pout"/log_*_s*.txt; do echo "== $f"; grep -E "ANGLES|Error|Traceback" "$f" | cut -c1-300; tail -n 3 "$f"; done 2>/dev/null
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
