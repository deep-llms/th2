#1 +60+a
#th2-o35g-dot-r34pta-20261228-a01
printf 'o35g (council R34, all three agree): PTA-DOT (per-neuron adaptive threshold on the 6 core FFN gates across passes, +12,288 params) on the M3 + sph1 base. GPUs 0 / 1: same-GPU step timing base vs PTA (scripts/r33_timing.py, 600 steps, first 100 dropped, two rounds), then carry28_linked standard full-backprop R ~ U{2..5} pairs (chain24_sph1 vs chain24_sph1_pta, s4 / s6 on GPU 0, s5 on GPU 1, two jobs at a time, fresh set 883). GPUs 2 / 3 / 4: PTA s4 / s5 / s6 at 2x (170,752 steps, pool stage commands: fit, downstream, downstream r1..r32). Every job waits until its GPU holds under 8 GB for 5 minutes (the burn holds 2.5 GB); stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
out=$O/dot_o35g_r34pta_20261228
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
B=${P}tr_m2b2_sph1_eqt_2x; T=${P}tr_m2b2_sph1_pta_eqt_2x
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r34p; exit 0; fi
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "class PTAMLP" "$src/efficient_llm/warm_order/dot_recurrent.py" && grep -q "tr_m2b2_sph1_pta_eqt_2x" "$src/efficient_llm/warm_order/loop_screen.py" && grep -q "chain24_sph1_pta" "$src/scripts/dot_chain_pilot.py" || { echo OLD_SRC; exit 0; }
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
common="--base $out/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1"
(cd "$src" && "$PY" scripts/node_direct_jobs.py $common --gpu 2 --job "4:$T" --dry-run 2>/dev/null | head -2 | cut -c1-160)
wait5() {
  cat <<W
n=0
while [ \$n -lt 5 ]; do
  if [ "\$(nvidia-smi --id=$1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then n=\$((n+1)); else n=0; fi
  sleep 60
done
echo "GPU $1 free at \$(date -u +%H:%M)"
W
}
for gs in "2 4" "3 5" "4 6"; do
  set -- $gs; i=$1; s=$2
  { wait5 $i; echo "cd $src"; echo "exec $PY -u scripts/node_direct_jobs.py $common --gpu $i --job $s:$T"; } > "$out/wait_$i.sh"
  tmux new-session -d -s dot_r34p_$i -c "$src" "bash $out/wait_$i.sh > $out/direct_$i.log 2>&1"
  echo "WAITING GPU $i PTA s$s"
done
C="$PY -u -m scripts.dot_carry_pilot --device cuda --linked --cols 28 --mode standard --full-bp --r-train 2 5 --fresh-seed 883 --depths 1 2 3 4 5 6 8 10 12 16 24 32"
mkdir -p "$out/carry"
for gs in "0 4 6" "1 5"; do
  set -- $gs; i=$1; shift
  {
    wait5 $i
    echo "cd $src"
    echo "export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$i DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1"
    echo "$PY -u scripts/r33_timing.py --arms $B $T --steps 600 --warm 100 --out $out/timing_gpu$i.json"
    echo "echo \"END timing GPU $i rc \$? \$(date -u +%H:%M)\""
    for s in "$@"; do
      echo "$C --arm chain24_sph1 --seed $s --out $out/carry/c0sph1_s$s > $out/carry/c0sph1_s$s.log 2>&1 &"
      echo "$C --arm chain24_sph1_pta --seed $s --out $out/carry/pta_s$s > $out/carry/pta_s$s.log 2>&1 &"
      echo "wait"
      echo "echo \"END carry s$s \$(date -u +%H:%M)\""
    done
  } > "$out/wait_$i.sh"
  tmux new-session -d -s dot_r34p_$i -c "$src" "bash $out/wait_$i.sh > $out/log_$i.txt 2>&1"
  echo "WAITING GPU $i timing, then carry seeds $*"
done
sleep 30
tmux ls | grep -E "dot_r34p|dot_r34d"
for i in 5 6 7; do echo "diag GPU $i: $(tail -2 $O/dot_o35g_r34diag_20261228/log_$i.txt 2>/dev/null | tr '\n' ' ' | cut -c1-220)"; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
