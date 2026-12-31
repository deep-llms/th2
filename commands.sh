#1 +60+a
#th2-o35g-dot-drafu-20261231-a01
printf 'o35g eval-only follow-ups, one GPU at a time, only on fully free GPUs: (1) R48 multires s4 / s5 stationarity rerun with the fixed scripts/loop_stationarity.py (later loops on shorter sequences are nearest-upsampled; the old run indexed past the end); (2) for each DRA checkpoint after its own evals end: gate statistics (scripts/dra_tau_stats.py) and sublayer gains (scripts/r44_sublayer_gain.py)\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
D41=/mnt/local/_data/deep-llms_th2/dot_r41_data_20261229
TOKJ=$data/tokenizer/tokenizer.json
out=$O/dot_o35g_drafu_20261231
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
dra=$O/dot_o35g_dra_20261231_a02
r48=$O/dot_o35g_r48stat_20261231_a03
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_drafu; exit 0; fi
mkdir -p "$src/docs/results/local_rows_20261126" "$out/stat" "$out/tau" "$out/gain"
cp -r efficient_llm scripts eval resources run_experiments.py tests "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "core_in_len" "$src/scripts/loop_stationarity.py" && [ -f "$src/scripts/dra_tau_stats.py" ] || { echo OLD_SRC; exit 0; }
cat > $out/worker.sh <<W
freegpu() {
  while true; do
    for i in 4 5 6 7 0 1 2 3; do
      busy=0
      for ss in dot_dra_g\$i dot_r47_g\$i dot_r48_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
      if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then
        sleep 90
        if [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then g=\$i; return; fi
      fi
    done
    sleep 60
  done
}
cd $src
freegpu
for s in 4 5; do
  echo "stat s\$s mres -> GPU \$g at \$(date -u +%H:%M)"
  CUDA_VISIBLE_DEVICES=\$g $PY -I scripts/loop_stationarity.py --rows $data/norm/local_rows_e2x --run $r48/run \$s ${P}mres_eqw2 > $out/stat/s\${s}_mres_eqw2.jsonl 2> $out/stat/s\${s}_mres_eqw2.err
  echo "END stat s\$s mres rc \$? \$(date -u +%H:%M)"
done
for st in "4 drav1" "4 drav2" "4 drav4" "4 drav0" "5 drav1" "5 drav2" "5 drav0" "5 drav4"; do
  set -- \$st; s=\$1; t=\$2; A=${P}tr_m2b2_sph1_\${t}_cmpre_1x; R=$dra/run/s\$s/\$A
  if [ "\$t" = drav0 ]; then last="END s\$s \$t diag"; else last="END s\$s \$t ctrl shuf"; fi
  until grep -q "\$last" $dra/direct_s\${s}_\$t.log 2>/dev/null; do sleep 120; done
  freegpu
  echo "dra s\$s \$t -> GPU \$g at \$(date -u +%H:%M)"
  CUDA_VISIBLE_DEVICES=\$g CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/dra_tau_stats.py --run \$R --arm \$A --data $D41 --tokenizer $TOKJ --out $out/tau/s\${s}_\$t.json --depths 4 6 8 > $out/tau_s\${s}_\$t.log 2>&1
  echo "END tau s\$s \$t rc \$? \$(date -u +%H:%M)"
  CUDA_VISIBLE_DEVICES=\$g CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r44_sublayer_gain.py --run \$R --arm \$A --rows $D41 --out $out/gain/s\$s/\$t --rmax 6 --n 32 --sources edu opc finemath > $out/gain_s\${s}_\$t.log 2>&1
  echo "END gain s\$s \$t rc \$? \$(date -u +%H:%M)"
done
W
bash -n $out/worker.sh && echo "worker syntax ok"
tmux new-session -d -s dot_drafu_q "bash $out/worker.sh > $out/worker.log 2>&1" && echo "WORKER STARTED"
sleep 30
cat $out/worker.log
tmux ls | grep -E "dot_dra"
