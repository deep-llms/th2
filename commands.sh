#1 +60+a
#th2-o35g-dot-r50paper-20261231-a01
printf 'o35g R50 (council R50, all three agreed; paper gaps, no new idea): B1 Huginn (2,4,2) lr x2.8 with DOT M3 depth schedule (mean_recurrence 2 = mean 3 passes, ~20%% one-pass, backprop 2) at equal time with DOT M3 2x (170,752 steps, 18,413-18,586 s), s4 / s5 / s6, steps from a 600-step same-GPU timing (fallback A100 ratio 0.902); B2 C6 third seeds eqw2 / hwscalar / multires s6 (72,960 steps) + prediction feedback fb_eqw2 s4 / s5 / s6 (71,936 steps), each with the fixed stationarity probe; one eval job (after the R49 C6 arms end): stationarity of the six R49 arms with the fixed capture + sub-layer CKA, DRA held-gate test (V1 / V2 s4 / s5, R4), r44 on H1 Deep s5 and d1536 M3 / M7 s4; only fully free GPUs; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
R37D=/mnt/local/_data/deep-llms_th2/dot_r37_data_20261229
D41=/mnt/local/_data/deep-llms_th2/dot_r41_data_20261229
out=$O/dot_o35g_r50paper_20261231
src=$out/src
P0=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
P=${P0}tr_
r49=$O/dot_o35g_r49paper_20261231
dra=$O/dot_o35g_dra_20261231_a02
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r50; exit 0; fi
mkdir -p "$src/docs/results/local_rows_20261126" "$out/stat" "$out/ev"
cp -r efficient_llm scripts eval resources run_experiments.py tests "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
grep -q "^_HM3_STEPS = " "$src/efficient_llm/warm_order/loop_screen.py" && grep -q sublayer_in_cka_12 "$src/scripts/loop_stationarity.py" && [ -f "$src/scripts/dra_hold_g.py" ] || { echo OLD_SRC; exit 0; }
base="--base $out/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-r1 --downstream-depths 4 8 --downstream-meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1"
cat > $out/job.sh <<J
s=\$1; i=\$2; tag=\$3; A=\$4; kind=\$5
cd $src
$PY -u scripts/node_direct_jobs.py $base --gpu \$i --job \$s:\$A
echo "END s\$s \$tag fit+downstream rc \$? \$(date -u +%H:%M)"
if [ "\$kind" = stat ]; then
  CUDA_VISIBLE_DEVICES=\$i $PY -I scripts/loop_stationarity.py --rows $data/norm/local_rows_e2x --run $out/run \$s \$A > $out/stat/s\${s}_\$tag.jsonl 2> $out/stat/s\${s}_\$tag.err
  echo "END s\$s \$tag stationarity rc \$? \$(date -u +%H:%M)"
fi
J
cat > $out/evjob.sh <<E
i=\$1
cd $src
for t in cpostpre cprepost corderalt head3 bankqkv udrop10; do
  until grep -q "END s4 \$t stationarity" $r49/direct_s4_\$t.log 2>/dev/null; do sleep 120; done
done
echo "R49 C6 arms done at \$(date -u +%H:%M)"
for ta in "cpostpre ${P0}cpostpre_eqw2" "cprepost ${P0}cprepost_eqw2" "corderalt ${P0}corderalt_eqw2" "head3 ${P0}head3_f10_eqw2" "bankqkv ${P0}bank_qkv_f10_eqw2" "udrop10 ${P0}udrop10_eqw2"; do
  set -- \$ta
  CUDA_VISIBLE_DEVICES=\$i $PY -I scripts/loop_stationarity.py --rows $data/norm/local_rows_e2x --run $r49/run 4 \$2 > $out/stat/r49_s4_\$1.jsonl 2> $out/stat/r49_s4_\$1.err
  echo "END stat r49 s4 \$1 rc \$? \$(date -u +%H:%M)"
done
for s in 4 5; do for k in drav2 drav1; do A=${P}m2b2_sph1_\${k}_cmpre_1x
  CUDA_VISIBLE_DEVICES=\$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/dra_hold_g.py --run $dra/run/s\$s/\$A --arm \$A --rows $D41 --out $out/ev/hold_s\${s}_\$k.json --T 4 --n 32 > $out/ev/hold_s\${s}_\$k.log 2>&1
  echo "END hold s\$s \$k rc \$? \$(date -u +%H:%M)"
done; done
for x in "5 $O/dot_o35g_r41h1_20261229 ${P}u38b2_sph1_cmpre_1x h1deep" "4 $O/dot_o35g_r40p2_20261229 ${P}m2b2_sph1_d1536_eqt_2x d15m3" "4 $O/dot_o35g_r40p2_20261229 ${P}m6b2_sph1_d1536_eqt_2x d15m7"; do
  set -- \$x
  CUDA_VISIBLE_DEVICES=\$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r44_sublayer_gain.py --run \$2/run/s\$1/\$3 --arm \$3 --rows $D41 --out $out/ev/gain_s\$1_\$4 --rmax 6 --n 32 --sources edu opc finemath > $out/ev/gain_s\$1_\$4.log 2>&1
  echo "END gain s\$1 \$4 rc \$? \$(date -u +%H:%M)"
done
E
cat > $out/timing.sh <<W
i=\$1
cd $src
echo "timing on GPU \$i at \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=\$i DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r33_timing.py --arms ${P}m2b2_eqt_2x huginn_p2c4c2_m2b2_lr28_eqt_2x --steps 600 --warm 100 --out $out/timing.json
N=\$($PY -c "import json; r=json.load(open('$out/timing.json'))['ratio']['huginn_p2c4c2_m2b2_lr28_eqt_2x']; r = r if 0.85 <= r <= 1.0 else 0.9019; print(int(round(170752 / r / 64)) * 64, r)" 2>/dev/null || echo "189312 fallback")
set -- \$N
echo "Huginn M3 steps \$1 (ratio \$2)"
sed -i "s/^_HM3_STEPS = .*/_HM3_STEPS = \$1  # R50 B200 timing ratio \$2/" $src/efficient_llm/warm_order/loop_screen.py
grep -n "^_HM3_STEPS" $src/efficient_llm/warm_order/loop_screen.py
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
W
cat > $out/queue.sh <<Q
freegpu() {
  while true; do
    for i in 4 5 6 7 2 3 0 1; do
      busy=0
      for ss in dot_r50_g\$i dot_r49_g\$i dot_dra_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
      if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then
        sleep 90
        if [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then g=\$i; return; fi
      fi
    done
    sleep 60
  done
}
freegpu
bash $out/timing.sh \$g > $out/timing.log 2>&1
for jb in "4 hm3 huginn_p2c4c2_m2b2_lr28_eqt_2x fit" "5 hm3 huginn_p2c4c2_m2b2_lr28_eqt_2x fit" "6 hm3 huginn_p2c4c2_m2b2_lr28_eqt_2x fit" "0 ev - ev" "6 eqw2 ${P0}eqw2 stat" "6 hwscalar ${P0}hwscalar_eqw2 stat" "6 mres ${P0}mres_eqw2 stat" "4 fb ${P0}fb_eqw2 stat" "5 fb ${P0}fb_eqw2 stat" "6 fb ${P0}fb_eqw2 stat"; do
  set -- \$jb
  freegpu
  if [ "\$4" = ev ]; then
    tmux new-session -d -s dot_r50_g\$g "bash $out/evjob.sh \$g > $out/evjob.log 2>&1"
  else
    tmux new-session -d -s dot_r50_g\$g "bash $out/job.sh \$1 \$g \$2 \$3 \$4 > $out/direct_s\$1_\$2.log 2>&1"
  fi
  echo "s\$1 \$2 -> GPU \$g at \$(date -u +%H:%M)"
  sleep 20
done
Q
tmux new-session -d -s dot_r50_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 40
cat $out/queue.log
tmux ls | grep -E "dot_r49|dot_r50"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
