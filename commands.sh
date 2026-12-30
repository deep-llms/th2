#1 +80+a
#th2-o35g-dot-r44gain-20261230-a03
printf 'o35g (R44 diagnostic, eval only): where inside one loop a state perturbation shrinks (T_in vs each core attention vs each core FFN), on more seeds for the paper table (DCLM M3 + sph1 s5 / s6, DCLM DC-full s5 / s6, H1 M3 s5) on held-out edu / opc / finemath rows, on the first free GPU of 2-7 next to R43; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
D41=/mnt/local/_data/deep-llms_th2/dot_r41_data_20261229
out=$O/dot_o35g_r44gain_20261230_a03
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
if [ -e "$out" ]; then echo ALREADY; grep -h "t[1-6]:" $out/*.log | cut -c1-260; exit 0; fi
mkdir -p "$src" "$out/res"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
[ -f "$src/scripts/r44_sublayer_gain.py" ] || { echo OLD_SRC; exit 0; }
g=""
for i in 3 4 5 6 7 2; do
  if [ "$(nvidia-smi --id=$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then g=$i; break; fi
done
[ -z "$g" ] && { echo "no free GPU"; exit 0; }
echo "GPU $g"
cd $src
for spec in "M3s5|$O/dot_o35g_r30dc_20261228/run/s5/${P}m2b2_sph1_eqt_2x|${P}m2b2_sph1_eqt_2x" "DCs5|$O/dot_o35g_r30dc_20261228/run/s5/${P}m2b2_sph1_dc_eqt_2x|${P}m2b2_sph1_dc_eqt_2x" "M3s6|$O/dot_o35g_r30dc_20261228/run/s6/${P}m2b2_sph1_eqt_2x|${P}m2b2_sph1_eqt_2x" "DCs6|$O/dot_o35g_r30dc_20261228/run/s6/${P}m2b2_sph1_dc_eqt_2x|${P}m2b2_sph1_dc_eqt_2x" "H1M3s5|$O/dot_o35g_r41h1_20261229/run/s5/${P}m2b2_sph1_cmpre_1x|${P}m2b2_sph1_cmpre_1x"; do
  IFS='|' read -r tag run arm <<< "$spec"
  [ -f "$run/terminal.pt" ] || { echo "$tag: no checkpoint at $run"; continue; }
  CUDA_VISIBLE_DEVICES=$g CUBLAS_WORKSPACE_CONFIG=:4096:8 timeout 900 $PY -u scripts/r44_sublayer_gain.py --run $run --arm $arm --rows $D41 --out $out/res/$tag --rmax 6 --n 24 --sources edu opc finemath > $out/$tag.log 2>&1
  echo "== $tag rc $?"
  grep -E "t[1-6]:|Error|Traceback" $out/$tag.log | cut -c1-260
done
date -u
