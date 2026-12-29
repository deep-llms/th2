#1 +45+a
#th2-o35g-dot-r39diag-20261229-a01
printf 'o35g (R39 step 0, eval only): loop dynamics (state change per loop, local gain of the loop map, update cosine, KL between consecutive depths) of five s4 checkpoints (M3 + sph1, DC-full, R37 CM, R37 D, R38 A) on held-out edu / opc / finemath rows, on GPU 0 after its R38 evaluations; plus R38 / R38b state; stops nothing\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
R37D=/mnt/local/_data/deep-llms_th2/dot_r37_data_20261229
out=$O/dot_o35g_r39diag_20261229
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_m2b2_sph1
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; exit 0; fi
mkdir -p "$src" "$out/res"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
grep -q "def wrap" "$src/scripts/r39_contraction.py" || { echo OLD_SRC; exit 0; }
{
  echo "while tmux has-session -t dot_r38_0 2>/dev/null; do sleep 30; done"
  echo "n=0; while [ \$n -lt 3 ]; do if [ \"\$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')\" -lt 8000 ]; then n=\$((n+1)); else n=0; fi; sleep 30; done"
  echo "cd $src"
  for spec in "M3|$O/dot_o35g_r30dc_20261228/run/s4/${P}_eqt_2x|${P}_eqt_2x" "DC|$O/dot_o35g_r30dc_20261228/run/s4/${P}_dc_eqt_2x|${P}_dc_eqt_2x" "CM|$O/dot_o35g_r37_20261229/run/s4/${P}_r37CM_ft|${P}_r37CM_ft" "D|$O/dot_o35g_r37_20261229/run/s4/${P}_r37D_ft|${P}_r37D_ft" "A|$O/dot_o35g_r38_20261229/run/s4/A|${P}_r37CM_ft"; do
    IFS='|' read -r tag run arm <<< "$spec"
    echo "CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r39_contraction.py --run $run --arm $arm --rows $R37D --out $out/res/$tag --rmax 8 --n 32 --sources edu opc finemath > $out/diag_$tag.log 2>&1"
    echo "echo \"END $tag rc \$? \$(date -u +%H:%M)\""
  done
} > $out/wait_0.sh
tmux new-session -d -s dot_r39diag_0 -c "$src" "bash $out/wait_0.sh > $out/direct_0.log 2>&1" && echo "WAITING GPU 0 diag"
r=$O/dot_o35g_r38_20261229; b=$O/dot_o35g_r38b_20261229
for i in 0 1 5 6 7; do echo "R38 GPU $i: $(tail -2 $r/direct_$i.log | tr '\n' ' ' | cut -c1-160)"; done
for f in $r/eval37_s*_*.log; do echo "== $(basename $f)"; grep -E "^R[0-9]|Error|Traceback" $f | sed 's/nll_arithmetic_/a/g' | cut -c1-300; done
for i in 2 3 4 7; do echo "R38b GPU $i: $(tail -2 $b/direct_$i.log | tr '\n' ' ' | cut -c1-200)"; done
for s in 4 5 6; do for a in dc_r37CM_ft r37CM_ft; do f=$b/run/s$s/${P}_$a/progress.json; [ -f $f ] && echo "R38b s$s $a: $(tr -d '\n ' < $f | cut -c1-160)"; done; done
tmux ls | grep -E "dot_r3"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
