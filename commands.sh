#1 +40+a
#th2-o35g-dot-r67lmcompose-20260102-a01
printf 'o35g R67 LM-scale P1prime pilot (council 3/3: R57/61-62 agy + Codex, review R57/64, fixes R57/66; graded criteria R57/67-68), s4: waits for the three R66 bases (DOT eqw2, bo_all_eqw2, xA_eqw2; terminal.pt), then A: fine-tune only the 6 core blocks into Core_C (OPC) and Core_M (FineMath) per arm (R41 data, 8192 x 32), B: weight soup lambda on cal + validity check (specialists differentiated), C (only if B is valid for all arms): stack two cores and heal 4 stacks (c_to_m, m_to_c, soup_to_soup, pre_to_pre), D: compare (CPU). One job per GPU free of R63-R68 sessions. Never signals a process.\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
r66=$O/dot_o35g_r66lmbase_20260102
out=$O/dot_o35g_r67lmcompose_20260102
src=$out/src
D41=/mnt/local/_data/deep-llms_th2/dot_r41_data_20261229
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep -E "dot_r67"; cat $out/queue.log 2>/dev/null; exit 0; fi
[ -f scripts/lm_compose.py ] && grep -q "test-rows" scripts/lm_compose.py && grep -q "specialists_differentiated" scripts/lm_compose.py || { echo OLD_SRC; exit 0; }
[ -d $D41 ] || { echo NO_R41_DATA; exit 0; }
mkdir -p "$src" "$out"/{eqw2,bo_all_eqw2,xA_eqw2}
cp -r efficient_llm scripts "$src/"
cat > $out/job.sh <<J
i=\$1; arm=\$2; mode=\$3; tag=\$4
cd $src
CUDA_VISIBLE_DEVICES=\$i OMP_NUM_THREADS=4 $PY -u scripts/lm_compose.py --arm \$arm --run $r66/run --data $D41 --seed 4 --eval-rows 256 --test-rows 1024 \$mode --out $out/\$arm > $out/log_\${tag}.txt 2>&1
echo "END \$tag rc \$? \$(date -u +%H:%M)"
J
cat > $out/queue.sh <<Q
cd $src
P0=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
while true; do ok=1; for a in eqw2 bo_all_eqw2 xA_eqw2; do [ -f $r66/run/s4/\${P0}\$a/terminal.pt ] || ok=0; done; [ \$ok = 1 ] && break; sleep 120; done
echo "R66 bases ready \$(date -u +%H:%M)"
freegpu() {
  while true; do
    for i in 0 1 2 3 4 5 6 7; do
      busy=0
      for ss in dot_r63_g\$i dot_r64_g\$i dot_r65_g\$i dot_r66_g\$i dot_r67_g\$i dot_r68_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
      if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then echo \$i; return; fi
    done
    sleep 30
  done
}
launch() { g=\$(freegpu); tmux new-session -d -s dot_r67_g\$g "bash $out/job.sh \$g \$1 '\$2' \$3 > $out/direct_\$3.log 2>&1"; echo "\$3 -> GPU \$g at \$(date -u +%H:%M)"; sleep 20; }
waitall() { while tmux ls 2>/dev/null | grep -q "^dot_r67_g"; do sleep 60; done; }
for a in eqw2 bo_all_eqw2 xA_eqw2; do launch \$a "--finetune-core opc" ft_\${a}_opc; launch \$a "--finetune-core finemath" ft_\${a}_fm; done
waitall; echo "STEP A done \$(date -u +%H:%M)"
for a in eqw2 bo_all_eqw2 xA_eqw2; do launch \$a "--soup" soup_\$a; done
waitall; echo "STEP B done \$(date -u +%H:%M)"
valid=\$($PY -c "import json,sys; v=[json.load(open('$out/'+a+'/soup.json')).get('specialists_differentiated') for a in ('eqw2','bo_all_eqw2','xA_eqw2')]; print('VALID' if all(v) else 'INVALID', v)" 2>&1)
echo "validity (specialists differentiated, eqw2 / bo_all / xA): \$valid"
case "\$valid" in VALID*) ;; *) echo "STOP: task not valid (specialists not differentiated) -> inconclusive, no step C"; exit 0;; esac
for a in eqw2 bo_all_eqw2 xA_eqw2; do launch \$a "--compose --stack all" compose_\$a; done
waitall; echo "STEP C done \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES='' $PY -u scripts/lm_compose.py --compare eqw2=$out/eqw2 bo_all_eqw2=$out/bo_all_eqw2 xA_eqw2=$out/xA_eqw2 > $out/compare_s4.json 2> $out/compare_s4.err
echo "STEP D compare rc \$? \$(date -u +%H:%M)"
Q
tmux new-session -d -s dot_r67_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 20
cat $out/queue.log
for p in $r66/run/s4/*/progress.json; do echo "$(basename $(dirname $p) | sed 's/.*parsched_//'): $(tr -d '\n ' < $p | cut -c1-80)"; done
tmux ls | grep -E "dot_r6"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
