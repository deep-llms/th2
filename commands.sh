#1 +40+a
#th2-o35g-dot-r70xb-20260102-a01
printf 'o35g R70 (council 3/3: R57/81 Codex, R57/82 agy): LM composition pilot, one extra DOT arm xB_eqw2 (T_in only, final_t=False), s4: base (R66 recipe: eqw2, d768 (1,6,1), DCLM, 1x, 72,960 steps) -> fine-tune 6 cores opc/finemath -> soup + validity -> compose -> compare vs the R67 s4 bo_all / xA dirs at the locked milestone 500 (--dot-arm xB_eqw2). Hard stop rule: if G_xB does not beat both controls with CI > 0, close LM composition. Also CPU step 0: R67 s4 G by domain / order / milestone. Never signals a process\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
R37D=/mnt/local/_data/deep-llms_th2/dot_r37_data_20261229
D41=/mnt/local/_data/deep-llms_th2/dot_r41_data_20261229
r67=$O/dot_o35g_r67lmcompose_20260102
out=$O/dot_o35g_r70xb_20260102
src=$out/src
P0=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
A=${P0}xB_eqw2
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r70; cat $out/queue.log 2>/dev/null; exit 0; fi
[ -d $D41 ] && [ -d $R37D ] || { echo NO_DATA; exit 0; }
[ -f $r67/compare_s4.json ] || { echo NO_R67; exit 0; }
grep -q '"xB_eqw2": P0_PREFIX' scripts/lm_compose.py && grep -q -- '--dot-arm' scripts/lm_compose.py || { echo OLD_SRC; exit 0; }
grep -q "('xB', dict(final_t=False))" efficient_llm/warm_order/loop_screen.py || { echo NO_XB_SPEC; exit 0; }
mkdir -p "$src/docs/results/local_rows_20261126" "$out/diag" "$out/xB_eqw2"
cp -r efficient_llm scripts eval resources run_experiments.py tests "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
base="--base $out/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-r1 --downstream-depths 4 8 --downstream-meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz --env OMP_NUM_THREADS=2 DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1"
# step 0 (CPU): R67 s4 G by domain / order / milestone
$PY - > $out/r67_step0.txt 2>&1 <<PYEOF
import json
d=json.load(open('$r67/compare_s4.json'))
print('locked', d.get('locked_common_milestone_step'), 'verdict', d.get('verdict'))
for t,sl in d.get('by_milestone',{}).items():
    for arm,a in sl.get('arms',{}).items():
        g=a.get('G_X_soup_healed_minus_composed_healed',{}); gcm=a.get('G_X_c_to_m',{}); gmc=a.get('G_X_m_to_c',{})
        print('t',t,arm,'G',g.get('macro_3domain_diff_nll'),'per_dom',{k:v.get('token_weighted_diff_nll') for k,v in (g.get('per_domain') or {}).items()},
              'G_cm',gcm.get('macro_3domain_diff_nll'),'G_mc',gmc.get('macro_3domain_diff_nll'),
              'ss',a.get('soup_to_soup_healed_at_milestone',{}).get('test_macro_nll'),'cm',a.get('c_to_m_at_milestone',{}).get('test_macro_nll'),
              'mc',a.get('m_to_c_at_milestone',{}).get('test_macro_nll'),'pp',a.get('pre_to_pre_healed_at_milestone',{}).get('test_macro_nll'),
              'soup0',a.get('soup_0step_r2_test',{}).get('test_macro_nll'),'base',a.get('base_r2_test',{}).get('test_macro_nll'))
PYEOF
cat > $out/job_base.sh <<J
i=\$1
cd $src
$PY -u scripts/node_direct_jobs.py $base --gpu \$i --job 4:$A
echo "END s4 xB fit+downstream rc \$? \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES=\$i CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u scripts/r39_contraction.py --run $out/run/s4/$A --arm $A --rows $R37D --out $out/diag/s4/xB --rmax 12 --n 32 --sources edu opc finemath > $out/diag_s4_xB.log 2>&1
echo "END s4 xB diag rc \$? \$(date -u +%H:%M)"
J
cat > $out/job_comp.sh <<J
i=\$1; mode=\$2; tag=\$3
cd $src
CUDA_VISIBLE_DEVICES=\$i OMP_NUM_THREADS=4 $PY -u scripts/lm_compose.py --arm xB_eqw2 --run $out/run --data $D41 --seed 4 --eval-rows 256 --test-rows 1024 \$mode --out $out/xB_eqw2 > $out/log_\${tag}.txt 2>&1
echo "END \$tag rc \$? \$(date -u +%H:%M)"
J
cat > $out/queue.sh <<Q
cd $src
freegpu() {
  while true; do
    for i in 0 1 2 3 4 5 6 7; do
      busy=0
      for ss in dot_r67_g\$i dot_r68_g\$i dot_r69_g\$i dot_r70_g\$i; do tmux has-session -t \$ss 2>/dev/null && busy=1; done
      if [ \$busy = 0 ] && [ "\$(nvidia-smi --id=\$i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 8000 ]; then echo \$i; return; fi
    done
    sleep 30
  done
}
launch() { g=\$(freegpu); tmux new-session -d -s dot_r70_g\$g "\$1 > $out/direct_\$2.log 2>&1"; echo "\$2 -> GPU \$g at \$(date -u +%H:%M)"; sleep 20; }
waitall() { while tmux ls 2>/dev/null | grep -q "^dot_r70_g"; do sleep 60; done; }
g=\$(freegpu); tmux new-session -d -s dot_r70_g\$g "bash $out/job_base.sh \$g > $out/direct_base.log 2>&1"; echo "base xB s4 -> GPU \$g at \$(date -u +%H:%M)"
while [ ! -f $out/run/s4/$A/terminal.pt ]; do sleep 120; done
echo "xB base ready \$(date -u +%H:%M)"
g=\$(freegpu); tmux new-session -d -s dot_r70_g\$g "bash $out/job_comp.sh \$g '--finetune-core opc' ft_opc > $out/direct_ft_opc.log 2>&1"; echo "ft_opc -> GPU \$g"; sleep 20
g=\$(freegpu); tmux new-session -d -s dot_r70_g\$g "bash $out/job_comp.sh \$g '--finetune-core finemath' ft_fm > $out/direct_ft_fm.log 2>&1"; echo "ft_fm -> GPU \$g"; sleep 20
waitall; echo "STEP A done \$(date -u +%H:%M)"
g=\$(freegpu); tmux new-session -d -s dot_r70_g\$g "bash $out/job_comp.sh \$g '--soup' soup > $out/direct_soup.log 2>&1"; echo "soup -> GPU \$g"; sleep 20
waitall; echo "STEP B done \$(date -u +%H:%M)"
valid=\$($PY -c "import json; print(json.load(open('$out/xB_eqw2/soup.json')).get('specialists_differentiated'))" 2>&1)
echo "xB validity (specialists differentiated): \$valid"
[ "\$valid" = True ] || { echo "STOP: xB specialists not differentiated -> inconclusive, no step C"; exit 0; }
g=\$(freegpu); tmux new-session -d -s dot_r70_g\$g "bash $out/job_comp.sh \$g '--compose --stack all' compose > $out/direct_compose.log 2>&1"; echo "compose -> GPU \$g"; sleep 20
waitall; echo "STEP C done \$(date -u +%H:%M)"
CUDA_VISIBLE_DEVICES='' $PY -u scripts/lm_compose.py --compare xB_eqw2=$out/xB_eqw2 bo_all_eqw2=$r67/bo_all_eqw2 xA_eqw2=$r67/xA_eqw2 --dot-arm xB_eqw2 --milestone 500 > $out/compare_xB_s4.json 2> $out/compare_xB_s4.err
echo "STEP D compare rc \$? \$(date -u +%H:%M)"
Q
tmux new-session -d -s dot_r70_q "bash $out/queue.sh > $out/queue.log 2>&1" && echo "QUEUE STARTED"
sleep 15
cat $out/r67_step0.txt | cut -c1-600
cat $out/queue.log
tmux ls | grep -E "dot_r6|dot_r7"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
