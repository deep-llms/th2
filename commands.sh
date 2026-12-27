#1 +60+a
#th2-o35g-dot-dclm-direct-sph1-20261227-a01
printf 'o35g (council R27, both agree): DOT-Cap2 + sph1 (pass-1 prelude normalisation) s5 / s6, 195,904 steps, 2x budget, to complete the three-seed paired table with Cap2 and Cap2 + sphere T_in; directly, one job per GPU on GPUs 3-4, with the pool stage commands (scripts/node_direct_jobs.py: fit, downstream, downstream r1..r32, same pins and log layout). The pool daemon cannot start here: the runner guard started a second burn (polite_burn.py) next to the native burn. Touches no other process\n'
date -u
set -uo pipefail
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
out=$O/dot_o35g_sph1_20261227
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then echo BATCH_ALREADY_STARTED; tmux ls | grep dot_r25dclm; exit 0; fi
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
common="--base $out/run --rows $data/norm/local_rows_e2x --requests $data/downstream/requests.json --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta $src/resources/downstream_math_20261216/downstream_3task_meta.npz --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1"
(cd "$src" && "$PY" scripts/node_direct_jobs.py $common --gpu 3 --job "5:${P}tr_cap2_sph1_eqtx_2x" --dry-run 2>/dev/null | head -2 | cut -c1-160)
i=3
for j in "5:${P}tr_cap2_sph1_eqtx_2x" "6:${P}tr_cap2_sph1_eqtx_2x"; do
  tmux new-session -d -s dot_r25dclm_$i -c "$src" "$PY -u scripts/node_direct_jobs.py $common --gpu $i --job $j > $out/direct_$i.log 2>&1"
  echo "STARTED GPU $i $j"
  i=$((i+1))
done
sleep 45
tmux ls | grep dot_r25dclm
cat $out/direct_*.log 2>/dev/null | tail -5
ls $out/run/logs 2>/dev/null
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
