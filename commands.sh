#1 +40+a
#th2-wbpa-dot-r20read-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 DOT_NO_CKPT_MAX=8
printf 'READ: depth NLL and paired downstream of the finished R18 fits (Cap2 + pass-1 norm, E3 + pass-1 norm, Cap2 + fixed tau) against their same-seed bases; then (evaluation only, tmux, free GPU the pool does not need) D2-Cap2 s5 and Cap2 + fixed tau s4 NLL at test tau 1 / 0.675 and D2 s5 downstream at tau 1 (R17 reading rule), plus the pending Cap2 + sphere hard-freeze eval; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
"$PY" - <<'PYEOF'
import json, os, glob
import numpy as np
O = '/mnt/local/_outputs/deep-llms_th2'
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
cap2 = f'{O}/dot_wbpa_cap2_20261226/run/s4/{P}tr_cap2_eqtx_2x'
e3 = sorted(glob.glob(f'{O}/dot_wbpa_*/run/s4/{P}tr_m4b2_eqtx_2x'))[0]
cap2s5 = f'{O}/dot_wbpa_r11_20261226/run/s5/{P}tr_cap2_eqtx_2x'
rows = [('Cap2+sph1', f'{O}/dot_wbpa_r18_20261226/run/s4/{P}tr_cap2_sph1_eqtx_2x', cap2),
        ('Cap2+sphere', f'{O}/dot_wbpa_sphlm_20261226/run/s4/{P}tr_cap2_sph_eqtx_2x', cap2),
        ('E3+sph1', f'{O}/dot_wbpa_r18_20261226/run/s4/{P}tr_m4b2_sph1_eqtx_2x', e3),
        ('E3+sphere', f'{O}/dot_wbpa_sphlm_20261226/run/s4/{P}tr_m4b2_sph_eqtx_2x', e3),
        ('Cap2+fixtau(sched)', f'{O}/dot_wbpa_r18_20261226/run/s4/{P}tr_cap2_cacfix_eqtx_2x', cap2),
        ('D2-Cap2 s5(sched)', f'{O}/dot_wbpa_d2s5lm_20261226/run/s5/{P}tr_cap2_cac_eqtx_2x', cap2s5)]
T3 = ('hellaswag', 'piqa', 'arc_easy')
rng = np.random.default_rng(7)
for tag, d, b in rows:
    if not os.path.exists(f'{d}/summary.json'):
        print(tag, 'NOT_DONE'); continue
    s = json.load(open(f'{d}/summary.json')); na = s['nll']; nb = json.load(open(f'{b}/summary.json'))['nll']
    ks = [k for k in ('r1', 'r2', 'r3', 'r4', 'r6', 'r8', 'r16', 'r32') if k in na and k in nb]
    print(tag, 'train_s', round(s.get('train_seconds') or 0), '| NLL', ' '.join(f'{k} {na[k]:.4f}' for k in ks))
    print('   minus base', ' '.join(f'{k} {na[k] - nb[k]:+.4f}' for k in ks))
    for R in (1, 2, 4, 8, 32):
        fa, fb = f'{d}/downstream_items_r{R}.npz', f'{b}/downstream_items_r{R}.npz'
        if not (os.path.exists(fa) and os.path.exists(fb)):
            continue
        a, c = np.load(fa), np.load(fb)
        diffs = [a[f'{t}_correct'].astype(float) - c[f'{t}_correct'].astype(float) for t in T3]
        m = np.mean([x.mean() for x in diffs])
        bm = [np.mean([x[rng.integers(0, len(x), len(x))].mean() for x in diffs]) for _ in range(1000)]
        dl = a['lambada_openai_correct'].astype(float) - c['lambada_openai_correct'].astype(float)
        print(f'   DS r{R}: 3-task {100*m:+.2f} [{100*np.quantile(bm,.025):+.2f}, {100*np.quantile(bm,.975):+.2f}]  LAMBADA {100*dl.mean():+.2f}')
PYEOF
eout=$O/dot_r20eval_20261226
if [ -e "$eout" ]; then echo R20EVAL_ALREADY_STARTED; exit 0; fi
qlen=$("$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | "$PY" -c "import json,sys
try:
    print(len(json.JSONDecoder().raw_decode(sys.stdin.read().lstrip())[0].get('queue', [])))
except Exception:
    print(99)" || echo 99)
# idle GPUs for out-of-pool jobs: < 1 GB used AND not in the pool's "running" map (a pool job between its fit and its
# downstream stages shows < 1 GB); prints a space-separated list
pool_free_gpus() {
  local busy
  busy=$("$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | "$PY" -c "import json,sys
try:
    d = json.JSONDecoder().raw_decode(sys.stdin.read().lstrip())[0]; print(' '.join(str(k) for k in d.get('running', {})))
except Exception:
    print('ALL')" || echo ALL)
  [ "$busy" = ALL ] && return 0
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v busy=" $busy " '$2 < 1024 && index(busy, " " $1 " ") == 0 {print $1}' | tr '\n' ' '
}
g=$(pool_free_gpus | tr ' ' '\n' | sed '/^$/d' | tail -n +$((qlen + 1)) | head -n 1)
[ -n "$g" ] && [ "$qlen" -lt 99 ] || { echo "NO_IDLE_GPU for the evals (queue $qlen)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 0; }
d2s5=$O/dot_wbpa_d2s5lm_20261226/run/s5/${P}tr_cap2_cac_eqtx_2x; fix=$O/dot_wbpa_r18_20261226/run/s4/${P}tr_cap2_cacfix_eqtx_2x
test -f $d2s5/terminal.pt -a -f $fix/terminal.pt || { echo "EVAL_CKPT_MISSING"; exit 0; }
echo "evals on GPU $g"
mkdir -p "$eout/src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$eout/src/"
cp docs/results/local_rows_20261126/manifest.json "$eout/src/docs/results/local_rows_20261126/"
job="cd $eout/src;"
job="$job CUDA_VISIBLE_DEVICES=$g $PY -u -m scripts.lm_post_cap_eval --rows $data/norm/local_rows_e2x --run $d2s5 --arm ${P}tr_cap2_cac_eqtx_2x --seed 5 --cap 2 --configs tau1 --depths 2 3 4 6 8 16 32 --device cuda --output $eout/d2_s5 > $eout/log_d2s5.txt 2>&1; echo END_D2S5;"
job="$job CUDA_VISIBLE_DEVICES=$g $PY -u -m scripts.lm_post_cap_eval --rows $data/norm/local_rows_e2x --run $fix --arm ${P}tr_cap2_cacfix_eqtx_2x --seed 4 --cap 2 --configs tau1 tau0.675 --depths 2 3 4 8 32 --device cuda --output $eout/fix_s4 > $eout/log_fix.txt 2>&1; echo END_FIX;"
job="$job CUDA_VISIBLE_DEVICES=$g $PY -u -m scripts.lm_post_cap_eval --rows $data/norm/local_rows_e2x --run $O/dot_wbpa_sphlm_20261226/run/s4/${P}tr_cap2_sph_eqtx_2x --arm ${P}tr_cap2_sph_eqtx_2x --seed 4 --cap 2 --configs hfzm0.1 --depths 3 4 8 16 32 --device cuda --output $eout/sph_s4 > $eout/log_sph.txt 2>&1; echo END_SPH;"
for R in 2 3 8 32 1; do
  job="$job CUDA_VISIBLE_DEVICES=$g $PY -u scripts/node_depth_items.py node-score --base $O/dot_wbpa_d2s5lm_20261226/run --seed 5 --arm ${P}tr_cap2_cac_eqtx_2x --requests $data/downstream/requests.json --meta $eout/src/resources/downstream_math_20261216/downstream_3task_meta.npz --steps $R --cfg ev:cac_tau=1 > $eout/log_ds_r$R.txt 2>&1; echo END_DS_R$R;"
done
tmux new-session -d -s dot_r20eval "bash -c '$job' > $eout/log.txt 2>&1"
sleep 5; tmux ls | grep dot_r20eval
