#1 +40+a
#th2-wbpa-dot-lmeval14-20261226-a02
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'Evaluation only on finished DCLM checkpoints (agreed controls, R09 / R13): DOT-Cap2 s4 with the past-cap hard freeze (2510.14961) and D2-Cap2 s4 at fixed test tau 1 / 0.5 / 0.707; only on idle GPUs with an empty pool queue; prints new summaries; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
O=/mnt/local/_outputs/deep-llms_th2
POOL=$O/dot_pool_20261223
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
for f in $O/dot_wbpa_r11_20261226/run/s*/*/summary.json $O/dot_wbpa_dotgoc5_20261226/run/s*/*/summary.json; do test -f $f && "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print('SUMMARY', sys.argv[1].split('/run/')[1][-60:], 'train_s', round(d['train_seconds']), ' '.join(f'{k} {v:.4f}' for k, v in sorted(d['nll'].items(), key=lambda kv: (len(kv[0]), kv[0]))))" $f; done
echo '=== chain12 R14 results'
cat $O/dot_r14c_20261226/log_*.txt $O/dot_r14w_20261226/log_*.txt 2>/dev/null | grep -E "END|WORKER_DONE"
"$PY" - <<'PYEOF'
import json, os, glob
O = '/mnt/local/_outputs/deep-llms_th2'
def view(tag, res, Rs=('4', '6', '8', '12', '16', '32')):
    m, p = res['measurement'], res.get('measurement_in4', {})
    out = []
    for R in Rs:
        if R not in m:
            continue
        H = sum(m[R][k] for k in ('9', '10', '11')) / 3
        mean = sum(m[R].values()) / len(m[R])
        s = f'R{R} TB {100*mean:.1f} H {100*H:.1f}'
        if R in p:
            pp = sum(p[R][k] for k in ('9', '10', '11')) / 3
            s += f' S {100*(4*H-pp)/3:.1f}'
        out.append(s)
    print(tag, ' | '.join(out))
B = f'{O}/dot_r14c_20261226'
for d in sorted(glob.glob(f'{B}/chain24_*_s[0-9]')):
    tag = os.path.basename(d)
    if os.path.exists(f'{d}/summary.json'):
        view(tag, json.load(open(f'{d}/summary.json'))['results'])
    if os.path.exists(f'{d}/post/post_cap.json'):
        for cfg, r in json.load(open(f'{d}/post/post_cap.json')).items():
            if cfg != 'base':
                view(f'{tag}+{cfg}', r, ('4', '8', '16', '32'))
for f in sorted(glob.glob(f'{B}/eval_*/post_cap.json')):
    tag = f.split('/')[-2]
    for cfg, r in json.load(open(f)).items():
        view(f'{tag}:{cfg}', r, ('4', '8', '16', '32'))
for f in sorted(glob.glob(f'{O}/dot_r14w_20261226/*/reentry_diag.json')):
    d = json.load(open(f)); print('REENTRY', f.split('/')[-2], json.dumps(d.get('two_by_two')), 'nmatch', json.dumps({k: round(v, 4) for k, v in d.get('nmatch_nll', {}).items()}))
    for t, row in d.get('passes', {}).items():
        print('  pass', t, json.dumps({k: round(v, 4) for k, v in row.items()}))
PYEOF
eout=$O/dot_lmeval14_20261226
if [ -e "$eout" ]; then echo LMEVAL14_ALREADY_STARTED; exit 0; fi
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
# leave the first $qlen free GPUs to the pool's queued jobs (the pool waits 40 s of empty nvidia-smi before placing)
gpus=$(pool_free_gpus | tr ' ' '\n' | sed '/^$/d' | tail -n +$((qlen + 1)) | head -n 2 | tr '\n' ' ')
set -- $gpus
[ $# -ge 1 ] && [ "$qlen" -lt 99 ] || { echo "NO_IDLE_GPU ($gpus, queue $qlen)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 0; }
ga=$1; gb=${2:-$1}; echo "Cap2 hard freeze on GPU $ga, D2 tau controls on GPU $gb"
mkdir -p "$eout/src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$eout/src/"
cp docs/results/local_rows_20261126/manifest.json "$eout/src/docs/results/local_rows_20261126/"
grep -q "cfg.startswith('tau')" "$eout/src/scripts/lm_post_cap_eval.py" || { echo OLD_LMEVAL; exit 0; }
c2=$O/dot_wbpa_cap2_20261226/run/s4/${P}tr_cap2_eqtx_2x; d2=$O/dot_wbpa_cap2cac_20261226/run/s4/${P}tr_cap2_cac_eqtx_2x
tmux new-session -d -s dot_lmeval14_a "cd $eout/src && CUDA_VISIBLE_DEVICES=$ga $PY -u -m scripts.lm_post_cap_eval --rows $data/norm/local_rows_e2x --run $c2 --arm ${P}tr_cap2_eqtx_2x --seed 4 --cap 2 --configs hfzm0.1 hfzm0.15 hfzm0.05 --depths 3 4 6 8 16 32 --device cuda --output $eout/cap2_s4 > $eout/log_cap2_s4.txt 2>&1"
tmux new-session -d -s dot_lmeval14_b "cd $eout/src && CUDA_VISIBLE_DEVICES=$gb $PY -u -m scripts.lm_post_cap_eval --rows $data/norm/local_rows_e2x --run $d2 --arm ${P}tr_cap2_cac_eqtx_2x --seed 4 --cap 2 --configs tau1 tau0.5 tau0.707 --depths 2 3 4 6 8 16 32 --device cuda --output $eout/d2_s4 > $eout/log_d2_s4.txt 2>&1"
sleep 10; tmux ls | grep dot_lmeval14
