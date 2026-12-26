#1 +50+a
#th2-wbpa-dot-d2s5lm-20261226-a01
(
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'Council R17 (agreed): SUBMIT D2-Cap2 s5 (anchor scaled by a random tau ~ U[0.35, 1] from pass 2 in training, the same tau sequence as s4), 195,904 steps; pre-registered reading at test tau 1 (R17/01 section 3); stops nothing\n'
date -u
hostname
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
pooldir=$O/dot_pool_20261223
pool=$pooldir/state
out=$O/dot_wbpa_d2s5lm_20261226
src=$out/src
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
if [ -e "$out" ]; then echo BATCH_ALREADY_SUBMITTED; "$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | tail -n 25; exit 0; fi
test -x "$PY"
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
(cd "$src" && "$PY" -u scripts/node_gpu_pool.py submit --pool "$pool" --base "$out/run" --log "$out/supervisor.log" --rows "$data/norm/local_rows_e2x" --requests "$data/downstream/requests.json" --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta "$src/resources/downstream_math_20261216/downstream_3task_meta.npz" --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 --jobs "5:${P}tr_cap2_cac_eqtx_2x") || echo SUBMIT_FAILED
sleep 30
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | head -n 30 | cut -c1-200 || true
tail -n 6 "$pooldir/daemon.log" | cut -c1-250
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
)
echo '=== mid-run calibration NLL (same step) - sphere runs against their bases; read only'
/mnt/local/conda-py311/envs/a2_env/bin/python3.11 - <<'PYEOF'
import json, glob
O = '/mnt/local/_outputs/deep-llms_th2'
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
def rows(f):
    out = {}
    try:
        for line in open(f):
            d = json.loads(line)
            if 'nll_r' in d:
                out[d['step']] = d['nll_r']
    except FileNotFoundError:
        pass
    return out
pairs = {
    'Cap2+sphere vs Cap2': (f'{O}/dot_wbpa_sphlm_20261226/run/s4/{P}tr_cap2_sph_eqtx_2x', f'{O}/dot_wbpa_cap2_20261226/run/s4/{P}tr_cap2_eqtx_2x'),
    'E3+sphere vs E3': (f'{O}/dot_wbpa_sphlm_20261226/run/s4/{P}tr_m4b2_sph_eqtx_2x', None),
    'Chen-Cap2 vs Cap2': (f'{O}/dot_wbpa_chencap2_20261226/run/s4/{P}tr_cap2_boall_eqtx_2x', f'{O}/dot_wbpa_cap2_20261226/run/s4/{P}tr_cap2_eqtx_2x'),
    'ChenTin-Cap2 vs Cap2': (f'{O}/dot_wbpa_botincap2_20261226/run/s4/{P}tr_cap2_botin_eqtx_2x', f'{O}/dot_wbpa_cap2_20261226/run/s4/{P}tr_cap2_eqtx_2x'),
}
e3 = sorted(glob.glob(f'{O}/dot_wbpa_*/run/s4/{P}tr_m4b2_eqtx_2x/calibration.jsonl'))
if e3:
    pairs['E3+sphere vs E3'] = (pairs['E3+sphere vs E3'][0], e3[0].rsplit('/', 1)[0])
for tag, (a, b) in pairs.items():
    ra = rows(f'{a}/calibration.jsonl'); rb = rows(f'{b}/calibration.jsonl') if b else {}
    if not ra:
        print(tag, 'no rows'); continue
    common = sorted(set(ra) & set(rb))
    last = max(ra)
    print(tag, 'last step', last, 'its nll_r', {k: round(v, 4) for k, v in ra[last].items()})
    for s in common[-3:]:
        print('   step', s, ' '.join(f'r{k} {ra[s][k] - rb[s][k]:+.4f}' for k in ra[s] if k in rb[s]))
PYEOF
