#1 +60+a
#th2-wbpa-dot-d2cond-20261226-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'Council R10 rule (agreed): when the chain24 v2 cap-8 base ends, if NEITHER v2 base learns the task (k 1-4 mean >= 90%% at R = its cap), SUBMIT D2 (CAC anchor cooling) on the DOT-Cap2 base, DCLM s4, 195,904 steps; if one learns, submit nothing (D2 must then pass the chain gate first). Runs in a tmux waiter; stops nothing\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
pooldir=$O/dot_pool_20261223
pool=$pooldir/state
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
c2=$O/dot_chainv2_20261226
out=$O/dot_wbpa_cap2cac_20261226
src=$out/src
w=$O/dot_d2cond_20261226
if [ -e "$w" ]; then echo D2COND_ALREADY_STARTED; cat $w/log.txt 2>/dev/null | tail -n 8; exit 0; fi
mkdir -p "$w" "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
grep -q "tr_cap2_cac_eqtx_2x" "$src/efficient_llm/warm_order/loop_screen.py" || { echo SPEC_MISSING; exit 0; }
cat > "$w/job.sh" <<JOB
n=0; until test -f $c2/cap8/chain24_dot/s4/summary.json; do n=\$((n+1)); [ \$n -gt 80 ] && { echo CAP8_WAIT_TIMEOUT; exit 0; }; sleep 30; done
verdict=\$("$PY" -c "
import json
def learns(f, cap):
    try: s = json.load(open(f))
    except Exception: return None
    r = s['results']['measurement'][str(cap)]
    return sum(r[str(k)] for k in (1, 2, 3, 4)) / 4
a = learns('$c2/cap4/chain24_dot/s4/summary.json', 4); b = learns('$c2/cap8/chain24_dot/s4/summary.json', 8)
print('cap4 k1-4 at R4', a, 'cap8 k1-4 at R8', b)
print('LEARNS' if any(v is not None and v >= .9 for v in (a, b)) else 'NEITHER_LEARNS')
")
echo "\$verdict"
if echo "\$verdict" | grep -q NEITHER_LEARNS; then
  (cd "$src" && "$PY" -u scripts/node_gpu_pool.py submit --pool "$pool" --base "$out/run" --log "$out/supervisor.log" --rows "$data/norm/local_rows_e2x" --requests "$data/downstream/requests.json" --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta "$src/resources/downstream_math_20261216/downstream_3task_meta.npz" --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 --jobs "4:${P}tr_cap2_cac_eqtx_2x") || echo SUBMIT_FAILED
else
  echo "D2_NOT_SUBMITTED (a v2 base learns: D2 must pass the chain gate first)"
fi
date -u
JOB
tmux new-session -d -s dot_d2cond "bash $w/job.sh > $w/log.txt 2>&1"
sleep 5; tmux ls 2>/dev/null | grep dot_d2cond
