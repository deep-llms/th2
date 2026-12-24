#1 +420+a
#th2-wbpa-dot-l284-2x-switch-20261224-a01
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf 'USER (24 Dec): stop the current jobs, run the 2x check first on the B200 (one seed).\n'
date -u
hostname
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
O=/mnt/local/_outputs/deep-llms_th2
pooldir=$O/dot_pool_20261223
pool=$pooldir/state
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
df -h /mnt/local | tail -n 1
printf 'PART 1: withdraw the 8 queued jobs by pre-creating their fit logs (the pool then records START_FAILED; signals nothing)\n'
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | grep -E '"queue"|l279_.*lt125|l280_|l281_' | cut -c1-120 | head -n 12 || true
for spec in dot_wbpa_l279_20261224:4:tr_r32b8_lt125q5_eqt dot_wbpa_l279_20261224:5:tr_r32b8_lt125q5_eqt \
            dot_wbpa_l280_20261224:4:tr_r32b8_p1q05_eqt dot_wbpa_l280_20261224:5:tr_r32b8_p1q05_eqt \
            dot_wbpa_l281_20261224:4:tr_r32b8_p1q1fz_eqt dot_wbpa_l281_20261224:5:tr_r32b8_p1q1fz_eqt \
            dot_wbpa_l281_20261224:4:tr_r32b8_p1q5fz_eqt dot_wbpa_l281_20261224:5:tr_r32b8_p1q5fz_eqt; do
  b=${spec%%:*}; r=${spec#*:}; s=${r%%:*}; arm=${r#*:}
  d=$O/$b/run/logs; f=$d/fit-s$s-$P$arm.log
  if [ ! -d "$O/$b/run" ]; then echo "NO_BATCH $b"; continue; fi
  mkdir -p "$d"
  if [ -e "$f" ]; then echo "ALREADY_STARTED $b s$s $arm"
  else printf 'CANCELLED 24 Dec by the user (stop the current jobs; 2x check first). Pre-created so the pool records START_FAILED.\n' > "$f" && echo "WITHDRAWN $b s$s $arm"; fi
done
printf 'PART 2: submit L284 (2x check, seed 4, 9 jobs; snapshots every 1/8 + depth calibration log)\n'
out=$O/dot_wbpa_l284_20261224
src=$out/src
if [ -e "$out" ]; then echo BATCH_ALREADY_SUBMITTED; else
  mkdir -p "$src/docs/results/local_rows_20261126"
  cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
  cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
  (cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
  wc -l "$out/src.sha256"
  grep -c "KEEP_PARTS = 8" "$src/scripts/loop_screen_study.py"
  jobs="4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_r32b8_eqw2_2x 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_r32b8_sct_eqt_2x 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_r32b8_tinc_eqt_2x 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_r32b8_p1q1_eqt_2x 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_r32b8_p1q5_eqt_2x 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_r32b8_p1q05_eqt_2x 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_r32b8_p1q1fz_eqt_2x 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2_2x 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_r32b8_p1q5fz_eqt_2x"
  (cd "$src" && "$PY" -u scripts/node_gpu_pool.py submit --pool "$pool" --base "$out/run" --log "$out/supervisor.log" --rows "$data/norm/local_rows_e2x" --requests "$data/downstream/requests.json" --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta "$src/resources/downstream_math_20261216/downstream_3task_meta.npz" --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 --jobs $jobs) || echo SUBMIT_FAILED
fi
sleep 45
printf 'PART 3: stop exactly the 8 running L279 fits (pool stage leaders only, by pidfd)\n'
date -u
CUDA_VISIBLE_DEVICES= "$PY" -I - <<'PYEOF'
import json, os, signal, sys, time
from pathlib import Path
sys.path.insert(0, '/mnt/local/_outputs/deep-llms_th2/dot_pool_20261223/src')
from scripts.gpu_process import pidfd_open, pidfd_send_signal  # syscall fallback: the node python lacks the wrappers
root = Path('/mnt/local/_outputs/deep-llms_th2')
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
targets = [('dot_wbpa_l279_20261224', s, a) for a in ('tr_r32b8_sct01_eqt', 'tr_r32b8_tinc01_eqt', 'tr_r32b8_sctW_eqt',
                                                       'tr_r32b8_tincW_eqt') for s in (4, 5)]
daemon = json.loads((root / 'dot_pool_20261223/state/admission.json').read_text())['pid']
def cmd(pid):
    try:
        return (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return []
def stat(pid):
    f = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
    return int(f[1]), int(f[2]), f[0]
found = {}
for p in Path('/proc').iterdir():
    if not p.name.isdigit():
        continue
    c = [x.decode(errors='replace') for x in cmd(int(p.name))]
    if 'scripts/local_screen.py' not in c or 'run' not in c:
        continue
    for batch, seed, arm in targets:
        try:
            ok = (c[c.index('--arm') + 1] == P + arm and c[c.index('--seed') + 1] == str(seed)
                  and c[c.index('--base') + 1] == str(root / batch / 'run'))
        except (ValueError, IndexError):
            ok = False
        if ok:
            found.setdefault((batch, seed, arm), []).append(int(p.name))
plan = []
for t in targets:
    pids = found.get(t, [])
    if len(pids) != 1:
        print('SKIP (not exactly one matching fit):', t, pids)
        continue
    pid = pids[0]
    ppid, pgrp, state = stat(pid)
    if ppid != daemon or pgrp != pid:
        print('SKIP (not a pool stage leader):', t, pid, 'ppid', ppid, 'pgrp', pgrp, 'daemon', daemon)
        continue
    plan.append((t, pid))
print('PLAN', [(t[1], t[2][9:], pid) for t, pid in plan], flush=True)
def group(pg):
    out = []
    for p in Path('/proc').iterdir():
        if p.name.isdigit():
            try:
                _, g, st = stat(int(p.name))
            except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError):
                continue
            if g == pg and st not in ('Z', 'X'):
                out.append(int(p.name))
    return out
def signal_group(pg, sig):
    for pid in group(pg):
        try:
            fd = pidfd_open(pid)
        except (ProcessLookupError, OSError):
            continue
        try:
            if stat(pid)[1] == pg:
                pidfd_send_signal(fd, sig)
        except (ProcessLookupError, FileNotFoundError, OSError):
            pass
        finally:
            os.close(fd)
for t, pid in plan:
    signal_group(pid, signal.SIGTERM)
    print('SIGTERM sent to the stage group of', t, pid, flush=True)
deadline = time.time() + 90
while time.time() < deadline and any(group(pid) for _, pid in plan):
    time.sleep(3)
for t, pid in plan:
    left = group(pid)
    if left:
        signal_group(pid, signal.SIGKILL)
        print('escalated after 90 s:', t, left, flush=True)
time.sleep(5)
for t, pid in plan:
    print('STOPPED' if not group(pid) else 'STILL_ALIVE', t, pid, flush=True)
PYEOF
sleep 150
date -u
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | grep -E '"frozen"|"failures"|"[0-7]": "dot|"queue"' | cut -c1-170 || true
tail -n 30 "$pooldir/daemon.log" | cut -c1-220
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
