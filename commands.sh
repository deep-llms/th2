#1 +240+a
#th2-wbpa-dot-stop-offgoal-l269b-20261222-a01
set -uo pipefail
printf 'USER-AUTHORISED STOP (22 Dec: "sửa lại mục tiêu thì hủy chạy mấy cái kia"): exactly five pool fits -\n'
printf '  L263 s4/s5 tr_r32b8_p1q75_eqt, L263 s6 tr_r32b8_p1q25_eqt, L263 s6 tr_r32b8_p1q50_eqt, L265 s4 tr_r32b8_loguni_eqt;\n'
printf '  L265 s5 (not started) is cancelled by moving the L265 source copy aside first. Nothing else is touched.\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
o5=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l265_20261222
test -d "$o5/src" && mv "$o5/src" "$o5/src.cancelled_20261222" && printf 'L265 s5 cancelled on 22 Dec (off-goal); s4 stopped by the user-authorised stop\n' > "$o5/CANCELLED.txt"
CUDA_VISIBLE_DEVICES= "$PY" -I - <<'PYEOF'
import json, os, signal, time
from pathlib import Path
root = Path('/mnt/local/_outputs/deep-llms_th2')
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
targets = [('dot_wbpa_l263_20261222', 4, 'tr_r32b8_p1q75_eqt'), ('dot_wbpa_l263_20261222', 5, 'tr_r32b8_p1q75_eqt'),
           ('dot_wbpa_l263_20261222', 6, 'tr_r32b8_p1q25_eqt'), ('dot_wbpa_l263_20261222', 6, 'tr_r32b8_p1q50_eqt'),
           ('dot_wbpa_l265_20261222', 4, 'tr_r32b8_loguni_eqt')]
daemon = json.loads((root / 'dot_pool_20261221/state/admission.json').read_text())['pid']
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
print('PLAN', [(t[0][9:13], t[1], t[2], pid) for t, pid in plan], flush=True)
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
            fd = os.pidfd_open(pid)
        except (ProcessLookupError, OSError):
            continue
        try:
            if stat(pid)[1] == pg:
                signal.pidfd_send_signal(fd, sig)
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
sleep 100
"$PY" /mnt/local/_outputs/deep-llms_th2/dot_pool_20261221/src/scripts/node_gpu_pool.py status --pool /mnt/local/_outputs/deep-llms_th2/dot_pool_20261221/state | grep -E '"frozen"|"failures"|"[0-7]": "dot' | cut -c1-170
tail -n 25 /mnt/local/_outputs/deep-llms_th2/dot_pool_20261221/daemon.log | cut -c1-200
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
printf "=== L269 cancel + L269b submit (idempotent) ===\n"
set -uo pipefail
printf 'PART 1: cancel the not-yet-started L269 jobs (its q50_r1t arm is redundant); signals no process\n'
date -u
o9=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l269_20261222
if python3 -c "import json,sys;j=json.load(open(sys.argv[1]));print('pending',len(j['pending']),'running',j['running']);sys.exit(0 if not j['running'] else 3)" "$o9/run/jobs.json"; then
  test -d "$o9/src" && mv "$o9/src" "$o9/src.cancelled_20261222" && printf 'L269 cancelled on 22 Dec (q50_r1t redundant with L267 fx1r / L269b fx1ri); fx1ri and q50_bud resubmitted as L269b\n' > "$o9/CANCELLED.txt"
  ls -la "$o9"
else
  echo NOT_CANCELLED_A_JOB_ALREADY_RUNS
  exit 0
fi
printf 'PART 2: submit L269b\n'
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
printf "SUBMIT L269b TO THE SHARED GPU POOL (stops nothing)\n"
date -u
hostname
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
pooldir=/mnt/local/_outputs/deep-llms_th2/dot_pool_20261221
pool=$pooldir/state
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l269b_20261222
src=$out/src
if [ -e "$out" ]; then echo BATCH_ALREADY_SUBMITTED; "$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | tail -n 25; exit 0; fi
test -x "$PY"
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | tail -n 1
mkdir -p "$src/docs/results/local_rows_20261126"
cp -r efficient_llm scripts eval resources run_experiments.py "$src/"
cp docs/results/local_rows_20261126/manifest.json "$src/docs/results/local_rows_20261126/"
(cd "$src" && find efficient_llm scripts eval run_experiments.py docs -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$out/src.sha256")
wc -l "$out/src.sha256"
jobs="4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_r32_fx1ri 4:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_q50_bud 5:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_r32_fx1ri 5:dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_s1x_q50_bud"
(cd "$src" && "$PY" -u scripts/node_gpu_pool.py submit --pool "$pool" --base "$out/run" --log "$out/supervisor.log" --rows "$data/norm/local_rows_e2x" --requests "$data/downstream/requests.json" --downstream-r1 --downstream-depths 1 2 4 8 16 32 --downstream-meta "$src/resources/downstream_math_20261216/downstream_3task_meta.npz" --env DOT_NO_CKPT_MAX=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 --jobs $jobs)
sleep 45
"$PY" "$pooldir/src/scripts/node_gpu_pool.py" status --pool "$pool" | head -n 40 | cut -c1-200
tail -n 8 "$pooldir/daemon.log" | cut -c1-250
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
