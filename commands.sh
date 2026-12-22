#1 +240+a
#th2-wbpa-dot-cancel-elr-copies-20261222-a01
set -uo pipefail
printf 'USER RULE (22 Dec): no arm that copies a published method (ELR 2610.12582) unchanged.\n'
printf 'PART 1: cancel the not-yet-started L271 (s1x_r32_elrd = ELR adaptive delta); signals no process\n'
date -u
o1=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l271_20261222
if python3 -c "import json,sys;j=json.load(open(sys.argv[1]));print('pending',len(j['pending']),'running',j['running']);sys.exit(0 if not j['running'] else 3)" "$o1/run/jobs.json"; then
  test -d "$o1/src" && mv "$o1/src" "$o1/src.cancelled_20261222" && printf 'L271 cancelled on 22 Dec (identical to ELR adaptive delta; user rule: no unchanged copies of published methods)\n' > "$o1/CANCELLED.txt"
  ls -la "$o1"
else
  echo NOT_CANCELLED_A_JOB_ALREADY_RUNS
fi
printf 'PART 2: stop exactly the two L269b fits s4/s5 s1x_q50_bud (ELR-style budget conditioning on the 50%% one-loop tilt)\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
CUDA_VISIBLE_DEVICES= "$PY" -I - <<'PYEOF'
import json, os, signal, sys, time
from pathlib import Path
sys.path.insert(0, '/mnt/local/_outputs/deep-llms_th2/dot_pool_20261221/src')
from scripts.gpu_process import pidfd_open, pidfd_send_signal  # syscall fallback: the node python lacks the wrappers
root = Path('/mnt/local/_outputs/deep-llms_th2')
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
targets = [('dot_wbpa_l269b_20261222', 4, 's1x_q50_bud'), ('dot_wbpa_l269b_20261222', 5, 's1x_q50_bud')]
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
print('PLAN', [(t[0][9:14], t[1], t[2], pid) for t, pid in plan], flush=True)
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
sleep 100
"$PY" /mnt/local/_outputs/deep-llms_th2/dot_pool_20261221/src/scripts/node_gpu_pool.py status --pool /mnt/local/_outputs/deep-llms_th2/dot_pool_20261221/state | grep -E '"frozen"|"failures"|"[0-7]": "dot' | cut -c1-170
tail -n 25 /mnt/local/_outputs/deep-llms_th2/dot_pool_20261221/daemon.log | cut -c1-200
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
