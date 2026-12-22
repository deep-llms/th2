#1 +240+a
#th2-wbpa-dot-stop-offgoal-20261222-a02
set -uo pipefail
printf 'USER-AUTHORISED STOP, retry a02 (a01 failed before signalling: no pidfd wrapper in the node python): exactly seven pool fits -\n'
printf '  L263 s4/s5 tr_r32b8_p1q75_eqt, L263 s6 tr_r32b8_p1q25_eqt, L263 s6 tr_r32b8_p1q50_eqt, L265 s4 tr_r32b8_loguni_eqt, L264 s4/s5 tr_r32b8_pk50_eqt.\n'
printf '  L265 s5 was cancelled by a01 (source copy moved aside). Nothing else is touched.\n'
date -u
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
CUDA_VISIBLE_DEVICES= "$PY" -I - <<'PYEOF'
import json, os, signal, sys, time
from pathlib import Path
sys.path.insert(0, '/mnt/local/_outputs/deep-llms_th2/dot_pool_20261221/src')
from scripts.gpu_process import pidfd_open, pidfd_send_signal  # syscall fallback: the node python lacks the wrappers
root = Path('/mnt/local/_outputs/deep-llms_th2')
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
targets = [('dot_wbpa_l263_20261222', 4, 'tr_r32b8_p1q75_eqt'), ('dot_wbpa_l263_20261222', 5, 'tr_r32b8_p1q75_eqt'),
           ('dot_wbpa_l263_20261222', 6, 'tr_r32b8_p1q25_eqt'), ('dot_wbpa_l263_20261222', 6, 'tr_r32b8_p1q50_eqt'),
           ('dot_wbpa_l265_20261222', 4, 'tr_r32b8_loguni_eqt'), ('dot_wbpa_l264_20261222', 4, 'tr_r32b8_pk50_eqt'),
           ('dot_wbpa_l264_20261222', 5, 'tr_r32b8_pk50_eqt')]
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
