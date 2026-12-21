"""scripts/node_gpu_pool.py with fake GPUs (claim files written by fake stage processes play nvidia-smi)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import node_gpu_pool as NP  # noqa: E402

FAKE = r'''
import os, sys, time, pathlib, subprocess
claims, events, dur, child, key, stage, rc = sys.argv[1:8]
u = os.environ['CUDA_VISIBLE_DEVICES']
f = pathlib.Path(claims)/(os.environ.get('FAKE_WRONG_UUID', u) + '__' + str(os.getpid()))
f.write_text('')
with open(events, 'a') as e:
    print('begin', u, key, stage, os.getpid(), time.time(), file=e)
if float(child) > 0:  # a grandchild in the same process group that outlives the stage
    subprocess.Popen([sys.executable, '-c', """
import os, sys, time, pathlib
f = pathlib.Path(sys.argv[1])/(sys.argv[2] + '__' + str(os.getpid())); f.write_text('')
e = open(sys.argv[4], 'a'); print('begin', sys.argv[2], sys.argv[5], 'child', os.getpid(), time.time(), file=e); e.flush()
time.sleep(float(sys.argv[3]))
print('finish', sys.argv[2], sys.argv[5], 'child', os.getpid(), time.time(), file=e); e.close(); f.unlink()
""", claims, u, child, events, key])
time.sleep(float(dur))
with open(events, 'a') as e:
    print('finish', u, key, stage, os.getpid(), time.time(), file=e)
f.unlink()
sys.exit(int(rc))
'''


def fake_snapshot(claims, fail=None):
    def snap(indices):
        if fail and fail.pop(0) if fail else False:
            raise RuntimeError('nvidia-smi failed')
        live = {}
        for f in Path(claims).iterdir():
            u, pid = f.name.split('__')
            try:
                state = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
            except FileNotFoundError:
                continue
            if state not in ('Z', 'X'):
                live.setdefault(u, []).append(int(pid))
        return [dict(index=i, uuid=f'GPU-fake-{i}', pids=live.get(f'GPU-fake-{i}', []),
                     memory_used_mib=5000.0 if live.get(f'GPU-fake-{i}') else 0.0) for i in indices]
    return snap


class Env:
    def __init__(self, tmp, gpus, **kw):
        self.tmp = tmp
        self.claims = tmp/'claims'
        self.claims.mkdir()
        self.events = tmp/'events.txt'
        self.events.touch()
        self.guard = tmp/'guard'
        self.guard.mkdir()
        self.held = []
        self.released = []
        self.fail = kw.pop('fail', None)
        args = dict(gpus=gpus, snapshot=fake_snapshot(self.claims, self.fail), poll=0.05, settle=0.15, linger=0.3,
                    guard=self.guard, argv=self.argv, hold=self.held.append, release=self.released.append,
                    min_free_disk=0, out=lambda line: None)
        args.update(kw)
        self.pool = NP.Pool(tmp/'pool', **args)

    def argv(self, job, stage):
        dur, child, rc = job['fake'][stage] if stage in job['fake'] else job['fake']['*']
        return [sys.executable, '-c', FAKE, str(self.claims), str(self.events), str(dur), str(child), job['key'], stage,
                str(rc)]

    def batch(self, name, jobs, stages=('fit', 'downstream'), env=None):
        base = self.tmp/name/'run'
        base.mkdir(parents=True)
        spec = dict(name=name, base=str(base), log=str(self.tmp/name/'supervisor.log'), jobs=[
            dict(key=f's{s}/{a}', seed=s, arm=a, py=sys.executable, base=str(base), src=str(self.tmp),
                 env=dict(env or {}), stages=list(stages), fake=fake) for s, a, fake in jobs])
        (self.pool.pool/'inbox'/f'{time.time():.6f}-{name}.json').write_text(json.dumps(spec))
        time.sleep(0.002)
        return base

    def intervals(self):
        """[(uuid, key, stage, begin, finish)] for every fake process (stages and grandchildren)."""
        b, out = {}, []
        for line in self.events.read_text().splitlines():
            kind, u, key, stage, pid, t = line.split()
            if kind == 'begin':
                b[pid] = (u, key, stage, float(t))
            else:
                u, key, stage, t0 = b.pop(pid)
                out.append((u, key, stage, t0, float(t)))
        assert not b, f'unfinished fake processes {b}'
        return out


def no_overlap(iv):
    by = {}
    for u, key, stage, t0, t1 in iv:
        by.setdefault(u, []).append((t0, t1, key, stage))
    for u, xs in by.items():
        xs.sort()
        for i, (a0, a1, k0, s0) in enumerate(xs):
            for b0, b1, k1, s1 in xs[i + 1:]:
                if k0 == k1 and 'child' in (s0, s1) and min(a1, b1) > max(a0, b0) and s0 != s1 and \
                        (s0 == 'child') != (s1 == 'child') and a0 <= b0:
                    continue  # a stage and the grandchild it spawned
                assert b0 > a1, f'{u}: {k1} {s1} started at {b0} before {k0} {s0} finished at {a1}'
    return by


QUICK = {'*': (0.1, 0, 0)}


def test_two_batches_share_gpus_fifo_without_overlap(tmp_path):
    E = Env(tmp_path, [0, 1, 2])
    a = E.batch('A', [(4, 'a1', {'fit': (0.3, 0.5, 0), '*': (0.1, 0, 0)}), (4, 'a2', QUICK), (5, 'a1', QUICK)])
    b = E.batch('B', [(4, 'b1', QUICK), (5, 'b1', {'fit': (0.2, 0, 0), 'downstream': (0.1, 0.4, 0)})])
    E.batch('C', [(4, 'c1', {'fit': None}), (4, 'c2', QUICK)])  # c1 cannot even start
    assert E.pool.run() == 'idle'
    iv = E.intervals()
    by = no_overlap(iv)
    assert len(iv) == 6 * 2 + 2  # twelve stages + two grandchildren
    first = {}
    for u, key, stage, t0, t1 in iv:
        if stage == 'fit':
            first[key] = t0
    assert max(first[k] for k in ('s4/a1', 's4/a2', 's5/a1')) <= min(first[k] for k in ('s4/b1', 's5/b1')) + 1e-9
    assert max(first[k] for k in ('s4/b1', 's5/b1')) <= first['s4/c2'] + 1e-9
    # the grandchild of s4/a1's fit kept its GPU: the next stage there started only after it ended
    g = [x for x in iv if x[1] == 's4/a1' and x[2] == 'child'][0]
    nxt = [x for x in by[g[0]] if x[0] > g[3]]
    assert all(t0 > g[4] for t0, t1, k, s in nxt)
    c = json.loads((tmp_path/'C'/'run'/'terminal.json').read_text())
    assert c['results'] == {'s4/c1': {'fit': NP.START_FAILED}, 's4/c2': {'fit': 0, 'downstream': 0}} and not c['success']
    for base in (a, b):
        t = json.loads((base/'terminal.json').read_text())
        assert t['success'] and all(r == {'fit': 0, 'downstream': 0} for r in t['results'].values())
    log = (tmp_path/'A'/'supervisor.log').read_text()
    assert 'START fit' in log and 'END downstream' in log and 'BATCH_TERMINAL' in log


def test_foreign_process_gpu_is_never_used(tmp_path):
    E = Env(tmp_path, [0, 1])
    foreign = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    try:
        (E.claims/f'GPU-fake-1__{foreign.pid}').write_text('')
        E.batch('A', [(4, f'a{i}', QUICK) for i in range(3)])
        assert E.pool.run() == 'idle'
        assert {u for u, *_ in E.intervals()} == {'GPU-fake-0'}
    finally:
        foreign.kill()
        foreign.wait()


def test_fit_failure_skips_downstream_and_frees_gpu(tmp_path):
    E = Env(tmp_path, [0])
    base = E.batch('A', [(4, 'bad', {'fit': (0.05, 0, 3), '*': QUICK['*']}), (4, 'ok', QUICK)])
    assert E.pool.run() == 'idle'
    t = json.loads((base/'terminal.json').read_text())
    assert t['results'] == {'s4/bad': {'fit': 3}, 's4/ok': {'fit': 0, 'downstream': 0}} and not t['success']


def test_settle_needs_two_free_observations(tmp_path):
    E = Env(tmp_path, [0], settle=0.4)
    E.batch('A', [(4, 'a', QUICK)])
    t0 = time.time()
    E.pool.step()
    assert not E.pool.running  # first free observation only
    while not E.pool.running:
        time.sleep(0.05)
        E.pool.step()
    assert time.time() - t0 >= 0.4
    assert E.pool.run() == 'idle'


def test_poll_failure_never_touches_running_jobs(tmp_path):
    fail = [False] * 6 + [True] * 5 + [False] * 1000
    E = Env(tmp_path, [0], fail=fail)
    base = E.batch('A', [(4, 'a', {'*': (0.6, 0, 0)}), (4, 'b', QUICK)])
    assert E.pool.run() == 'idle'
    assert json.loads((base/'terminal.json').read_text())['success']
    assert E.pool.failures == 0


def test_mapping_error_freezes_new_starts(tmp_path):
    E = Env(tmp_path, [0, 1])
    E.batch('A', [(4, 'wrong', {'*': (0.4, 0, 0)})], env={'FAKE_WRONG_UUID': 'GPU-fake-1'})
    E.batch('B', [(4, f'b{i}', QUICK) for i in range(4)])
    assert E.pool.run() == 'frozen'
    assert 'found on GPU' in E.pool.frozen
    started = {key for u, key, stage, *_ in E.intervals()}
    assert len(started) < 5 and E.pool.queue  # it stopped starting new jobs


def test_duplicate_batch_is_rejected(tmp_path):
    E = Env(tmp_path, [0])
    E.batch('A', [(4, 'a', QUICK)])
    spec = json.loads(next((E.pool.pool/'inbox').glob('*.json')).read_text())
    (E.pool.pool/'inbox'/'zz-dup.json').write_text(json.dumps(spec))
    E.pool.ingest()
    assert len(E.pool.queue) == 1 and (E.pool.pool/'rejected'/'zz-dup.json').exists()


def legacy_base(tmp, running, pending=()):
    base = tmp/'legacy'/'run'
    base.mkdir(parents=True)
    NP.write_json(base/'jobs.json', dict(results={}, pending=list(pending), running=running))
    return base


def test_adopt_uses_only_released_gpus_then_takes_marker(tmp_path):
    E = Env(tmp_path, [0, 1], legacy=[])
    base = legacy_base(tmp_path, {'0': 's4/x fit'})
    dead = subprocess.Popen([sys.executable, '-c', 'pass'])
    dead.wait()
    (E.guard/'DISABLED').write_text(json.dumps(dict(owner_pid=dead.pid, base=str(base), utc=0)))
    E.pool.legacy = {base: dict(state='active', held='legacy_native')}
    leg = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    (E.claims/f'GPU-fake-0__{leg.pid}').write_text('')
    E.batch('A', [(4, f'a{i}', {'*': (0.15, 0, 0)}) for i in range(6)])
    marks = {}

    def legacy_ends():
        leg.kill()
        leg.wait()
        NP.write_json(base/'jobs.json', dict(results={}, pending=[], running={}))
        marks['released'] = time.time()
        time.sleep(0.3)
        NP.write_json(base/'terminal.json', dict(success=True, native_restored=False))
    timer = threading.Timer(1.0, legacy_ends)
    timer.start()
    try:
        assert E.pool.run() == 'idle'
    finally:
        timer.cancel()
        leg.kill()
        leg.wait()
    iv = E.intervals()
    on0 = [t0 for u, key, stage, t0, t1 in iv if u == 'GPU-fake-0']
    assert on0 and min(on0) > marks['released']  # GPU 0 only after the legacy batch released it
    marker = json.loads((E.guard/'DISABLED').read_text())
    assert marker['base'] == str(E.pool.pool) and marker['adopted']['base'] == str(base)
    assert E.pool.marker is not None and E.released == ['legacy_native']


def test_adopt_waits_for_the_legacy_supervisor_to_exit(tmp_path):
    E = Env(tmp_path, [0])
    base = legacy_base(tmp_path, {})
    alive = subprocess.Popen([sys.executable, '-c', 'import time, sys; time.sleep(30)', 'node_dot_queue'])
    try:
        (E.guard/'DISABLED').write_text(json.dumps(dict(owner_pid=alive.pid, base=str(base), utc=0)))
        E.pool.legacy = {base: dict(state='active', held=None)}
        NP.write_json(base/'terminal.json', dict(success=True, native_restored=False))
        E.pool.step()
        assert E.pool.marker is None and json.loads((E.guard/'DISABLED').read_text())['base'] == str(base)
    finally:
        alive.kill()
        alive.wait()
    E.pool.step()
    assert E.pool.marker is not None


def test_legacy_with_pending_jobs_blocks_every_start(tmp_path):
    E = Env(tmp_path, [0, 1])
    base = legacy_base(tmp_path, {'0': 's4/x fit'}, pending=['s5/x'])
    E.pool.legacy = {base: dict(state='active', held=None)}
    E.batch('A', [(4, 'a', QUICK)])
    for _ in range(8):
        E.pool.step()
        time.sleep(0.05)
    assert not E.pool.running and len(E.pool.queue) == 1


def test_stale_legacy_state_blocks_every_start(tmp_path):
    E = Env(tmp_path, [0, 1])
    base = legacy_base(tmp_path, {'0': 's4/x fit'})
    old = time.time() - NP.STALE_S - 5
    os.utime(base/'jobs.json', (old, old))
    E.pool.legacy = {base: dict(state='active', held=None)}
    E.batch('A', [(4, 'a', QUICK)])
    for _ in range(8):
        E.pool.step()
        time.sleep(0.05)
    assert not E.pool.running


def test_restored_legacy_freezes_pool(tmp_path):
    E = Env(tmp_path, [0])
    base = legacy_base(tmp_path, {})
    NP.write_json(base/'terminal.json', dict(success=True, native_restored=True))
    E.pool.legacy = {base: dict(state='active', held=None)}
    E.batch('A', [(4, 'a', QUICK)])
    assert E.pool.run() == 'frozen' and E.pool.queue


def test_stage_commands_equal_node_dot_queue(tmp_path, monkeypatch):
    from scripts import node_dot_queue as NQ
    seen = []

    class Done:
        returncode = 0

        def __init__(self, argv, **kw):
            seen.append(argv)

        def poll(self):
            return 0
    monkeypatch.setattr(NQ.subprocess, 'Popen', Done)
    for arm in ('parcae_dot_x', 'dotpair_x'):
        seen.clear()
        base = tmp_path/arm
        NQ.run_jobs([(4, arm)], base, Path('ROWS'), Path('REQ'), python='PY', poll=0, gpus=[0], downstream_r1=True,
                    downstream_depths=[2, 4], math=dict(requests='MREQ', meta='MMETA', depths=[1, 4]), depth_meta='DM')
        job = dict(py='PY', base=str(base), seed=4, arm=arm, rows='ROWS', requests='REQ', depth_meta='DM',
                   math_requests='MREQ', math_meta='MMETA')
        assert seen == [NP.stage_argv(job, s) for s in NP.stages_for(arm, True, [2, 4], [1, 4])]
    assert NP.stages_for('parcae_dot_x', True, [1, 2]) == ['fit', 'downstream', 'downstream_r1', 'downstream_r2']


def test_daemon_alive_flag(tmp_path):
    import fcntl
    assert not NP.daemon_alive(tmp_path)
    fd = os.open(NP.lock_path(tmp_path), os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert NP.daemon_alive(tmp_path)
    os.close(fd)
    assert not NP.daemon_alive(tmp_path)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))


def test_daemon_adopt_end_to_end(tmp_path, monkeypatch):
    """daemon() in adopt mode: startup checks, hold, jobs on released GPUs, marker takeover, restore, marker release."""
    import argparse
    import socket
    from scripts import gpu_status, node_dot_queue as NQ, train_then_burn as TB
    from efficient_llm.warm_order.data import sha
    E = Env(tmp_path, [0, 1])  # used for the fake GPUs and stage commands only
    burn = tmp_path/'burn.py'
    burn.write_text('pass\n')
    guard_sh = E.guard/'gpu_guard.sh'
    guard_sh.write_text('# guard\n')
    receipt = dict(host=socket.gethostname(), workers=[11], ancestor_chains={'11': [
        dict(pid=11), dict(pid=10, argv=['/usr/bin/python3', str(burn)])]}, files={str(burn): dict(sha256=sha(burn))})
    rpath = tmp_path/'inspection.json'
    rpath.write_text(json.dumps(receipt))
    base = legacy_base(tmp_path, {'0': 's4/x fit'})
    dead = subprocess.Popen([sys.executable, '-c', 'pass'])
    dead.wait()
    (E.guard/'DISABLED').write_text(json.dumps(dict(owner_pid=dead.pid, base=str(base), utc=0)))
    leg = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    (E.claims/f'GPU-fake-0__{leg.pid}').write_text('')
    calls = dict(hold=[], release=[], restore=[])
    monkeypatch.setattr(NP, 'GUARD', E.guard)
    monkeypatch.setattr(NP, 'HANDOFF_SETTLE', 0)
    monkeypatch.setattr(NP, 'stage_argv', E.argv)
    monkeypatch.setattr(NP, 'tmux_hold', calls['hold'].append)
    monkeypatch.setattr(NP, 'tmux_release', calls['release'].append)
    monkeypatch.setattr(TB, 'APPROVED_BURNS', {str(burn): sha(burn)})
    monkeypatch.setattr(TB, 'GUARD_HASH', sha(guard_sh))
    monkeypatch.setattr(TB, 'enable_subreaper', lambda: None)
    monkeypatch.setattr(TB, 'clean_owned_children', lambda: None)
    monkeypatch.setattr(gpu_status, 'snapshot', fake_snapshot(E.claims))
    monkeypatch.setattr(NQ, 'restore_native', lambda *a: calls['restore'].append(a[:3]))
    pool = tmp_path/'node_pool'
    a = argparse.Namespace(pool=pool, inspection=rpath, inspection_sha256=sha(rpath), adopt=[base], poll=0.05,
                           settle=0.15, linger=0.3)

    def feed():  # a batch arrives while the legacy batch still runs on GPU 0, then the legacy batch ends
        while not (pool/'inbox').is_dir():
            time.sleep(0.01)
        E.pool.pool = pool
        E.batch('L261s', [(4, f'a{i}', {'*': (0.15, 0, 0)}) for i in range(4)])
        time.sleep(0.8)
        leg.kill()
        leg.wait()
        NP.write_json(base/'jobs.json', dict(results={}, pending=[], running={}))
        time.sleep(0.2)
        NP.write_json(base/'terminal.json', dict(success=True, native_restored=False))
    th = threading.Thread(target=feed)
    th.start()
    try:
        assert NP.daemon(a) == 0
    finally:
        th.join()
        leg.kill()
        leg.wait()
    t = json.loads((pool/'terminal.json').read_text())
    assert t == dict(t, reason='idle', native_restored=True, marker_released=True)
    assert calls['hold'] == ['legacy_run_native'] and calls['release'] == ['legacy_run_native']
    assert len(calls['restore']) == 1 and calls['restore'][0][1] == (str(burn), sha(burn))
    assert not (E.guard/'DISABLED').exists()  # released only after the restore
    assert json.loads((tmp_path/'L261s'/'run'/'terminal.json').read_text())['success']
