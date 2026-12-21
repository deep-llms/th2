"""Shared GPU pool for the B200 (user, 21 Dec 2026: "every free GPU takes the next job from one queue shared by all
batches; safe: the previous job fully finished, the GPU empty, no effect on other jobs").

One daemon owns the node's eight GPUs; batches only submit jobs to it.

  daemon  python scripts/node_gpu_pool.py daemon --pool <new dir> --inspection <receipt> --inspection-sha256 <sha>
              [--adopt <run base of a running node_dot_queue batch> ...] [--linger 1800]
  submit  (from the batch's own source copy) python scripts/node_gpu_pool.py submit --pool <dir> --base <new run dir>
              --rows .. --requests .. --log <file> --jobs 4:arm 5:arm ... [--downstream-r1] [--downstream-depths 1 2 ..]
              [--downstream-meta ..] [--math-requests .. --math-meta .. --math-depths ..] [--env K=V ..]
  status  python scripts/node_gpu_pool.py status --pool <dir>      (read-only)

Rules (each one is enforced in code below):
 1. One daemon per pool directory (exclusive flock); a batch can only be submitted to a live daemon.
 2. Start, fresh node (native burn on all eight GPUs): exactly the node_dot_queue handoff (receipt identity,
    exclusive guard marker, only the verified burn workers stopped by pidfd, all eight GPUs verified free).
    Start, adopt mode (a node_dot_queue batch is still running and holds the guard marker): nothing is stopped or
    signalled. The daemon uses only GPUs that batch has released for good (its fresh jobs.json has no pending job and
    does not list that GPU as running). It holds a tmux session under the name that batch would use to restore the
    native burn, so that batch's own end-of-run restore refuses (before launching anything) while the pool still has
    work; when that batch is terminal, the daemon takes over its guard marker (atomic rewrite, the marker never
    disappears) and later restores the burn itself.
 3. A GPU gets a new job only when no pool stage runs on it, every process of the previous stage's process group has
    exited, nvidia-smi shows no compute process on it and < 1 GiB used, and that has held for `settle` seconds
    (two polls at least). Between the stages of one job the same checks run (without the settle).
 4. One job = fit, then its downstream / math stages, all on the same GPU (as node_dot_queue). Every stage gets
    CUDA_VISIBLE_DEVICES=<that GPU's UUID> (never an index), its own session, cwd = the batch's source copy.
 5. The daemon never signals a process it did not start, except the verified native burn workers in fresh mode.
    A failing poll never kills jobs: after repeated failures the daemon only stops starting new ones. Only an
    explicit SIGTERM / SIGINT stops its own descendants (clean_owned_children), as node_dot_queue does.
 6. If a pool process shows up on a GPU other than its own, or a foreign process appears, nothing is killed: the
    daemon freezes new starts (mapping error) or skips that GPU (foreign).
 7. Queue empty, nothing running, no adopted batch still active, for `linger` seconds: the native burn is restored
    and verified twice (restore_native), then the guard marker is released. On any doubt the marker stays.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from efficient_llm.warm_order.data import sha  # noqa: E402
from scripts.node_dot_queue import GPUS, GUARD, arm_python, check_ownership, check_rows, looped_r1, native_of, \
    native_session, write_json  # noqa: E402

REQUESTS_SHA = '6282100c39545c6d14b219a4a6538e4ecf13b94a12b97c19c68c18c61a450091'
FREE_MIB = 1024
START_FAILED = -999
STALE_S = 180
HANDOFF_SETTLE = 30  # let a guard pass / a just-ended process settle before a handoff step


def now_hms():
    return time.strftime('%H:%M:%S')


def stages_for(arm, downstream_r1=False, depths=(), math_depths=()):
    out = ['fit', 'downstream'] + (['downstream_r1'] if downstream_r1 and looped_r1(arm) else []) + \
        [f'downstream_r{int(k)}' for k in depths] + [f'math_r{int(k)}' for k in math_depths]
    return list(dict.fromkeys(out))  # each stage once (node_dot_queue would collide on a repeated log name)


def stage_argv(job, stage):
    """The same commands node_dot_queue.run_jobs starts, relative to the batch's source copy."""
    py, base, seed, arm = job['py'], job['base'], str(job['seed']), job['arm']
    if stage == 'fit':
        return [py, '-u', 'scripts/local_screen.py', 'run', '--rows', job['rows'], '--base', base, '--seed', seed,
                '--arm', arm]
    if stage.startswith('math_r'):
        return [py, '-u', 'scripts/math_suite.py', 'node-score', '--base', base, '--seed', seed, '--arm', arm,
                '--requests', job['math_requests'], '--meta', job['math_meta'], '--steps', stage[len('math_r'):]]
    if stage.startswith('downstream_r') and job.get('depth_meta'):
        return [py, '-u', 'scripts/node_depth_items.py', 'node-score', '--base', base, '--seed', seed, '--arm', arm,
                '--requests', job['requests'], '--meta', job['depth_meta'], '--steps', stage[len('downstream_r'):]]
    return [py, '-u', 'scripts/local_downstream.py', 'score', '--base', base, '--seed', seed, '--arm', arm,
            '--requests', job['requests']] + (['--steps', stage[len('downstream_r'):]]
                                              if stage.startswith('downstream_r') else [])


def proc_table():
    out = {}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            f = (p/'stat').read_text().rsplit(')', 1)[1].split()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        out[int(p.name)] = dict(state=f[0], ppid=int(f[1]), pgrp=int(f[2]))
    return out


def group_live(pgid, table):
    """Live (non-zombie) processes of one stage's process group."""
    return sorted(pid for pid, r in table.items() if r['pgrp'] == pgid and r['state'] not in ('Z', 'X'))


def reap_orphan_zombies(table, own):
    """As a subreaper the daemon adopts orphans of its stages; reap only those (never os.waitpid(-1), which would steal
    the exit status of a running stage's Popen)."""
    me = os.getpid()
    for pid, r in table.items():
        if r['ppid'] == me and r['state'] == 'Z' and pid not in own:
            try:
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pass


def tmux_hold(name):
    if subprocess.run(['tmux', 'has-session', '-t', name], capture_output=True).returncode == 0:
        raise RuntimeError(f'tmux session {name} already exists')
    subprocess.run(['tmux', 'new-session', '-d', '-s', name, 'exec sleep 2147483647'], check=True)


def tmux_release(name):
    subprocess.run(['tmux', 'kill-session', '-t', name], capture_output=True)


def lock_path(pool):
    return Path(pool)/'daemon.lock'


def daemon_alive(pool):
    try:
        fd = os.open(lock_path(pool), os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


class Pool:
    def __init__(self, pool, gpus=GPUS, legacy=(), snapshot=None, clock=time.time, sleep=time.sleep, poll=20, settle=40,
                 linger=1800, guard=GUARD, argv=stage_argv, hold=tmux_hold, release=tmux_release, restore=None,
                 min_free_disk=100 * 1024**3, max_failures=15, out=print):
        self.pool = Path(pool)
        for d in ('inbox', 'accepted', 'rejected'):
            (self.pool/d).mkdir(parents=True, exist_ok=True)
        self.gpus = list(gpus)
        self.legacy = {Path(b): dict(state='active', held=None) for b in legacy}
        self.snapshot, self.clock, self.sleep, self.poll, self.settle, self.linger = \
            snapshot, clock, sleep, poll, settle, linger
        self.guard, self.argv, self.hold, self.release, self.restore = guard, argv, hold, release, restore
        self.min_free_disk, self.max_failures, self.out = min_free_disk, max_failures, out
        self.queue, self.batches, self.running, self.free_since = [], {}, {}, {}
        self.marker = None  # our guard-marker text once we hold the marker
        self.frozen = None
        self.idle_since = None
        self.failures = 0
        self.uuid = {}
        self.notes = {}

    # ---------------------------------------------------------------- logging / state
    def say(self, text, batch=None):
        line = f'{now_hms()} {text}'
        self.out(line, flush=True) if self.out is print else self.out(line)
        if batch is not None:
            with open(self.batches[batch]['log'], 'a') as f:
                print(line, file=f)

    def write_state(self, snap=None):
        for name, b in self.batches.items():
            running = {str(g): f"{r['job']['key']} {r['stage']}" for g, r in self.running.items()
                       if r['job']['batch'] == name}
            pending = [j['key'] for j in self.queue if j['batch'] == name]
            write_json(Path(b['base'])/'jobs.json', dict(results=b['results'], pending=pending, running=running,
                                                         pool=str(self.pool)))
            if not running and not pending and not b['terminal']:
                ok = all(r.get('fit') == 0 and r.get('downstream') == 0 for r in b['results'].values()) and \
                    len(b['results']) == b['n']
                write_json(Path(b['base'])/'terminal.json', dict(success=ok, results=b['results'], pool=str(self.pool),
                                                                 native_restored=None, utc=self.clock()))
                b['terminal'] = True
                self.say(f'BATCH_TERMINAL {name} success={ok}', batch=name)
        write_json(self.pool/'status.json', dict(
            utc=self.clock(), frozen=self.frozen, marker_held=self.marker is not None, failures=self.failures,
            legacy={str(k): v['state'] for k, v in self.legacy.items()}, queue=[f"{j['batch']}:{j['key']}"
                                                                              for j in self.queue],
            running={str(g): f"{r['job']['batch']}:{r['job']['key']} {r['stage']}" for g, r in self.running.items()},
            notes=self.notes,
            gpus=None if snap is None else {str(g['index']): dict(pids=g['pids'], mib=g['memory_used_mib'])
                                            for g in snap}))

    # ---------------------------------------------------------------- inbox
    def ingest(self):
        for f in sorted((self.pool/'inbox').glob('*.json')):
            spec = json.loads(f.read_text())
            name = spec['name']
            keys = [j['key'] for j in spec['jobs']]
            clash = name in self.batches or any(spec['base'] == b['base'] for b in self.batches.values()) or \
                len(set(keys)) != len(keys)
            os.replace(f, self.pool/('rejected' if clash else 'accepted')/f.name)
            if clash:
                self.say(f'REJECTED {f.name} (duplicate batch, base or job)')
                continue
            self.batches[name] = dict(base=spec['base'], log=spec['log'], results={}, n=len(keys), terminal=False)
            for j in spec['jobs']:
                self.queue.append(dict(j, batch=name))
            self.say(f'ACCEPTED {name}: {len(keys)} jobs', batch=name)

    # ---------------------------------------------------------------- legacy (adopted node_dot_queue batches)
    def legacy_update(self):
        """-> (GPUs a legacy batch may still use, blocked). blocked: a legacy state is unknown -> no new starts."""
        owned, blocked = set(), False
        for base, L in self.legacy.items():
            if L['state'] in ('done', 'restored'):
                continue
            if L['state'] == 'unrestored':
                self.adopt_marker(base, L)
                continue
            term = base/'terminal.json'
            if term.exists():
                t = json.loads(term.read_text())
                L['state'] = 'restored' if t.get('native_restored') else 'unrestored'
                self.say(f'LEGACY_TERMINAL {base} native_restored={t.get("native_restored")}')
                if L['state'] == 'unrestored':
                    self.adopt_marker(base, L)
                else:
                    self.frozen = self.frozen or f'legacy {base} restored the native burn; pool needs a new handoff'
                continue
            jobs = base/'jobs.json'
            if not jobs.exists() or self.clock() - jobs.stat().st_mtime > STALE_S:
                blocked = True
                self.notes['legacy'] = f'{base}: jobs.json missing or stale'
                continue
            js = json.loads(jobs.read_text())
            if js.get('pending'):
                blocked = True
                self.notes['legacy'] = f'{base}: has pending jobs'
                continue
            owned |= {int(g) for g in js.get('running', {})}
            L['state'] = 'active' if js.get('running') else 'finalizing'
        return owned, blocked

    def adopt_marker(self, base, L):
        """A terminal legacy batch that did not restore the burn leaves its guard marker; take it over atomically."""
        m = self.guard/'DISABLED'
        if not m.exists():
            self.frozen = self.frozen or f'legacy {base} terminal unrestored but no guard marker'
            return
        text = m.read_text()
        info = json.loads(text)
        if info.get('base') != str(base):
            self.frozen = self.frozen or f'guard marker belongs to {info.get("base")}, not {base}'
            return
        pid = int(info.get('owner_pid', 0))
        try:
            cmd = (Path('/proc')/str(pid)/'cmdline').read_bytes()
            if pid > 1 and b'node_dot_queue' in cmd:
                return  # its supervisor is still finishing; retry next poll
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
        ours = json.dumps(dict(owner_pid=os.getpid(), base=str(self.pool), utc=self.clock(), adopted=info))
        tmp = self.guard/'.DISABLED.pool'
        tmp.write_text(ours)
        os.replace(tmp, m)
        self.marker = ours
        L['state'] = 'done'
        if L['held']:
            self.release(L['held'])
            L['held'] = None
        self.say(f'GUARD_MARKER_ADOPTED from {base}')

    # ---------------------------------------------------------------- stages
    def start(self, gpu, job, stage, left):
        env = dict(os.environ)
        env.update(job.get('env', {}))
        env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=self.uuid[gpu], OMP_NUM_THREADS='8',
                   PYTHONDONTWRITEBYTECODE='1')
        try:
            logs = Path(job['base'])/'logs'
            logs.mkdir(parents=True, exist_ok=True)
            with (logs/f"{stage}-s{job['seed']}-{job['arm']}.log").open('x') as log:
                proc = subprocess.Popen(self.argv(job, stage), cwd=job['src'], env=env, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
        except Exception as error:  # recorded as a failed stage; the job ends here, nothing is lost silently
            self.batches[job['batch']]['results'].setdefault(job['key'], {})[stage] = START_FAILED
            self.say(f"START_FAILED {stage} {gpu} {job['key']} {error!r}"[:400], batch=job['batch'])
            return
        self.running[gpu] = dict(job=job, stage=stage, left=left, proc=proc, rc=None, t=self.clock())
        self.say(f"START {stage} {gpu} {job['key']}", batch=job['batch'])

    def gpu_empty(self, g):
        return not g['pids'] and g['memory_used_mib'] < FREE_MIB

    def advance(self, gpu, g, table):
        r = self.running[gpu]
        if r['rc'] is None:
            rc = r['proc'].poll()
            if rc is None:
                return
            r['rc'] = rc
            job = r['job']
            self.batches[job['batch']]['results'].setdefault(job['key'], {})[r['stage']] = rc
            self.say(f"END {r['stage']} {job['key']} rc {rc}", batch=job['batch'])
        live = group_live(r['proc'].pid, table)
        if live or not self.gpu_empty(g):
            self.notes[f'gpu{gpu}'] = f'waiting: group {live} pids {g["pids"]} mib {g["memory_used_mib"]}'
            return
        self.notes.pop(f'gpu{gpu}', None)
        job, left = r['job'], r['left']
        del self.running[gpu]
        self.free_since.pop(gpu, None)
        if left and not (r['stage'] == 'fit' and r['rc'] != 0):
            self.start(gpu, job, left[0], left[1:])

    def check_mapping(self, snap, table):
        """Every pool process must sit on its own GPU; foreign processes are only reported."""
        ours = {}
        for gpu, r in self.running.items():
            for pid in group_live(r['proc'].pid, table):
                ours[pid] = gpu
        for g in snap:
            for pid in g['pids']:
                if pid in ours and ours[pid] != g['index']:
                    self.frozen = self.frozen or f'pool pid {pid} of GPU {ours[pid]} found on GPU {g["index"]}'
                elif pid not in ours and g['index'] in self.running:
                    self.notes[f'foreign{g["index"]}'] = f'foreign pid {pid} next to a pool job'

    def disk_ok(self, job):
        import shutil
        return shutil.disk_usage(Path(job['base']).parent).free >= self.min_free_disk

    # ---------------------------------------------------------------- main loop
    def step(self):
        self.ingest()
        snap = self.snapshot(self.gpus)
        self.uuid = {g['index']: g['uuid'] for g in snap}
        by = {g['index']: g for g in snap}
        table = proc_table()
        reap_orphan_zombies(table, {r['proc'].pid for r in self.running.values()})
        owned, blocked = self.legacy_update()
        self.check_mapping(snap, table)
        for gpu in list(self.running):
            self.advance(gpu, by[gpu], table)
        t = self.clock()
        for gpu in self.gpus:
            if gpu in self.running:
                continue
            if self.frozen or blocked or gpu in owned or not self.gpu_empty(by[gpu]):
                self.free_since.pop(gpu, None)
                continue
            first = self.free_since.setdefault(gpu, t)
            if self.queue and t - first >= self.settle:
                job = self.queue[0]
                if not self.disk_ok(job):
                    self.notes['disk'] = 'free disk below the limit; holding'
                    continue
                self.notes.pop('disk', None)
                self.queue.pop(0)
                self.start(gpu, job, job['stages'][0], job['stages'][1:])
        self.write_state(snap)
        busy = self.running or self.queue or any(L['state'] not in ('done', 'restored') for L in self.legacy.values())
        self.idle_since = None if busy else (self.idle_since or t)

    def run(self):
        while True:
            try:
                self.step()
                self.failures = 0
            except Exception:
                self.failures += 1
                self.say('POLL_FAILED ' + traceback.format_exc().replace('\n', ' | ')[-600:])
                if self.failures >= self.max_failures:
                    self.frozen = self.frozen or 'repeated poll failures'
            if self.frozen and not self.running:
                return 'frozen'
            if self.idle_since is not None and self.clock() - self.idle_since >= self.linger:
                return 'idle'
            self.sleep(self.poll)


# -------------------------------------------------------------------- node entry points
def daemon(a):
    from scripts.gpu_process import inspect, ownership, process
    from scripts.gpu_status import require_free, snapshot
    from scripts.node_dot_queue import restore_native
    from scripts.train_then_burn import APPROVED_BURNS, GUARD_HASH, approved_launcher, clean_owned_children, \
        enable_subreaper, stop_burns
    pool = a.pool
    pool.mkdir(parents=True, exist_ok=False)
    lock = os.open(lock_path(pool), os.O_RDWR | os.O_CREAT)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if sha(a.inspection) != a.inspection_sha256:
        raise RuntimeError('inspection receipt mismatch')
    receipt = json.loads(a.inspection.read_text())
    if socket.gethostname() != receipt['host']:
        raise RuntimeError('node changed since inspection')
    native = native_of(receipt)
    if APPROVED_BURNS.get(native[0]) != native[1]:
        raise RuntimeError(f'native burn {native} is not a reviewed script/hash')
    if not ((GUARD/'gpu_guard.sh').is_file() and sha(GUARD/'gpu_guard.sh') == GUARD_HASH):
        raise RuntimeError('guard script missing or differs from the reviewed version')
    session = f'{pool.parent.name}_{pool.name}_native'.replace('.', '_')
    P = Pool(pool, legacy=a.adopt, snapshot=snapshot, poll=a.poll, settle=a.settle, linger=a.linger, guard=GUARD,
             argv=stage_argv, hold=tmux_hold, release=tmux_release)
    write_json(pool/'admission.json', dict(native=native, inspection=str(a.inspection), adopt=[str(b) for b in a.adopt],
                                           pid=os.getpid(), utc=time.time()))
    enable_subreaper()

    def interrupt(*_):
        raise KeyboardInterrupt('pool interrupted')
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    reason, restored = None, False
    try:
        if a.adopt:
            for base, L in P.legacy.items():
                if (base/'terminal.json').exists():
                    raise RuntimeError(f'{base} is already terminal; adopt only a running batch')
                js = json.loads((base/'jobs.json').read_text())
                if js.get('pending'):
                    raise RuntimeError(f'{base} still has pending jobs; it could start one on any free GPU')
                marker = json.loads((GUARD/'DISABLED').read_text())
                if marker.get('base') != str(base):
                    raise RuntimeError('the guard marker does not belong to the adopted batch')
                P.hold(native_session(base))  # that batch's own restore now refuses before launching anything
                L['held'] = native_session(base)  # set only once created: never release a session we did not make
                P.say(f'ADOPTED {base}: holding tmux {L["held"]}')
        else:  # fresh node: the node_dot_queue handoff
            text = json.dumps(dict(owner_pid=os.getpid(), base=str(pool), utc=time.time()))
            with (GUARD/'DISABLED').open('x') as f:
                f.write(text)
            P.marker = text
            time.sleep(HANDOFF_SETTLE)
            before = check_ownership(receipt, inspect, process, ownership, approved_launcher, native)
            write_json(pool/'before-reclaim.json', before)
            stop_burns(pool, {native[0]: native[1]})
        reason = P.run()
    except BaseException as failure:
        write_json(pool/'failure.json', dict(reason=repr(failure), utc=time.time()))
        traceback.print_exc()
        reason = reason or 'failure'
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            clean_owned_children()  # only the pool's own descendants (none left on a normal end)
            for L in P.legacy.values():
                if L['held']:
                    P.release(L['held'])  # a still-running adopted batch restores the burn itself
                    L['held'] = None
            active = any(L['state'] not in ('done', 'restored') for L in P.legacy.values())
            if P.marker is not None and not active:
                time.sleep(HANDOFF_SETTLE)
                restore_native(pool, native, session, inspect, process, approved_launcher, require_free)
                restored = True
        except BaseException as failure:
            write_json(pool/'handoff-failure.json', dict(reason=repr(failure), utc=time.time()))
            traceback.print_exc()
        if P.marker is not None and restored and (GUARD/'DISABLED').read_text() == P.marker:
            (GUARD/'DISABLED').unlink()
        write_json(pool/'terminal.json', dict(reason=reason, native_restored=restored, utc=time.time(),
                                              marker_released=restored))
        print('POOL_TERMINAL', json.dumps(dict(reason=reason, native_restored=restored)), flush=True)
    return 0


def submit(a):
    """Run from the batch's own source copy (its SPECS / pins are the ones checked)."""
    from efficient_llm.warm_order.loop_screen import SPECS
    if not daemon_alive(a.pool):
        raise RuntimeError(f'no live pool daemon at {a.pool}')
    jobs = [(int(j.split(':', 1)[0]), j.split(':', 1)[1]) for j in a.jobs]
    if any(arm not in SPECS for _, arm in jobs) or len(set(jobs)) != len(jobs):
        raise ValueError('unknown or duplicate job')
    kind_python = dict(kv.split('=', 1) for kv in a.kind_python)
    if set(kind_python) - {'ouro_official', 'mor_official'} or \
            any(not (Path(v).is_file() and os.access(v, os.X_OK)) for v in kind_python.values()):
        raise ValueError(f'bad --kind-python {kind_python}')
    needed = {SPECS[arm].get('full', {}).get('kind') for _, arm in jobs} & {'ouro_official', 'mor_official'}
    if needed - set(kind_python):
        raise ValueError(f'no interpreter for {sorted(needed - set(kind_python))}')
    if sha(a.requests) != REQUESTS_SHA:
        raise RuntimeError('downstream requests differ from the pin')
    if a.math_depths and not (a.math_requests and a.math_meta):
        raise ValueError('math depths need --math-requests and --math-meta')
    check_rows(a.rows)
    env = dict(kv.split('=', 1) for kv in a.env)
    if any(not k.replace('_', '').isalnum() or not k.isupper() or k.startswith('CUDA_VISIBLE') for k in env):
        raise ValueError(f'bad --env {env}')
    a.base.mkdir(parents=True, exist_ok=False)
    name = f'{a.base.parent.name}/{a.base.name}'
    spec = dict(name=name, base=str(a.base), log=str(a.log), jobs=[dict(
        key=f's{seed}/{arm}', seed=seed, arm=arm, py=arm_python(arm, sys.executable, kind_python), base=str(a.base),
        src=str(ROOT), rows=str(a.rows), requests=str(a.requests), env=env,
        depth_meta=str(a.downstream_meta) if a.downstream_meta else None,
        math_requests=str(a.math_requests) if a.math_requests else None,
        math_meta=str(a.math_meta) if a.math_meta else None,
        stages=stages_for(arm, a.downstream_r1, a.downstream_depths, a.math_depths)) for seed, arm in jobs])
    write_json(a.base/'admission.json', dict(spec, utc=time.time()))
    inbox = a.pool/'inbox'
    tmp = inbox/f'.{os.getpid()}.tmp'
    tmp.write_text(json.dumps(spec, indent=1) + '\n')
    os.replace(tmp, inbox/f'{time.time():.6f}-{a.base.parent.name}.json')
    print('SUBMITTED', name, len(jobs), 'jobs to', a.pool, flush=True)
    return 0


def status(a):
    s = json.loads((a.pool/'status.json').read_text())
    print(json.dumps(s, indent=1))
    print('DAEMON_ALIVE', daemon_alive(a.pool))
    return 0


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('daemon')
    d.add_argument('--pool', type=Path, required=True)
    d.add_argument('--inspection', type=Path, required=True)
    d.add_argument('--inspection-sha256', required=True)
    d.add_argument('--adopt', type=Path, nargs='*', default=[])
    d.add_argument('--poll', type=float, default=20)
    d.add_argument('--settle', type=float, default=40)
    d.add_argument('--linger', type=float, default=1800)
    s = sub.add_parser('submit')
    s.add_argument('--pool', type=Path, required=True)
    s.add_argument('--base', type=Path, required=True)
    s.add_argument('--log', type=Path, required=True)
    s.add_argument('--rows', type=Path, required=True)
    s.add_argument('--requests', type=Path, required=True)
    s.add_argument('--jobs', nargs='+', required=True)
    s.add_argument('--downstream-r1', action='store_true')
    s.add_argument('--downstream-depths', type=int, nargs='*', default=[])
    s.add_argument('--downstream-meta', type=Path)
    s.add_argument('--math-requests', type=Path)
    s.add_argument('--math-meta', type=Path)
    s.add_argument('--math-depths', type=int, nargs='*', default=[])
    s.add_argument('--kind-python', nargs='*', default=[], metavar='KIND=PYTHON')
    s.add_argument('--env', nargs='*', default=[], metavar='KEY=VALUE')
    t = sub.add_parser('status')
    t.add_argument('--pool', type=Path, required=True)
    a = p.parse_args()
    sys.exit({'daemon': daemon, 'submit': submit, 'status': status}[a.cmd](a))
