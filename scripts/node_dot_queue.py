"""L34 on the B200 pq5r (28 Nov 2026): verified native-burn handoff, one-GPU DOT / Huginn fits, downstream scores,
native burn restored.

Pattern of scripts/anchor_long_queue.supervise (used for the OHMV rounds), parametrized for a fresh node:
  1. node, GPU UUIDs and every burn worker / launcher identity must equal the read-only inspection receipt
     (pinned by SHA256), and each launcher must run the inspected native script with its inspected hash;
  2. the GPU guard (if the node has one) is disabled by an exclusive marker that only this supervisor removes;
  3. scripts.train_then_burn.stop_burns signals only those verified worker PIDs (pidfd SIGKILL, never a process
     group, never a name pattern), waits 30 s and requires all eight GPUs free;
  4. one `scripts/local_screen.py run` per job on its own GPU (the tested local trainer; rows hash-pinned), then
     `scripts/local_downstream.py score` for every finished fit;
  5. finally (also on failure): only this supervisor's own descendants are stopped, the GPUs must be free, the
     inspected native burn is relaunched in a new tmux session and its eight workers verified twice.
  python scripts/node_dot_queue.py --base <new dir> --rows <rows dir> --requests <requests.json> \
      --inspection <receipt> --inspection-sha256 <sha> --jobs 0:arm 1:arm ...
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from efficient_llm.warm_order.data import sha  # noqa: E402

GUARD = Path('/mnt/local/_gpu_guard')
GPUS = list(range(8))


def write_json(path, value):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, default=str) + '\n')
    os.replace(tmp, path)


def native_of(receipt):
    """The inspected native burn: (script path, sha256), required identical for all eight launchers."""
    scripts = set()
    for pid in receipt['workers']:
        chain = receipt['ancestor_chains'][str(pid)]
        launcher = chain[1] if len(chain) > 1 else None
        argv = [a for a in (launcher or {}).get('argv', [])[1:] if a not in ('-u', '-B')]
        if not argv or not argv[0].endswith('.py'):
            raise RuntimeError(f'worker {pid}: launcher is not a python script invocation')
        scripts.add(argv[0])
    if len(scripts) != 1:
        raise RuntimeError(f'expected one native burn script, found {sorted(scripts)}')
    script = scripts.pop()
    digest = receipt['files'].get(script, {}).get('sha256')
    if not digest or sha(script) != digest:
        raise RuntimeError('native burn script missing from the receipt or changed since inspection')
    return script, digest


def check_ownership(receipt, inspect, process, ownership, approved_launcher, native):
    """Current GPU workers must be exactly the inspected ones, with unchanged identities and approved launchers."""
    now = inspect()
    if ownership(now['gpus']) != ownership(receipt['gpus']) or len(now['workers']) != 8:
        raise RuntimeError('GPU ownership changed since inspection')
    for pid, record in receipt['processes'].items():
        if process(int(pid)) != record:
            raise RuntimeError(f'process {pid} identity changed since inspection')
    if any(not approved_launcher(process(pid)['ppid'], {native[0]: native[1]}) for pid in now['workers']):
        raise RuntimeError('a GPU worker is not owned by the inspected native burn')
    return now


def check_rows(rows):
    """The rows dir must hold exactly the local E2 pins; an E2X rows dir (L108, user 1 Dec: 8x / 16x runs) may add
    'train_ext' plus its 'extension' entry, and those must equal the pinned local E2X build."""
    got = json.loads((Path(rows)/'manifest.json').read_text())
    files = dict(got['files'])
    if 'train_ext' in files or 'extension' in got:
        e2x = json.loads((ROOT/'resources/dot_e2x_expected_20261201.json').read_text())
        if files != e2x['files'] or got.get('extension', {}).get('data_sha256') != e2x['data_sha256']:
            raise RuntimeError('E2X row pins differ from the pinned local build')
        files.pop('train_ext')
    if files != json.loads((ROOT/'docs/results/local_rows_20261126/manifest.json').read_text())['files']:
        raise RuntimeError('row pins differ from the local pins')


def arm_python(arm, python, kind_python):
    """The interpreter for one arm: an official-code baseline whose authors' code needs another transformers version
    (spec full.kind in kind_python, e.g. ouro_official -> ouro_env) runs its fit and score there; every other arm
    runs on `python`."""
    if not kind_python:
        return python
    from efficient_llm.warm_order.loop_screen import SPECS
    return kind_python.get(SPECS.get(arm, {}).get('full', {}).get('kind'), python)


def looped_r1(arm):
    """L176: the (DOT-in-)Parcae arms, whose native depth is r = 2; their extra downstream score at r = 1 (the GPT8-matched
    compute) goes to downstream_scores_r1.json. Our DotPair arms are native r = 1 already; dense arms have no depth."""
    return arm.startswith(('parcae_dot', 'parcae_off'))


def run_jobs(jobs, base, rows, requests, python=sys.executable, poll=20, gpus=None, kind_python=None, downstream_r1=False,
             downstream_depths=(), math=None, depth_meta=None):
    """jobs: [(seed, arm)], any number, queued over the GPUs. Each GPU runs one job at a time: its fit, then (on fit
    success) its downstream score on the same GPU, then the next pending job, so no GPU idles while work remains.
    kind_python: {spec kind: interpreter} for the arms that need their own environment (arm_python).
    downstream_r1 (L176, off by default): after the native downstream score of a looped (DOT-in-)Parcae arm, also score
    it at r = 1 on the same GPU (optional: not part of the batch's success condition).
    downstream_depths (L244, user 16 Dec: downstream at loops 2, 3, ...): after the native score, also score every arm at
    each listed test-time depth on the same GPU (downstream_scores_r<k>.json; optional, like downstream_r1).
    math (L244, user 16 Dec: looped models are strong at math): dict(requests, meta, depths); after those, the math suite
    (scripts/math_suite.py node-score) at each depth on the same GPU; it keeps only compact items (optional too).
    depth_meta: with it, the extra-depth 3-task scores are compacted on the node (scripts/node_depth_items.py: the items
    downstream_pairs reads, identical to the local items) and the raw JSON is not kept."""
    gpus = list(GPUS if gpus is None else gpus)
    (base/'logs').mkdir(parents=True, exist_ok=True)
    pending, results, running = list(jobs), {}, {}

    def start(gpu, seed, arm, stage):
        py = arm_python(arm, python, kind_python)
        argv = ([py, '-u', 'scripts/local_screen.py', 'run', '--rows', str(rows), '--base', str(base),
                 '--seed', str(seed), '--arm', arm] if stage == 'fit' else
                [py, '-u', 'scripts/math_suite.py', 'node-score', '--base', str(base), '--seed', str(seed), '--arm', arm,
                 '--requests', str(math['requests']), '--meta', str(math['meta']), '--steps', stage[len('math_r'):]]
                if stage.startswith('math_r') else
                [py, '-u', 'scripts/node_depth_items.py', 'node-score', '--base', str(base), '--seed', str(seed),
                 '--arm', arm, '--requests', str(requests), '--meta', str(depth_meta), '--steps', stage[len('downstream_r'):]]
                if stage.startswith('downstream_r') and depth_meta is not None else
                [py, '-u', 'scripts/local_downstream.py', 'score', '--base', str(base), '--seed', str(seed),
                 '--arm', arm, '--requests', str(requests)] +
                (['--steps', stage[len('downstream_r'):]] if stage.startswith('downstream_r') else []))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='8', PYTHONDONTWRITEBYTECODE='1')
        log = (base/'logs'/f'{stage}-s{seed}-{arm}.log').open('x')
        running[gpu] = (subprocess.Popen(argv, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT),
                        seed, arm, stage)
        log.close()
        print(time.strftime('%H:%M:%S'), 'START', stage, gpu, f's{seed}/{arm}', flush=True)

    while pending or running:
        for gpu in gpus:
            if gpu in running:
                child, seed, arm, stage = running[gpu]
                if child.poll() is None:
                    continue
                key = f's{seed}/{arm}'
                results.setdefault(key, {})[stage] = child.returncode
                print(time.strftime('%H:%M:%S'), 'END', stage, key, 'rc', child.returncode, flush=True)
                del running[gpu]
                if stage == 'fit' and child.returncode == 0:
                    start(gpu, seed, arm, 'downstream')
                    continue
                if stage.startswith(('downstream', 'math_r')):  # the optional extra stages, one after another on this GPU
                    extra = (['downstream_r1'] if downstream_r1 and looped_r1(arm) else []) + \
                        [f'downstream_r{int(k)}' for k in downstream_depths] + \
                        [f'math_r{int(k)}' for k in (math or {}).get('depths', ())]
                    later = extra[extra.index(stage) + 1:] if stage in extra else extra if stage == 'downstream' else []
                    if later:
                        start(gpu, seed, arm, later[0])
                        continue
            if gpu not in running and pending:
                seed, arm = pending.pop(0)
                start(gpu, seed, arm, 'fit')
        write_json(base/'jobs.json', dict(results=results, pending=[f's{s}/{a}' for s, a in pending],
                                          running={str(g): f's{r[1]}/{r[2]} {r[3]}' for g, r in running.items()}))
        if pending or running:
            time.sleep(poll)
    return results


def restore_native(base, native, session, inspect, process, approved_launcher, require_free):
    """Relaunch the inspected native burn exactly as inspected (system python, all eight GPUs), verify twice."""
    script, digest = native
    require_free(GPUS)
    if sha(script) != digest:
        raise RuntimeError('native script changed')
    if subprocess.run(['tmux', 'has-session', '-t', session], capture_output=True).returncode == 0:
        raise RuntimeError('native session already exists')
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    command = 'exec ' + shlex.join(['env', 'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7', 'MASTER_ADDR=127.0.0.1',
                                    f'MASTER_PORT={port}', '/usr/bin/python3', script])
    command += ' >' + shlex.quote(str(base/'native.log')) + ' 2>&1'
    subprocess.run(['tmux', 'new-session', '-d', '-s', session, command], check=True)
    subprocess.run(['tmux', 'set-option', '-w', '-t', session, 'remain-on-exit', 'on'], check=True)
    samples = []
    for _ in range(2):
        time.sleep(30)
        state = inspect()
        if len(state['workers']) != 8 or any(len(g['pids']) != 1 for g in state['gpus']):
            raise RuntimeError('native GPU mapping incomplete')
        if any(not approved_launcher(process(pid)['ppid'], {script: digest}) for pid in state['workers']):
            raise RuntimeError('native owner mismatch')
        pane = int(subprocess.check_output(['tmux', 'display-message', '-p', '-t', session, '#{pane_pid}'], text=True))
        if {process(pid)['ppid'] for pid in state['workers']} != {pane}:
            raise RuntimeError('native launcher is not the owned tmux pane')
        samples.append(state)
    write_json(base/'native-verified.json', dict(samples=samples, script=script, script_sha256=digest))


def native_session(base):
    """tmux session for the restored native burn: unique per batch (an earlier batch's restored burn keeps its own)."""
    return f'{base.parent.name}_{base.name}_native'.replace('.', '_')


def supervise(a):
    from scripts.gpu_process import inspect, ownership, process
    from scripts.gpu_status import require_free
    from scripts.train_then_burn import GUARD_HASH, approved_launcher, clean_owned_children, enable_subreaper, \
        stop_burns
    if sha(a.inspection) != a.inspection_sha256:
        raise RuntimeError('inspection receipt mismatch')
    receipt = json.loads(a.inspection.read_text())
    if socket.gethostname() != receipt['host']:
        raise RuntimeError('node changed since inspection')
    jobs = [(int(j.split(':', 1)[0]), j.split(':', 1)[1]) for j in a.jobs]
    from efficient_llm.warm_order.loop_screen import SPECS
    if any(arm not in SPECS for _, arm in jobs) or len(set(jobs)) != len(jobs):
        raise ValueError('unknown or duplicate job')
    kind_python = dict(kv.split('=', 1) for kv in a.kind_python)
    if set(kind_python) - {'ouro_official', 'mor_official'} or \
            any(not (Path(v).is_file() and os.access(v, os.X_OK)) for v in kind_python.values()):
        raise ValueError(f'bad --kind-python {kind_python}')
    needed = {SPECS[arm].get('full', {}).get('kind') for _, arm in jobs} & {'ouro_official', 'mor_official'}
    if needed - set(kind_python):  # refuse before any stop: these arms cannot run in the training env
        raise ValueError(f'no interpreter for {sorted(needed - set(kind_python))}')
    if sha(a.requests) != '6282100c39545c6d14b219a4a6538e4ecf13b94a12b97c19c68c18c61a450091':
        raise RuntimeError('downstream requests differ from the pin')
    check_rows(a.rows)
    native = native_of(receipt)
    from scripts.train_then_burn import APPROVED_BURNS
    if APPROVED_BURNS.get(native[0]) != native[1]:  # defense in depth: only a reviewed native burn is ever stopped
        raise RuntimeError(f'native burn {native} is not a reviewed script/hash')
    session = native_session(a.base)
    if subprocess.run(['tmux', 'has-session', '-t', session], capture_output=True).returncode == 0:
        raise RuntimeError(f'native session {session} already exists; refusing before any stop')
    a.base.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(a.base).free < 200 * 1024**3:
        raise RuntimeError('insufficient disk')
    write_json(a.base/'admission.json', dict(jobs=jobs, native=native, inspection_sha256=a.inspection_sha256,
                                             kind_python=kind_python, utc=time.time()))
    guard_marker = None
    if GUARD.is_dir() and (GUARD/'gpu_guard.sh').is_file():
        if sha(GUARD/'gpu_guard.sh') != GUARD_HASH:
            raise RuntimeError('guard script differs from the reviewed version')
        guard_marker = json.dumps(dict(owner_pid=os.getpid(), base=str(a.base), utc=time.time()))
        with (GUARD/'DISABLED').open('x') as f:
            f.write(guard_marker)
    enable_subreaper()

    def interrupt(*_):
        raise KeyboardInterrupt('supervisor interrupted')
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    reclaimed = success = False
    results = {}
    try:
        time.sleep(30)  # let any guard pass already in flight finish
        before = check_ownership(receipt, inspect, process, ownership, approved_launcher, native)
        write_json(a.base/'before-reclaim.json', before)
        reclaimed = True
        stop_burns(a.base, {native[0]: native[1]})
        results = run_jobs(jobs, a.base, a.rows, a.requests, kind_python=kind_python, downstream_r1=a.downstream_r1,
                           downstream_depths=a.downstream_depths,
                           math=dict(requests=a.math_requests, meta=a.math_meta, depths=a.math_depths)
                           if a.math_depths else None, depth_meta=a.downstream_meta)
        success = all(r.get('fit') == 0 and r.get('downstream') == 0 for r in results.values()) and \
            len(results) == len(jobs)
    except BaseException as failure:
        write_json(a.base/'failure.json', dict(reason=repr(failure), utc=time.time()))
        traceback.print_exc()
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        restored = False
        try:
            if reclaimed:
                clean_owned_children()
                time.sleep(30)
                restore_native(a.base, native, session, inspect, process, approved_launcher, require_free)
                restored = True
        except BaseException as failure:
            write_json(a.base/'handoff-failure.json', dict(reason=repr(failure), utc=time.time()))
            traceback.print_exc()
        if guard_marker is not None and (restored or not reclaimed):  # never re-enable the guard on uncertain ownership
            if (GUARD/'DISABLED').read_text() == guard_marker:
                (GUARD/'DISABLED').unlink()
        write_json(a.base/'terminal.json', dict(success=success, native_restored=restored, results=results,
                                                utc=time.time()))
        print('L34_TERMINAL', json.dumps(dict(success=success, native_restored=restored)), flush=True)
    return 0 if success else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--requests', type=Path, required=True)
    p.add_argument('--inspection', type=Path, required=True)
    p.add_argument('--inspection-sha256', required=True)
    p.add_argument('--jobs', nargs='+', required=True)
    p.add_argument('--downstream-r1', action='store_true', help='also score looped (DOT-in-)Parcae arms at r = 1')
    p.add_argument('--downstream-depths', type=int, nargs='*', default=[], help='also score every arm at these depths')
    p.add_argument('--downstream-meta', type=Path, help='compact the extra-depth 3-task scores on the node')
    p.add_argument('--math-requests', type=Path, help='scripts/math_suite.py requests (pinned sha in local_downstream)')
    p.add_argument('--math-meta', type=Path)
    p.add_argument('--math-depths', type=int, nargs='*', default=[])
    p.add_argument('--kind-python', nargs='*', default=[], metavar='KIND=PYTHON',
                   help='interpreter for official-code baselines, e.g. ouro_official=/mnt/local/conda-py311/envs/ouro_env/bin/python3.11')
    sys.exit(supervise(p.parse_args()))
