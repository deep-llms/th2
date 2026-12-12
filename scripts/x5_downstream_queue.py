"""12 Dec (user: the B200 may be reset soon - score more downstream tasks on the checkpoints we still have):
zero-shot ARC-Challenge, WinoGrande, OpenBookQA, SciQ, BoolQ (the pinned nine-task suite's other five tasks,
lm-eval 0.4.13, context 512; requests SHA pinned in scripts/local_downstream.py EXTRA_SHA['x5']) for every finished
checkpoint on this node, most important arms first, then bundled for export.

Read-only on the existing runs: each checkpoint is linked (symlink) into <out>/run/<batch>/s<seed>/<arm>/ and scored
there, so every new file lands under <out>; nothing in the original batch folders is written. Never signals a process.
Each worker GPU runs one score at a time. Scoring stops launching when the stop file exists or when --stop-when
(a batch terminal.json) reports native_restored (the native burn is back; do not compete with it).
  python -u scripts/x5_downstream_queue.py --out <dir> --requests <requests_x5.json> --gpus 0 1 ... [--per-part 60]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUTPUTS = Path('/mnt/local/_outputs/deep-llms_th2')
# The main-table arms (docs/FULL_LOOPED_METHODS_20261126.md): looped / dense DOT, GPT8/12/16, deeper dense DOT,
# Parcae, DOT-in-Parcae, Huginn, Ouro at d768, then d1536 / d2048.
MAIN = [r'^dotpair_.*_p1q50_p1c6c1_parsched_eqw2$', r'^dotpair_.*_p1q100_p1c6c1_parsched_eqw2$',
        r'^parcae_gpt(8|12|16)_lr[0-9e]+_eqt$', r'^dotpair_.*_p1q100_p1c1[04]c1_parsched_eqw2$',
        r'^parcae_off_p1c6c1_.*_eqw2$', r'^parcae_dot_p1c6c1_.*_eqw2$', r'^huginn_.*eqw3', r'^ouro_off_',
        r'_d1536_eqt$', r'_d2048_eqt$', r'^parcae_gpt8_.*_eqt2x$']
KIND_PYTHON = {'ouro_official': '/mnt/local/conda-py311/envs/ouro_env/bin/python3.11'}


def discover(skip, outputs=OUTPUTS):
    from efficient_llm.warm_order.loop_screen import SPECS
    found, unknown = {}, []
    for ckpt in outputs.glob('*/run/s[0-9]*/*/terminal.pt'):
        run = ckpt.parent
        batch, seed, arm = run.parents[2].name, int(run.parent.name[1:]), run.name
        if batch in skip or arm.startswith('qualification-') or not (run/'summary.json').is_file():
            continue
        if arm not in SPECS:
            unknown.append(f'{batch}/s{seed}/{arm}')
            continue
        if SPECS[arm].get('full', {}).get('kind') == 'mor_official':  # code review F12: MoR has no scorer hook
            continue
        key = (seed, arm)  # one copy per (seed, arm): the newest checkpoint
        if key not in found or ckpt.stat().st_mtime > found[key][1].stat().st_mtime:
            found[key] = (batch, ckpt)
    return found, unknown


def priority(arm, mtime):
    for i, pat in enumerate(MAIN):
        if re.search(pat, arm):
            return (0, i, -mtime)
    return (1 if ('_eqt' in arm or '_eqw' in arm) else 2, 0, -mtime)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--requests', type=Path, required=True)
    p.add_argument('--gpus', type=int, nargs='+', required=True)
    p.add_argument('--per-part', type=int, default=60)
    p.add_argument('--stop-when', type=Path, help='a batch terminal.json: stop launching once native_restored')
    p.add_argument('--skip-batch', nargs='*', default=[])
    p.add_argument('--outputs', type=Path, default=OUTPUTS)
    a = p.parse_args()
    from scripts.local_downstream import load_requests
    from scripts.node_dot_queue import looped_r1
    from efficient_llm.warm_order.loop_screen import SPECS
    load_requests(a.requests, 'x5')  # SHA pin
    found, unknown = discover(set(a.skip_batch) | {a.out.name, '_backup'}, a.outputs)
    jobs = []
    for (seed, arm), (batch, ckpt) in found.items():
        jobs.append((priority(arm, ckpt.stat().st_mtime), batch, seed, arm, ckpt, None))
        if looped_r1(arm):
            jobs.append((priority(arm, ckpt.stat().st_mtime), batch, seed, arm, ckpt, 1))
    jobs.sort(key=lambda j: j[0])
    (a.out/'logs').mkdir(parents=True, exist_ok=True)
    (a.out/'bundle').mkdir(exist_ok=True)
    plan = [dict(batch=b, seed=s, arm=m, steps=st, tier=pr[0]) for pr, b, s, m, _, st in jobs]
    (a.out/'plan.json').write_text(json.dumps(dict(jobs=plan, unknown_arms=unknown), indent=0) + '\n')
    print(time.strftime('%H:%M:%S'), 'PLAN', len(jobs), 'scores;', sum(j[0][0] == 0 for j in jobs), 'main-table;',
          len(unknown), 'checkpoints with arms unknown to this code', flush=True)
    pending, running, done, unbundled, part = list(jobs), {}, [], [], len(list((a.out/'bundle').glob('part*.tar.gz')))

    def out_file(batch, seed, arm, steps):
        return a.out/'run'/batch/f's{seed}'/arm/f"downstream_scores{'' if steps is None else f'_r{steps}'}_x5.json"

    def bundle(final=False):
        nonlocal part, unbundled
        while len(unbundled) >= a.per_part or (final and unbundled):
            take, unbundled = unbundled[:a.per_part], unbundled[a.per_part:]
            part += 1
            path = a.out/'bundle'/f'part{part:03d}.tar.gz'
            with tarfile.open(path, 'w:gz', dereference=True) as tar:  # summary.json is a symlink here (a01 bundles: links)
                for f in take:
                    tar.add(f, arcname=str(f.relative_to(a.out/'run')))
                    summary = f.parent/'summary.json'
                    if f.name.startswith('downstream_scores_x5') and summary.is_file():
                        tar.add(summary, arcname=str(summary.relative_to(a.out/'run')))
            print(time.strftime('%H:%M:%S'), 'BUNDLE', path.name, len(take), path.stat().st_size, flush=True)

    def stopping():
        if (a.out/'STOP').exists():
            return True
        try:
            return bool(a.stop_when and json.loads(a.stop_when.read_text()).get('native_restored'))
        except (OSError, ValueError):
            return False

    while pending or running:
        for gpu in a.gpus:
            if gpu in running:
                child, job, t0, log = running[gpu]
                if child.poll() is None:
                    continue
                log.close()
                _, batch, seed, arm, _, steps = job
                f = out_file(batch, seed, arm, steps)
                ok = child.returncode == 0 and f.is_file()
                done.append(dict(batch=batch, seed=seed, arm=arm, steps=steps, rc=child.returncode,
                                 seconds=round(time.time() - t0)))
                with (a.out/'results.jsonl').open('a') as fh:
                    fh.write(json.dumps(done[-1]) + '\n')
                print(time.strftime('%H:%M:%S'), 'DONE' if ok else 'FAILED', gpu, f's{seed}/{arm}', steps,
                      done[-1]['seconds'], flush=True)
                if ok:
                    unbundled.append(f)
                del running[gpu]
                bundle()
            if gpu in running or not pending or stopping():
                continue
            job = pending.pop(0)
            _, batch, seed, arm, ckpt, steps = job
            if out_file(batch, seed, arm, steps).is_file():
                continue
            run = a.out/'run'/batch/f's{seed}'/arm
            run.mkdir(parents=True, exist_ok=True)
            for name in ('terminal.pt', 'summary.json'):
                if not (run/name).exists():
                    (run/name).symlink_to(ckpt.parent/name)
            py = KIND_PYTHON.get(SPECS[arm].get('full', {}).get('kind'), sys.executable)
            if not os.access(py, os.X_OK):
                print(time.strftime('%H:%M:%S'), 'NO_INTERPRETER', py, f's{seed}/{arm}', flush=True)
                continue
            argv = [py, '-u', 'scripts/local_downstream.py', 'score', '--base', str(a.out/'run'/batch), '--seed', str(seed),
                    '--arm', arm, '--requests', str(a.requests), '--suite', 'x5'] + ([] if steps is None else ['--steps', str(steps)])
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
            log = (a.out/'logs'/f"s{seed}-{arm}{'' if steps is None else f'_r{steps}'}.log").open('a')
            running[gpu] = (subprocess.Popen(argv, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT),
                            job, time.time(), log)
        if stopping() and not running:
            break
        time.sleep(5)
    bundle(final=True)
    left = len(pending)
    (a.out/'complete.json').write_text(json.dumps(dict(scored=sum(d['rc'] == 0 for d in done), failed=sum(d['rc'] != 0 for d in done),
                                                       not_started=left, parts=part), indent=1) + '\n')
    print(time.strftime('%H:%M:%S'), 'X5_COMPLETE', 'not_started', left, flush=True)


if __name__ == '__main__':
    main()
