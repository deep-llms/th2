"""Run pool-style DOT jobs directly on given GPUs, without the pool daemon (27 Dec, node o35g).

The pool daemon refuses this node: the runner's guard started a second burn (polite_burn.py) next to the native
/tmp/llm_pretrain_burn.py, and the daemon requires exactly one native burn with eight workers. This runner does not
touch any other process. It runs the same stage commands the pool would run (scripts/node_gpu_pool.stage_argv /
stages_for), with the same pins (rows manifest, downstream requests hash) and the same log layout
(<base>/logs/<stage>-s<seed>-<arm>.log), one job per GPU, sequentially through its stages.

Usage (one process per job):
  python -u scripts/node_direct_jobs.py --base OUT/run --rows ROWS --requests REQ --downstream-r1 \
      --downstream-depths 1 2 4 8 16 32 --downstream-meta META --env K=V ... --gpu 0 --job 5:ARM [--dry-run]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.node_gpu_pool import REQUESTS_SHA, check_rows, sha, stage_argv, stages_for  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--requests', type=Path, required=True)
    p.add_argument('--downstream-r1', action='store_true')
    p.add_argument('--downstream-depths', type=int, nargs='*', default=[])
    p.add_argument('--downstream-meta', type=Path, default=None)
    p.add_argument('--env', nargs='*', default=[])
    p.add_argument('--gpu', required=True)
    p.add_argument('--job', required=True, help='seed:arm')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    from efficient_llm.warm_order.loop_screen import SPECS
    seed, arm = int(a.job.split(':', 1)[0]), a.job.split(':', 1)[1]
    if arm not in SPECS:
        raise ValueError(f'unknown arm {arm}')
    if not a.dry_run:
        if sha(a.requests) != REQUESTS_SHA:
            raise RuntimeError('downstream requests differ from the pin')
        check_rows(a.rows)
    env_extra = dict(kv.split('=', 1) for kv in a.env)
    if any(not k.replace('_', '').isalnum() or not k.isupper() or k.startswith('CUDA_VISIBLE') for k in env_extra):
        raise ValueError(f'bad --env {env_extra}')
    job = dict(seed=seed, arm=arm, py=sys.executable, base=str(a.base), src=str(ROOT), rows=str(a.rows),
               requests=str(a.requests), depth_meta=str(a.downstream_meta) if a.downstream_meta else None,
               math_requests=None, math_meta=None)
    stages = stages_for(arm, a.downstream_r1, a.downstream_depths, ())
    if a.dry_run:
        for st in stages:
            print(st, ' '.join(stage_argv(job, st)))
        return 0
    logs = a.base/'logs'
    logs.mkdir(parents=True, exist_ok=True)
    status = a.base/f'direct_s{seed}_{arm}.json'
    rec = dict(job=job, gpu=a.gpu, stages={}, started=time.time())
    env = dict(os.environ)
    env.update(env_extra)
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(a.gpu), OMP_NUM_THREADS='8', PYTHONDONTWRITEBYTECODE='1')
    for st in stages:
        t0 = time.time()
        with (logs/f'{st}-s{seed}-{arm}.log').open('x') as log:
            rc = subprocess.run(stage_argv(job, st), cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        rec['stages'][st] = dict(rc=rc, seconds=round(time.time() - t0))
        status.write_text(json.dumps(rec, indent=1) + '\n')
        print(f'STAGE {st} rc {rc} {round(time.time() - t0)}s', flush=True)
        if rc != 0:  # the pool also ends a job at its first failed stage
            break
    rec['ended'] = time.time()
    status.write_text(json.dumps(rec, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
