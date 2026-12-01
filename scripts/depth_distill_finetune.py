"""L102 (user, 30 Nov): train normally first, then a short KL phase, so that shallow depths reproduce the trained
model's deep prediction (the goal: the old quality at fewer recurrences, i.e. faster inference; better r = 1, 2 is a
bonus). Loads a finished run (terminal.pt) and continues it for --steps steps:
- AdamW continued from the fit's final moments (--fresh_opt for new ones), linear warm-up over --warmup steps to --peak_frac x the arm's peak LR, then linear decay
  to 0; grad clip 1; bf16 autocast; the Huginn depth sampler continued past the fit (step offset = the fit's steps),
  full backprop as the fit;
- data: a seeded reshuffle of the seed's training rows (the 4x fit used them all, so the phase repeats seen rows; the
  control sees exactly the same rows and depths);
- --lam > 0: loss = CE(p_r) + lam KL(p_teacher || p_j), the teacher a frozen copy of the loaded model at depth
  --teacher_r, the tap j uniform in [1, r]; --lam 0 is the control (the plain objective, same steps and rows).
Writes <seed dir>/<arm with _ft<tag> before _4x>, registered in SPECS as the same model, with terminal.pt,
calibration.jsonl, progress.json, scores.npz and summary.json (NLL at the native depth and r1..r32 on the measurement
rows, as fit writes), so local_downstream.py and early_exit_probe.py apply unchanged. Before training it checks that
the loaded model reproduces the source run's summary NLL.

  python scripts/depth_distill_finetune.py --run <base>/s2/dotpair_rand_inj_lin_si_coda_we_lr14_4x --tag kl --lam .5
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def schedule(step, steps, warmup, peak):
    if not 0 <= step < steps:
        raise ValueError('step outside the phase')
    return peak * (step + 1) / warmup if step < warmup else peak * (steps - step) / (steps - warmup)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True, help='a finished run dir <base>/s<seed>/<arm>')
    p.add_argument('--rows', type=Path, default=Path('/disk/thuat/dot_data_20261126/local_rows'))
    p.add_argument('--tag', required=True, choices=('kl', 'ce'))
    p.add_argument('--lam', type=float, required=True)
    p.add_argument('--steps', type=int, default=4915, help='10%% of the 4x fit')
    p.add_argument('--warmup', type=int, default=64)
    p.add_argument('--peak_frac', type=float, default=.1)
    p.add_argument('--teacher_r', type=int, default=8)
    p.add_argument('--fresh_opt', action='store_true', help='new AdamW moments instead of the fit\'s final ones')
    a = p.parse_args()
    if (a.tag == 'kl') != (a.lam > 0):
        raise ValueError('tag kl needs lam > 0 and tag ce lam = 0')
    from scripts.local_screen import load, seed_rows
    from scripts.anchor_long_study import save_state, score
    from scripts.loop_screen_study import BATCH, CALIBRATION_EVERY
    from efficient_llm.warm_order.adaptation_runtime import training_runtime
    from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
    from efficient_llm.warm_order.horizon_train import write_json
    from efficient_llm.warm_order.loop_screen import (SPECS, STEPS, block_applications, config_for, lr_at,
                                                      make_model, native_path)
    from efficient_llm.warm_order.data import sha

    arm, seed = a.run.name, int(a.run.parent.name[1:])
    new = arm.replace('_4x', f'_ft{a.tag}_4x')
    if SPECS.get(new, {}).get('ft_of') != arm:
        raise ValueError(f'{new} is not registered as a continuation of {arm}')
    if not SPECS[arm].get('dotrec', {}).get('full_backprop'):
        raise ValueError('defined for full-backprop DOT arms')
    source = json.loads((a.run/'summary.json').read_text())
    out = a.run.parent/new
    out.mkdir(exist_ok=False)
    rows, ids, manifest = load(a.rows)
    own, full, pin = seed_rows(ids, manifest['files'], seed)
    order = np.random.default_rng((20261201, seed)).permutation(full)[:a.steps * BATCH]
    if len(order) < a.steps * BATCH:
        raise ValueError('not enough rows')
    state = torch.load(a.run/'terminal.pt', map_location='cpu', weights_only=False)
    torch.manual_seed(20261201 + seed)
    model = make_model(config_for(arm), arm)
    model.load_state_dict(state['model'])
    model = model.cuda()
    path, pre, d = native_path(arm), model.c.prefix, model.c.d
    measurement, cal = ids['measurement'], ids['calibration']

    def evaluate(data):
        return score(model, rows, data, {'v': dict(path=path, skip=None)}, 'cuda')['v']

    check = float(evaluate(measurement).mean())
    if abs(check - source['nll']['native']) > 2e-4:
        raise ValueError(f'loaded model gives {check:.5f}, source summary {source["nll"]["native"]:.5f}')
    teacher = None
    if a.lam > 0:
        teacher = copy.deepcopy(model).eval()
        for q in teacher.parameters():
            q.requires_grad_(False)
        teacher.eval_mode = dict(steps=a.teacher_r)
        model.f = dict(model.f, distill=a.lam)
    peak = lr_at(STEPS[arm] // 2, STEPS[arm]) * SPECS[arm].get('lr_scale', 1.) * a.peak_frac
    opt = torch.optim.AdamW(model.parameters(), lr=peak, betas=(.9, .95), eps=1e-8, weight_decay=0)
    if not a.fresh_opt:  # continue the fit's AdamW moments (a fresh Adam re-warms abruptly after the LR hit 0)
        opt.load_state_dict(state['optimizer'])
    binding = dict(source=str(a.run), source_terminal_sha256=sha(a.run/'terminal.pt'), seed=seed, arm=new, steps=a.steps,
                   lam=a.lam, teacher_r=a.teacher_r, peak=peak, warmup=a.warmup, rows=f'perm(20261201,{seed}):{pin}',
                   fresh_opt=a.fresh_opt)
    write_json(out/'finetune.json', dict(binding, source_native=source['nll']['native'], loaded_native=check))

    def calibration(step):
        with (out/'calibration.jsonl').open('a') as f:
            print(json.dumps(dict(step=step, nll=float(evaluate(cal).mean()))), file=f)

    calibration(0)
    started, offset, depths = time.time(), STEPS[arm], []
    with training_runtime('cuda'), anchor_runtime('cuda'):
        for step in range(a.steps):
            for group in opt.param_groups:
                group['lr'] = schedule(step, a.steps, a.warmup, peak)
            model.train()
            x = rows.batch(order[step * BATCH:(step + 1) * BATCH], 'cuda')
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                if teacher is None:
                    loss = model.train_loss(x, path, offset + step, offset + a.steps)
                else:
                    n, k = model.sample_steps(offset + step)
                    r = int(n + k)
                    j = int(np.random.default_rng((20261201, step)).integers(1, r + 1))
                    with torch.no_grad():
                        th = teacher.readout_hidden(teacher.hidden(x, path))[:, pre - 1:-1].reshape(-1, d)
                    loss = model._distill_loss(x, path, r, j, teacher=(th, teacher.embed.weight))
                    depths.append((r, j))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            done = step + 1
            if done % 128 == 0:
                elapsed = time.time() - started
                write_json(out/'progress.json', dict(step=done, total=a.steps, last_batch=float(loss.detach()),
                                                     elapsed=elapsed))
            if done % CALIBRATION_EVERY == 0:
                calibration(done)
    train_seconds = time.time() - started
    save_state(out/'terminal.pt', model, opt, seed, new, a.steps, binding)
    model.f = dict(model.f, distill=None)
    values = {'native': evaluate(measurement)}
    for name, mode in model.eval_variants():
        model.eval_mode = mode
        try:
            values[name] = evaluate(measurement)
        finally:
            model.eval_mode = {}
    np.savez_compressed(out/'scores.npz', row_ids=measurement, **values)
    write_json(out/'summary.json', dict(
        binding=binding, step=a.steps, rows=len(measurement), score_sha256=sha(out/'scores.npz'),
        nll={k: float(v.mean()) for k, v in values.items()}, train_seconds=train_seconds,
        block_applications_per_token=block_applications(new), source_nll=source['nll'],
        mean_r=float(np.mean([r for r, _ in depths])) if depths else None,
        parameters=sum(q.numel() for q in model.parameters())))
    print(json.dumps({k: round(float(v.mean()), 4) for k, v in values.items()}))


if __name__ == '__main__':
    main()
