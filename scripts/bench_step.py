"""Training-step speed of registered arms on one GPU (user, 29 Nov: make DOT as fast as Huginn).

Each arm is built as the trainer builds it (scripts/loop_screen_study.build: fused attention when the spec asks for it,
its own optimizer). Every step runs at the same fixed depth (n no-grad + k grad recurrences), so arms are compared at
equal nominal work. bf16 autocast, batch 32 x 512, as in training. Arms are interleaved round-robin, so a GPU shared
with other jobs slows every arm about equally.

  python scripts/bench_step.py --arms dotpair_rand_inj_lin_si_coda_we_lr14_4x huginn_r3_lr28_4x --steps 1 3
  python scripts/bench_step.py --arms dotpair_rand_inj_lin_si_coda_we_lr14_4x --profile   # top CUDA ops
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def setup(arm, seed=0):
    import scripts.loop_screen_study as loop
    from efficient_llm.warm_order.loop_screen import config_for, native_path
    config = config_for(arm)
    model = loop.build(config, arm, 'cuda', seed)
    opt = loop.make_optimizer(model, arm)
    x = torch.randint(0, config.vocab, (loop.BATCH, config.length), device='cuda',
                      generator=torch.Generator(device='cuda').manual_seed(seed))
    return model, opt, x, native_path(arm)


def step(model, opt, x, path, n, k, sampled=None, total=None):
    """One training update as the fit does it (follow-up review 1, 15 Dec): the objective (the sampled training depth,
    or a fixed (n, k)) with every router auxiliary loss added once, backward, the MoE empty-expert release, clipping,
    the optimizer step; the auxiliary queues are empty afterwards."""
    model.train()
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        if sampled is not None:  # the trainer's own objective at training step `sampled` (its sampled depth)
            import scripts.loop_screen_study as loop
            loss = loop.train_objective(model, x, path, sampled, total)
        else:
            model.train_steps = (n, k)
            loss = model.token_losses(x, path).mean()
            for m in (model._aux_mods() if hasattr(model, '_aux_mods') else ()):
                for t in m.pop_aux():
                    loss = loss + t
    loss.backward()
    for m in model.modules():
        if hasattr(m, 'release_empty_experts'):
            m.release_empty_experts()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    model.train_steps = None
    left = [m for m in (model._aux_mods() if hasattr(model, '_aux_mods') else ()) if getattr(m, 'aux', None)]
    if left:
        raise RuntimeError('router auxiliary losses left after the update')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arms', nargs='+', required=True)
    p.add_argument('--steps', nargs=2, type=int, default=(1, 3), metavar=('N_NO_GRAD', 'K_GRAD'))
    p.add_argument('--iters', type=int, default=20)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--sampled', type=int, default=None, metavar='FIRST_STEP',
                   help='use the training objective with the sampled depth of steps FIRST_STEP.. (same steps for every arm)')
    a = p.parse_args()
    from efficient_llm.warm_order.adaptation_runtime import training_runtime
    from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
    n, k = a.steps
    from efficient_llm.warm_order.loop_screen import STEPS
    with training_runtime('cuda', fast_attention=True), anchor_runtime('cuda'):
        built = {arm: setup(arm) for arm in a.arms}
        for arm, b in built.items():
            for w in range(a.warmup):  # the selected mode (sampled: the steps before the measured ones)
                step(*b, n, k, None if a.sampled is None else max(a.sampled - a.warmup + w, 0), STEPS[arm])
        torch.cuda.synchronize()
        if a.profile:
            from torch.profiler import ProfilerActivity, profile
            for arm, b in built.items():
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    for i in range(3):
                        step(*b, n, k, None if a.sampled is None else a.sampled + i, STEPS[arm])
                    torch.cuda.synchronize()
                print(f'== {arm} (3 steps, n={n} k={k})')
                print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=25, max_name_column_width=60))
            return
        times = {arm: [] for arm in a.arms}
        for i in range(a.iters):
            for arm, b in built.items():
                torch.cuda.synchronize()
                t = time.perf_counter()
                step(*b, n, k, None if a.sampled is None else a.sampled + i, STEPS[arm])
                torch.cuda.synchronize()
                times[arm].append(time.perf_counter() - t)
        ref = statistics.median(times[a.arms[-1]]), sum(times[a.arms[-1]])
        for arm in a.arms:
            med, tot = statistics.median(times[arm]), sum(times[arm])
            print(f'{arm:52s} median {1e3*med:7.1f} ms/step ({med/ref[0]:4.2f}x)  total {tot:6.1f} s ({tot/ref[1]:4.2f}x of {a.arms[-1]})')


if __name__ == '__main__':
    main()
