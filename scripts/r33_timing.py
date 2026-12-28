"""R33: per-step training time of several arms on ONE GPU (the R30 time rule: an arm may be at most 3% slower than its
base). Builds each arm with the trainer's own build / optimizer / objective / runtimes, feeds random token batches of the
training shape (BATCH x row length; data loading is the same for every arm and is left out), runs the depth sampler of
the arm, and times optimizer steps after a warm-up. Arms are timed in alternating order over two rounds to cancel drift.

Usage: CUDA_VISIBLE_DEVICES=0 python -u scripts/r33_timing.py --arms ARM ARM ... [--steps 600] [--warm 100] --out FILE
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as a file: make the repo root importable


def time_arm(arm, steps, warm, seed=4):
    import scripts.loop_screen_study as study
    from efficient_llm.warm_order.adaptation_runtime import training_runtime
    from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
    from efficient_llm.warm_order.loop_screen import SPECS, STEPS, config_for, native_path
    study.DEVICE = 'cuda'
    config = config_for(arm)
    model = study.build(config, arm, 'cuda', seed).train()
    opt = study.make_optimizer(model, arm)
    path = native_path(arm)
    total = STEPS[arm]
    length = int(getattr(config, 'seq', 0) or getattr(config, 'length', 0) or 512)
    g = torch.Generator(device='cuda').manual_seed(1234)
    stamps = []
    with training_runtime('cuda', fast_attention=bool(SPECS[arm].get('fast_attn'))), anchor_runtime('cuda'):
        for step in range(steps):
            x = torch.randint(0, int(config.vocab), (study.BATCH, length), device='cuda', generator=g)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = study.train_objective(model, x, path, step, total)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            if step >= warm - 1:
                torch.cuda.synchronize()
                stamps.append(time.perf_counter())
    del model, opt
    torch.cuda.empty_cache()
    return (stamps[-1] - stamps[0]) / (len(stamps) - 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arms', nargs='+', required=True)
    p.add_argument('--steps', type=int, default=600)
    p.add_argument('--warm', type=int, default=100)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    res = {arm: [] for arm in a.arms}
    for rnd in range(2):
        order = a.arms if rnd == 0 else list(reversed(a.arms))
        for arm in order:
            s = time_arm(arm, a.steps, a.warm)
            res[arm].append(s)
            print(f'round {rnd} {arm}: {1000 * s:.2f} ms / step', flush=True)
    base = a.arms[0]
    mean = {arm: sum(v) / len(v) for arm, v in res.items()}
    for arm in a.arms:
        print(f'{arm}: mean {1000 * mean[arm]:.2f} ms / step, ratio to {a.arms[0][-30:]} {mean[arm] / mean[base]:.4f}', flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(steps=a.steps, warm=a.warm, per_round=res, mean=mean,
                                     ratio={arm: mean[arm] / mean[base] for arm in a.arms}), indent=1) + '\n')


if __name__ == '__main__':
    main()
