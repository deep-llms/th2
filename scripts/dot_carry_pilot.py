"""carry16 depth pilot (council R20, 26 Dec; user: extra loops must RAISE performance on hard tasks).

Task (efficient_llm/warm_order/dot_synth.py carry_*): 16 shuffled column triples (P_j, a_j, b_j), then query pairs
(P_q, y_q), y_q = (a_q + b_q + carry_q) mod 10; the dependency length k(q) = q - (nearest lower column whose sum != 9).
Training: k in 1..4 (at most 3 propagating columns), 8 queries per row, R uniform in r_train (a hard cap), backprop 2,
the small DOT of scripts/dot_chain_pilot.py (d256, (1, 2, 1), Muon). Test: one query per row, quads per k in 1..12 -
G / K differ in one digit of column q - k (the answer flips: counterfactual pair), G2 / K2 add a broken middle column
(the answer must not change: control). Reports per k and R: row accuracy, pair accuracy (G and K right), quad accuracy.

  python -m scripts.dot_carry_pilot --arm chain24_dot --seed 4 --r-train 2 4 --device cuda --out DIR
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import scripts.dot_chain_pilot as cp
from efficient_llm.warm_order.adaptation_runtime import measurement_runtime, training_runtime
from efficient_llm.warm_order.dot_synth import CARRY_DIGIT0, carry_batch, carry_quads, carry_spec
from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
from efficient_llm.warm_order.loop_screen import SPECS, native_path
from efficient_llm.warm_order.model import Config

TRAIN_K = (1, 2, 3, 4)
TEST_K = tuple(range(1, 13))
TEST_R = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)
QUERIES, STEPS, BATCH = 8, 8000, 512
QUADS = 512  # 2,048 rows per k and set
SETS = dict(measurement=877, calibration=878)


def config(queries):
    return Config(**cp.MODEL, **carry_spec(queries))


def eval_sets(quads=QUADS):
    out = {}
    for name, seed in SETS.items():
        rng = np.random.default_rng(seed)
        out[name] = {k: carry_quads(quads, k, rng) for k in TEST_K}
    return out


def measure(model, arm, sets, depths, device):
    model.eval()
    res = {}
    p0 = 3 * 16 + 1  # the query name; its answer follows
    try:
        with torch.no_grad(), measurement_runtime(device), anchor_runtime(device):
            for name, by_k in sets.items():
                res[name] = {}
                for R in depths:
                    model.eval_mode['steps'] = int(R)
                    row = {}
                    for k, (tokens, has_ctrl) in by_k.items():
                        hit = []
                        for i in range(0, len(tokens), 512):
                            x = torch.as_tensor(tokens[i:i + 512], device=device)
                            h = model.readout_hidden(model.hidden(x, native_path(arm)))[:, p0]
                            pred = F.linear(h, model.embed.weight).float().argmax(-1)
                            hit.append((pred == x[:, p0 + 1]).float().cpu())
                        hq = torch.cat(hit).view(-1, 4)
                        row[str(k)] = dict(acc=float(hq.mean()), pair=float((hq[:, 0] * hq[:, 1]).mean()),
                                           quad=float(hq.prod(1).mean()) if has_ctrl else None)
                    res[name][str(R)] = row
    finally:
        model.eval_mode.pop('steps', None)
    return res


def train(arm, seed, out, device='cuda', steps=STEPS, r_train=(2, 4), batch=BATCH, depths=TEST_R, quads=QUADS):
    out.mkdir(parents=True, exist_ok=False)
    SPECS[arm] = dict(SPECS[arm], steps=steps)
    import scripts.loop_screen_study as study
    study.DEVICE = device
    model = study.build(config(QUERIES), arm, device, seed)
    peak = 6e-4 * SPECS[arm].get('lr_scale', 1.)
    opt = model.optimizer(peak)
    params = sum(p.numel() for p in model.parameters())
    rng = np.random.default_rng(1000 * seed + 16)
    sets = eval_sets(quads)
    log, started = [], time.time()
    with training_runtime(device), anchor_runtime(device):
        for step in range(steps):
            for g in opt.param_groups:
                g['lr'] = model.lr(step, steps, peak)
            R = int(rng.integers(r_train[0], r_train[1] + 1))
            model.train()
            model.train_steps = (max(R - 2, 0), min(R, 2))
            n_open = 1 + min(len(TRAIN_K) - 1, int(step / (.5 * steps / len(TRAIN_K))))  # open k one by one over half
            x = torch.as_tensor(carry_batch(batch, TRAIN_K[:n_open], rng, QUERIES), device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                tl = model.token_losses(x, native_path(arm))
                loss = tl[:, 1::2].mean()  # answers only
                if getattr(model, 'aux', None) is not None:
                    loss = loss + model.aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            model.train_steps = None
            if (step + 1) % 500 == 0 or step + 1 == steps:
                small = {'calibration': {k: (v[0][:256], v[1]) for k, v in sets['calibration'].items() if k in (1, 2, 4, 8)}}
                quick = measure(model, arm, small, (4, 8), device)
                log.append(dict(step=step + 1, loss=float(loss.detach()), elapsed=time.time() - started, quick=quick))
                (out/'progress.json').write_text(json.dumps(log[-1] | dict(total=steps)) + '\n')
    train_seconds = time.time() - started
    results = measure(model, arm, sets, depths, device)
    torch.save(dict(model=model.state_dict(), arm=arm, seed=seed), out/'terminal.pt')
    summary = dict(task='carry16', arm=arm, seed=seed, params=params, steps=steps, batch=batch, queries=QUERIES,
                   r_train=list(r_train), backprop=2, train_k=TRAIN_K, train_seconds=train_seconds, results=results, log=log)
    (out/'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    for R in depths:
        m = results['measurement'][str(R)]
        print('R%-3d' % R, ' '.join('k%d %.2f/%.2f' % (int(k), v['acc'], v['pair']) for k, v in m.items()), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', default='chain24_dot')
    p.add_argument('--seed', type=int, default=4)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--steps', type=int, default=STEPS)
    p.add_argument('--batch', type=int, default=BATCH)
    p.add_argument('--r-train', type=int, nargs=2, default=(2, 4))
    p.add_argument('--depths', type=int, nargs='+', default=list(TEST_R))
    p.add_argument('--quads', type=int, default=QUADS)
    a = p.parse_args()
    train(a.arm, a.seed, Path(a.out), a.device, a.steps, tuple(a.r_train), a.batch, tuple(a.depths), a.quads)


if __name__ == '__main__':
    main()
