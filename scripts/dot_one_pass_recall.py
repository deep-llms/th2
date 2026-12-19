"""CPU probe of frozen DOT entrances. See docs/DOT_ONE_PASS_RECALL_20261219.md."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.dot_fact_recall import ENT, Q, REL, examples, make_graph
from efficient_llm.warm_order.loop_screen import config_for, make_model

BATCH = 512
GAINS = {'raw': (0., .1, .2, .3, .5, .75, 1., 1.25),
         'ridge': (0., .25, .5, .75, 1., 1.25)}


def calibration_inputs(graph):
    # Take pairs outside the entire nested draw, including format and leakage controls.
    free = np.ones(ENT * REL, dtype=bool)
    for facts in graph.values():
        free[facts[:, 0] * REL + facts[:, 1] - ENT] = False
    pairs = np.random.default_rng(1229).choice(np.flatnonzero(free), 4608, replace=False)
    x = torch.tensor(np.stack([pairs // REL, ENT + pairs % REL, np.full_like(pairs, Q)], 1))
    def both(t):
        return torch.cat([t, t[:, [1, 0, 2]]])

    return both(x[:4096]), both(x[4096:])


def eval_indices(n, size):
    # Exclude exploratory samples, including separate random draws of different sizes.
    available = np.ones(n, dtype=bool)
    for seed, count in [(1973, 1024), (777, 2048), (777, 4096), (777, 8192)]:
        available[np.random.default_rng(seed).choice(n, count, replace=False)] = False
    return np.random.default_rng(191219).choice(np.flatnonzero(available), size, replace=False)


class Batch:
    def __init__(self, m, x):
        self.m = m
        self.pos = torch.arange(x.size(1)).expand_as(x)
        self.e = m.blocks[0](m.embed(x) * math.sqrt(m.c.d), self.pos, None)
        self.ne = m.translators[0].norm_e(self.e)
        self.anchors = m._anchors(self.e)

    def step(self, s, anchors=None):
        a = self.anchors if anchors is None else anchors
        return self.m._recur(s, self.e, self.pos, None, a)

    def logits(self, s):
        h = self.m._out(s, self.e, self.pos, None, self.anchors)
        return F.linear(self.m.readout_hidden(h)[:, -1], self.m.embed.weight)

    def check(self, x, states, w):
        # Catch differences from the standard evaluation path or an incompatible translator.
        try:
            for steps, s in enumerate(states, 1):
                self.m.eval_mode = dict(steps=steps)
                h = self.m.readout_hidden(self.m.hidden(x, None))[:, -1]
                torch.testing.assert_close(self.logits(s), F.linear(h, self.m.embed.weight))
        finally:
            self.m.eval_mode = {}
        folded = self.m.translators[0].mlp.weight + .5 * w.T
        anchors = (F.linear(self.ne, folded), *self.anchors[1:])
        torch.testing.assert_close(self.step(torch.zeros_like(self.e), anchors),
                                   self.step(.5 * (self.ne @ w)), rtol=1e-4, atol=1e-4)


def fit(m, prompts):
    gram = torch.zeros(m.c.d, m.c.d, dtype=torch.float64)
    cross = torch.zeros_like(gram)
    for x in prompts.split(BATCH):
        b = Batch(m, x)
        z = b.ne.flatten(0, 1).double()
        gram += z.T @ z
        cross += z.T @ b.step(b.e).flatten(0, 1).double()
    return torch.linalg.solve(gram + .001 * gram.diag().mean() * torch.eye(m.c.d), cross).float()


def select(m, prompts, w):
    costs = {k: {g: 0. for g in grid} for k, grid in GAINS.items()}
    for x in prompts.split(BATCH):
        b = Batch(m, x)
        teacher = b.logits(b.step(b.step(b.e))).softmax(-1)
        for name, state in [('raw', b.e), ('ridge', b.ne @ w)]:
            for gain in GAINS[name]:
                logp = b.logits(b.step(gain * state)).log_softmax(-1)
                costs[name][gain] += F.kl_div(logp, teacher, reduction='sum').item() / len(prompts)
    return {name: min(c, key=c.get) for name, c in costs.items()}, costs


def measure(m, facts, form, gains, w):
    prompts, labels = map(torch.from_numpy, examples(facts, form))
    hits = {}
    for i, x in enumerate(prompts.split(BATCH)):
        y = labels[i * BATCH:i * BATCH + len(x)]
        b = Batch(m, x)
        s = b.step(b.e)
        t = b.step(s)
        if i == 0 and form == 'sr':
            b.check(x, [s, t], w)
        states = dict(r1=s, r2=t, zero=b.step(torch.zeros_like(s)), fixed=b.step(.2 * b.e),
                      ridge=b.step(gains['ridge'] * (b.ne @ w)))
        states['raw'] = states['fixed'] if gains['raw'] == .2 else b.step(gains['raw'] * b.e)
        if gains['raw'] != 1.:
            states['raw_r2'] = b.step(states['raw'])
            if form == 'sr':
                # Same trajectory for early and late exits. Only the initial state changes.
                for key in ('', 'raw_'):
                    v = states[key + 'r2']
                    for depth in range(3, 9):
                        v = b.step(v)
                        if depth in (4, 8):
                            states[key + f'r{depth}'] = v
        if form == 'sr':
            states['prefix_only'] = b.step(torch.cat([s[:, :2], b.e[:, 2:]], 1))
            states['marker_only'] = b.step(torch.cat([b.e[:, :2], s[:, 2:]], 1))
        for name, state in states.items():
            hits[name] = hits.get(name, 0) + (b.logits(state).argmax(-1) == y).sum().item()
    return hits


@torch.inference_mode()
def run(path, size):
    d = torch.load(path, map_location='cpu', weights_only=True)
    arm = d['arm']
    if arm not in ('kp192_base', 'kp192_base_m4', 'kp192_base_fix4', 'kp192_base_r1', 'kp192_base_m2', 'kp192_fix3',
                   'kp192_mix15', 'kp192_mix27', 'kp192_fix5', 'kp192_mix19'):
        raise ValueError(f'Unsupported architecture {arm}')
    m = make_model(config_for(arm), arm).eval()
    m.load_state_dict(d['model'])
    graph = make_graph(d['seed'])
    train, validation = calibration_inputs(graph)
    w = fit(m, train)
    gains, costs = select(m, validation, w)
    print(path.name, gains)
    idx = eval_indices(d['facts'], size)
    hits = {}
    for form in ('sr', 'rs', 'sr2'):
        hits[form] = measure(m, graph['core'][idx], form, gains, w)
        print(form, {k: round(v * 100 / size, 2) for k, v in hits[form].items()})
    return dict(checkpoint=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                arm=arm, seed=d['seed'], facts=d['facts'], exposures=d['exposures'],
                fit_prompts=len(train), validation_prompts=len(validation), gains=gains,
                teacher_kl=costs, examples_per_form=size, correct=hits)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints', type=Path, nargs='+')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--size', type=int, default=4096)
    args = p.parse_args()
    if args.size <= 0:
        p.error('--size must be positive')
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.checkpoints:
        result = run(path, args.size)
        (args.out / (path.stem + '.json')).write_text(json.dumps(result, indent=2) + '\n')
