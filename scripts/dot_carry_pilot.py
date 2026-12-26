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


LINKED = False  # carry16_linked (Gemini R22): per-row random column labels, linked quadruples (L_j, L_{j-1}, a_j, b_j)


def config(queries):
    return Config(**cp.MODEL, **carry_spec(queries, LINKED))


def eval_sets(quads=QUADS):
    out = {}
    for name, seed in SETS.items():
        rng = np.random.default_rng(seed)
        out[name] = {k: carry_quads(quads, k, rng, LINKED) for k in TEST_K}
    return out


def measure(model, arm, sets, depths, device):
    model.eval()
    res = {}
    p0 = (4 if LINKED else 3) * 16 + 1  # the query name; its answer follows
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


def stepread_loss(model, arm, x, kq, R):
    """R22 (Claude's B): one R-pass forward with gradient through every pass; the answer of a query with dependency length k
    is read at pass min(k + 1, R) (T_out / coda / head on that pass's state), all in the same run ('lastread': pass R)."""
    states, ctx = [], {}
    orig = model._recur

    def rec(s, e, pos, segments, a=None, **kw):
        out = orig(s, e, pos, segments, a, **kw)
        states.append(out)
        ctx.update(e=e, pos=pos, segments=segments, a=a)
        return out
    model._recur = rec
    try:
        model.eval_mode = dict(steps=int(R))
        model.hidden(x, native_path(arm))
    finally:
        model._recur = orig
        model.eval_mode = {}
    base = (4 if LINKED else 3) * 16 + 1
    q = kq.shape[1]
    pos_q = torch.arange(q, device=x.device) * 2 + base  # the query name positions; their answers follow
    target = x[:, pos_q + 1]
    kk = kq
    if MODE == 'retainperm':  # Gemini R22 control: the same multi-pass loss with the read passes permuted within each row
        perm = torch.argsort(torch.rand(kq.shape, device=kq.device), dim=1)
        kk = torch.gather(kq, 1, perm)
    start = torch.clamp(kk + 1, max=R)
    if MODE in ('retain', 'retainperm'):  # B-Retain (Gemini R22): read at every pass t >= k + 1 (compute, then keep)
        sel = {t: (start <= t).float() for t in range(int(start.min()), R + 1)}
    elif MODE == 'stepread':
        sel = {t: (start == t).float() for t in sorted(set(start.flatten().tolist()))}
    else:  # lastread
        sel = {R: torch.ones_like(kq, dtype=torch.float32)}
    loss, count = 0., 0.
    for t, m in sel.items():
        h = model.readout_hidden(model._out(states[t - 1], ctx['e'], ctx['pos'], ctx['segments'], ctx['a']))[:, pos_q]
        logits = F.linear(h, model.embed.weight).float()
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction='none').view_as(target)
        loss = loss + (ce * m).sum()
        count = count + m.sum()
    return loss / count


RMAX_EXTRA = 2  # retain / retainperm: R = max k + RMAX_EXTRA (2 -> R 6 at k <= 4; --rmax-extra 6 -> R 10)
MODE = 'standard'  # 'standard' | 'depthk' (a2: R = k + 1 per step) | 'stepread' (B) | 'lastread' (B's control) |
# 'retain' (B-Retain, Gemini R22: every pass t >= k + 1 up to max k + 2) | 'retainperm' (its permuted-read control)


POST = []
MATCHED = True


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
            n_open = 1 + min(len(TRAIN_K) - 1, int(step / (.5 * steps / len(TRAIN_K))))  # open k one by one over half
            model.train()
            opt.zero_grad(set_to_none=True)
            if MODE == 'standard':
                R = int(rng.integers(r_train[0], r_train[1] + 1))
                model.train_steps = (max(R - 2, 0), min(R, 2))
                x = torch.as_tensor(carry_batch(batch, TRAIN_K[:n_open], rng, QUERIES, linked=LINKED), device=device)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                    tl = model.token_losses(x, native_path(arm))
                    loss = tl[:, 1::2].mean()  # answers only
            elif MODE == 'depthk':  # a2 (Fan 2409.15647 style): one k per step, R = k + 1, gradient through every pass
                kk = int(TRAIN_K[int(rng.integers(n_open))])
                R = kk + 1
                model.train_steps = (0, R)
                x = torch.as_tensor(carry_batch(batch, (kk,), rng, QUERIES, linked=LINKED), device=device)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                    tl = model.token_losses(x, native_path(arm))
                    loss = tl[:, 1::2].mean()
            else:  # stepread / lastread / retain / retainperm: mixed k in one batch, every pass with gradient
                R = int(TRAIN_K[n_open - 1]) + (RMAX_EXTRA if MODE in ('retain', 'retainperm', 'lastread') else 1)
                model.train_steps = (0, R)
                xa, kq = carry_batch(batch, TRAIN_K[:n_open], rng, QUERIES, return_k=True, linked=LINKED)
                x, kq = torch.as_tensor(xa, device=device), torch.as_tensor(kq, device=device)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                    loss = stepread_loss(model, arm, x, kq, R)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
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
    matched = {}  # every k read at R = k + 1 (the depth-k recipes' rule), and k + 3
    for k in (TEST_K if MATCHED else ()):
        for extra in (1, 3):
            r = measure(model, arm, {'measurement': {k: sets['measurement'][k]}}, (k + extra,), device)
            matched[f'{k}+{extra}'] = r['measurement'][str(k + extra)][str(k)]
    post = {}
    if POST:  # R22: the published stabilisers on this checkpoint (hard freeze 2510.14961, KV holding 2611.29704)
        import scripts.chain_post_cap_eval as pce
        cap = (int(TRAIN_K[-1]) + RMAX_EXTRA) if MODE in ('retain', 'retainperm', 'lastread') else int(TRAIN_K[-1]) + 1 if MODE != 'standard' else int(r_train[1])
        st = dict(t=0, m=cap, cfg='base', vm={})
        pce.install(model, st)
        for cfg in POST:
            st['cfg'] = cfg
            post[cfg] = measure(model, arm, {'measurement': sets['measurement']}, tuple(R for R in depths if R >= 4), device)
        st['cfg'] = 'base'
    torch.save(dict(model=model.state_dict(), arm=arm, seed=seed), out/'terminal.pt')
    summary = dict(post=post, task='carry16_linked' if LINKED else 'carry16', arm=arm, seed=seed, mode=MODE, params=params, steps=steps, batch=batch, queries=QUERIES,
                   r_train=list(r_train), backprop=2 if MODE == 'standard' else 'all', train_k=TRAIN_K, rmax_extra=RMAX_EXTRA,
                   train_seconds=train_seconds, results=results, matched=matched, log=log)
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
    p.add_argument('--mode', default='standard', choices=('standard', 'depthk', 'stepread', 'lastread', 'retain', 'retainperm'))
    p.add_argument('--linked', action='store_true')
    p.add_argument('--rmax-extra', type=int, default=2)
    p.add_argument('--no-matched', action='store_true', help='skip the R = k + 1 / k + 3 readings (CPU smoke tests)')
    p.add_argument('--post', nargs='*', default=[], help='evaluation-only hooks on the final checkpoint (chain_post_cap_eval '
                   'configs: hfzm0.15, kvhold, vhold, ...) with m = the training R max')
    a = p.parse_args()
    global MODE, LINKED, RMAX_EXTRA
    MODE, LINKED, RMAX_EXTRA = a.mode, bool(a.linked), int(a.rmax_extra)
    POST[:] = list(a.post)
    global MATCHED
    MATCHED = not a.no_matched
    train(a.arm, a.seed, Path(a.out), a.device, a.steps, tuple(a.r_train), a.batch, tuple(a.depths), a.quads)


if __name__ == '__main__':
    main()
