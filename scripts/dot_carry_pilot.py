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
SETS = dict(measurement=877, calibration=878, fresh=879)  # fresh: scored once after locking on calibration (Codex R27)


def prefix_len():
    import efficient_llm.warm_order.dot_synth as ds
    return (4 if LINKED else 3) * ds.CARRY_COLS + 1  # the table plus SEP (16 or 28 columns)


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
    p0 = prefix_len()  # the query name; its answer follows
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
                        pb = (hq[:, 0] * hq[:, 1]).int().tolist()
                        row[str(k)] = dict(acc=float(hq.mean()), pair=float((hq[:, 0] * hq[:, 1]).mean()),
                                           quad=float(hq.prod(1).mean()) if has_ctrl else None,
                                           pairbits=''.join(map(str, pb)),  # per-quad pair hits (Codex R23: paired bootstrap)
                                           quadbits=''.join(map(str, hq.prod(1).int().tolist())) if has_ctrl else None)  # R29
                    res[name][str(R)] = row
    finally:
        model.eval_mode.pop('steps', None)
    return res


def pta_means(model, arm, by_k, device, R):
    """R34 'hidden clock' control (Codex 04): the mean PTA trace m_t per (pass t, core block, neuron) over every token of
    the calibration quads at depth R (m_t does not depend on the depth beyond t). Returns one {t: tensor(ff)} per block."""
    acc = [dict() for _ in model._pta]
    cnt = [dict() for _ in model._pta]

    def grab(i):
        def h(mod, inp, out):
            if mod._m is not None:
                t = int(mod.loop) + 1
                v = mod._m.float().reshape(-1, mod._m.shape[-1])
                acc[i][t] = acc[i].get(t, 0.) + v.sum(0)
                cnt[i][t] = cnt[i].get(t, 0) + v.shape[0]
        return h
    hooks = [mod.register_forward_hook(grab(i)) for i, mod in enumerate(model._pta)]
    model.eval()
    try:
        with torch.no_grad(), measurement_runtime(device), anchor_runtime(device):
            model.eval_mode['steps'] = int(R)
            for k, (tokens, _) in by_k.items():
                for i in range(0, len(tokens), 512):
                    model.hidden(torch.as_tensor(tokens[i:i + 512], device=device), native_path(arm))
    finally:
        model.eval_mode.pop('steps', None)
        for h in hooks:
            h.remove()
    return [{t: acc[i][t] / cnt[i][t] for t in acc[i]} for i in range(len(model._pta))]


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
    base = prefix_len()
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


ASOS_R, ASOS_MU, ASOS_T = 5, .08, .15  # ASOS (Gemini R27): fixed R, per-pass completion cost, soft-min temperature
ASOS_W = {}  # ASOS: recorded mean weights per (step, query slot) -> (R,) for the replay control
ASOS_REPLAY = None  # asosreplay: (steps, Q, R) array of the ASOS run's mean weights, applied to every row
ASOS_SHRINK = 1.  # Codex R28: w = wbar + s (w - wbar) per query slot (s 0.5: a quarter of the between-row variance)
ASOS_WARM = 0.  # R28 candidate: fraction of the steps trained with flat weights (1 / R) before ASOS takes over
ASOS_STEPS = 1
ASOS_RAMP_END, ASOS_ALPHA = 0., 1.  # Gemini R28 candidate: alpha ramps 0 -> ASOS_ALPHA between ASOS_WARM and ASOS_RAMP_END


def asos_loss(model, arm, x, kq, step):
    """ASOS (Gemini R27, council-agreed): one R-pass forward with gradient through every pass; CE l_t(i) of every query
    at every pass. Per query i, completion candidates tau with cost C_tau = mean_{t>=tau} l_t^detach + mu (tau - 1),
    q_tau = softmax(-C_tau / T) (no gradient), weights w_t = sum_{tau<=t} q_tau / (R - tau + 1) (sum_t w_t = 1, non-
    decreasing), loss = sum_t w_t l_t. 'asosreplay' (Codex R27 control): the ASOS run's per-step, per-query-slot mean
    weights replayed for every row (same totals per pass and slot, no per-sample allocation)."""
    R = ASOS_R
    states, ctx = [], {}
    orig = model._recur

    def rec(s, e, pos, segments, a=None, **kw):
        out = orig(s, e, pos, segments, a, **kw)
        states.append(out)
        ctx.update(e=e, pos=pos, segments=segments, a=a)
        return out
    model._recur = rec
    try:
        model.eval_mode = dict(steps=R)
        model.hidden(x, native_path(arm))
    finally:
        model._recur = orig
        model.eval_mode = {}
    q = kq.shape[1]
    pos_q = torch.arange(q, device=x.device) * 2 + prefix_len()
    target = x[:, pos_q + 1]
    ces = []
    for t in range(R):
        h = model.readout_hidden(model._out(states[t], ctx['e'], ctx['pos'], ctx['segments'], ctx['a']))[:, pos_q]
        logits = F.linear(h, model.embed.weight).float()
        ces.append(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction='none').view_as(target))
    L = torch.stack(ces, -1)  # (B, Q, R)
    if MODE == 'asos':
        with torch.no_grad():
            Ld = L.detach()
            suffix = torch.stack([Ld[..., tau:].mean(-1) for tau in range(R)], -1)  # (B, Q, R): C_tau without the step cost
            cost = suffix + ASOS_MU * torch.arange(R, device=x.device, dtype=Ld.dtype)
            qtau = torch.softmax(-cost / ASOS_T, -1)
            inv = 1. / (R - torch.arange(R, device=x.device, dtype=Ld.dtype))  # 1 / (R - tau + 1) for tau = 1..R
            w = torch.cumsum(qtau * inv, -1)  # w_t = sum_{tau <= t} q_tau / (R - tau + 1)
            frac = step / ASOS_STEPS  # Gemini R28 blend: w = (1 - alpha) / R + alpha w_ASOS; alpha 0 before ASOS_WARM,
            if ASOS_RAMP_END > ASOS_WARM:  # then linear to ASOS_ALPHA at ASOS_RAMP_END, then held
                alpha = ASOS_ALPHA * min(max((frac - ASOS_WARM) / (ASOS_RAMP_END - ASOS_WARM), 0.), 1.)
            else:  # plain warm-up: flat weights for the first ASOS_WARM fraction of the steps
                alpha = 0. if frac < ASOS_WARM else ASOS_ALPHA
            if alpha < 1:
                w = (1. - alpha) / R + alpha * w
            if ASOS_SHRINK < 1:  # Codex R28: per-sample deviations shrunk toward the batch mean of each query slot
                wbar = w.mean(0, keepdim=True)
                w = wbar + ASOS_SHRINK * (w - wbar)
            if step % 500 == 0:  # dispersion of the per-sample weights and their correlation with the CE (first query)
                ld = Ld[:, 0].float(); w0 = w[:, 0].float()
                cc = [float(torch.corrcoef(torch.stack([w0[:, t], ld[:, t]]))[0, 1]) if float(w0[:, t].std()) > 0 else 0.
                      for t in range(R)]
                ok = Ld[:, 0, -1] < 0.6931  # Codex R28: last-pass weight on rows the last pass gets right vs wrong (query 0)
                wl = [float(w0[m_, -1].mean()) if bool(m_.any()) else None for m_ in (ok, ~ok)]
                ASOS_W.setdefault('diag', {})[step] = dict(w_std=w.std(0).mean(0).float().cpu().tolist(), corr_q0=cc,
                                                           w_last_right=wl[0], w_last_wrong=wl[1], frac_right=float(ok.float().mean()))
            ASOS_W[step] = w.mean(0).float().cpu().numpy()  # (Q, R)
            for k in range(1, 13):  # diagnosis: mean weights by dependency length
                m = kq == k
                if m.any():
                    ASOS_W.setdefault('byk', {}).setdefault(k, []).append(w[m].mean(0).float().cpu().numpy())
    else:  # asosreplay
        w = torch.as_tensor(ASOS_REPLAY[step], device=x.device, dtype=L.dtype)[None].expand_as(L)
    return (w * L).sum(-1).mean()


LDAC_SIGMA, LDAC_DELTA, LDAC_LAMBDA, LDAC_WARM = 0., .05, 0., 2000  # LDAC (Gemini R27 / council R29), off by default
LDAC_LOG = {}


def ldac_forward(model, arm, x, step):
    """LDAC (council R29): standard last-pass CE with two training-only additions at every pass t >= 2. The input state
    gets small sphere noise, s + sigma rms(s) xi (the sphere T_in then reads rms(s_hat + sigma xi)); and the Lorentz
    penalty mean_i log(1 + |rms(s_t,i) - rms(s_{t-1,i})^detach|^2 / (d delta0^2)) over every token, averaged over the
    passes 2..R, with lambda ramped 0 -> LDAC_LAMBDA over LDAC_WARM steps. Returns (CE, penalty)."""
    orig, pen, cnt = model._recur, [], [0]

    def hat(v):
        vf = v.float()
        return vf * torch.rsqrt(vf.square().mean(-1, keepdim=True) + 1e-6)

    def rec(s, e, pos, segments, a=None, **kw):
        cnt[0] += 1
        s_in = s
        if cnt[0] >= 2 and LDAC_SIGMA > 0:
            r = s.float().square().mean(-1, keepdim=True).sqrt()
            s_in = (s.float() + LDAC_SIGMA * r * torch.randn_like(s, dtype=torch.float32)).to(s.dtype)
        out = orig(s_in, e, pos, segments, a, **kw)
        if cnt[0] >= 2:
            d2 = (hat(out) - hat(s).detach()).square().mean(-1)  # (B, T): squared sphere displacement / d
            pen.append(torch.log1p(d2 / LDAC_DELTA ** 2).mean())
        return out
    model._recur = rec
    try:
        tl = model.token_losses(x, native_path(arm))
    finally:
        model._recur = orig
    ce = tl[:, 1::2].mean()
    p = torch.stack(pen).mean() if pen else ce.new_zeros(())
    if step % 500 == 0:
        LDAC_LOG[step] = dict(ce=float(ce.detach()), pen=float(p.detach()), passes=cnt[0])
    return ce, p


RMAX_EXTRA = 2  # retain / retainperm: R = max k + RMAX_EXTRA (2 -> R 6 at k <= 4; --rmax-extra 6 -> R 10)
VPUB, VPUB_B0 = 'none', 3.  # VPub value publication (scripts/vpub_dot.py): 'vpub', 'generic', 'perm'
DC, DC_RANK = 'none', 16  # DC-DOT draft / commit phases (scripts/dc_dot.py): 'full' or the 'shared' capacity control
FULL_BP = False  # randR_fullbp (Gemini R23 job 1): the standard recipe with gradient through every pass
DASH_NMAX = 14  # DASH-BP (Gemini R23 job 2): n ~ U{2..DASH_NMAX}


def dash_loss(model, arm, x, rng):
    """DASH-BP (Gemini R23, as agreed in R24): with probability 1/3, n = 2 and passes 1-4 run with contiguous gradient;
    otherwise n ~ U{3..DASH_NMAX}: passes 1-2 with gradient, passes 3..n without gradient from s_2.detach(), passes n+1, n+2
    with gradient from s_n.detach(). L = 0.2 L_2 + 0.8 L_{n+2}: four passes with gradient and two readouts per step.
    model.train_steps is set to (0, n + 2) so the forward runs exactly n + 2 passes (Codex R24)."""
    n = 2 if rng.random() < 1 / 3 else int(rng.integers(3, DASH_NMAX + 1))
    R = n + 2
    model.train_steps = (0, R)
    keep, ctx = {}, {}
    orig = model._recur

    def rec(s, e, pos, segments, a=None, **kw):
        t = rec.t = getattr(rec, 't', 0) + 1
        ctx.update(e=e, pos=pos, segments=segments, a=a)
        if 3 <= t <= n:
            with torch.no_grad():
                out = orig(s.detach(), e, pos, segments, a, **kw)
        elif t == n + 1 and n >= 3:
            out = orig(s.detach(), e, pos, segments, a, **kw)
        else:
            out = orig(s, e, pos, segments, a, **kw)
        if t in (2, n + 2):
            keep[t] = out
        return out
    model._recur = rec
    try:
        model.eval_mode = dict(steps=R)
        model.hidden(x, native_path(arm))
    finally:
        model._recur = orig
        model.eval_mode = {}
    base = prefix_len()
    q = (x.shape[1] - base) // 2
    pos_q = torch.arange(q, device=x.device) * 2 + base
    target = x[:, pos_q + 1]

    def ce(t):
        h = model.readout_hidden(model._out(keep[t], ctx['e'], ctx['pos'], ctx['segments'], ctx['a']))[:, pos_q]
        logits = F.linear(h, model.embed.weight).float()
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
    rec.passes = rec.t
    return .2 * ce(2) + .8 * ce(n + 2)


MODE = 'standard'  # 'standard' | 'depthk' (a2: R = k + 1 per step) | 'stepread' (B) | 'lastread' (B's control) |
# 'retain' (B-Retain, Gemini R22: every pass t >= k + 1 up to max k + 2) | 'retainperm' (its permuted-read control)


POST = []
MATCHED = True


def install_prefix_replay(model, cfg, cap=6):
    """Codex R23 job 1 (evaluation only): the prefix (every position up to SEP) is replayed from trained states while the
    query positions keep evolving. pcycle: from pass cap+1, every second pass starts the prefix again from its state after
    pass cap-2 (P4 for cap 6), so it cycles P4 -> P5 -> P6; pfix5: every pass past the cap gets the prefix state after pass
    cap-1 (P5 -> P6). Causal attention: the prefix never reads the query. Returns an uninstall callable."""
    orig = model._recur
    orig_hidden = model.hidden
    W = prefix_len()  # prefix length incl. SEP
    st = {}

    def hidden(x, path=None, **kw):
        st.clear(); st['t'] = 0
        return orig_hidden(x, path, **kw)

    def rec(s, e, pos, segments, a=None, **kw):
        st['t'] += 1
        t = st['t']
        if t > cap:
            src = None
            if cfg == 'pcycle' and (t - cap - 1) % 2 == 0:
                src = st.get(cap - 2)
            elif cfg == 'pfix5':
                src = st.get(cap - 1)
            if src is not None:
                s = torch.cat([src[:, :W].to(s.dtype), s[:, W:]], 1)
        out = orig(s, e, pos, segments, a, **kw)
        if t in (cap - 2, cap - 1):
            st[t] = out.detach()
        return out
    model._recur, model.hidden = rec, hidden

    def undo():
        model._recur, model.hidden = orig, orig_hidden
    return undo


def train(arm, seed, out, device='cuda', steps=STEPS, r_train=(2, 4), batch=BATCH, depths=TEST_R, quads=QUADS):
    out.mkdir(parents=True, exist_ok=False)
    SPECS[arm] = dict(SPECS[arm], steps=steps)
    import scripts.loop_screen_study as study
    study.DEVICE = device
    model = study.build(config(QUERIES), arm, device, seed)
    dc_core = None
    if DC != 'none':  # DC-DOT (docs/DOT_DRAFT_COMMIT_RECURRENCE_20261226.md): installed before the optimizer is built
        from scripts.dc_dot import install_dc
        probe = torch.as_tensor(carry_batch(2, TRAIN_K, np.random.default_rng(7), QUERIES, linked=LINKED), device=device)
        dc_core = install_dc(model, DC, probe, native_path(arm), rank=DC_RANK)
    if VPUB != 'none':  # VPub (docs/DOT_RESEARCH_DIRECTIONS_20261226.md direction 1), before the optimizer is built
        from scripts.vpub_dot import install_vpub
        probe = torch.as_tensor(carry_batch(2, TRAIN_K, np.random.default_rng(7), QUERIES, linked=LINKED), device=device)
        dc_core = install_vpub(model, VPUB, probe, native_path(arm), b0=VPUB_B0)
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
            if MODE in ('asos', 'asosreplay'):
                R = ASOS_R
                model.train_steps = (0, R)
                xa, kq = carry_batch(batch, TRAIN_K[:n_open], rng, QUERIES, return_k=True, linked=LINKED)
                x, kq = torch.as_tensor(xa, device=device), torch.as_tensor(kq, device=device)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                    loss = asos_loss(model, arm, x, kq, step)
            elif MODE == 'dash':  # dash_loss sets model.train_steps = (0, n + 2) itself
                x = torch.as_tensor(carry_batch(batch, TRAIN_K[:n_open], rng, QUERIES, linked=LINKED), device=device)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                    loss = dash_loss(model, arm, x, rng)
                R = -1
            elif MODE == 'standard':
                R = int(rng.integers(r_train[0], r_train[1] + 1))
                model.train_steps = (0, R) if FULL_BP else (max(R - 2, 0), min(R, 2))
                x = torch.as_tensor(carry_batch(batch, TRAIN_K[:n_open], rng, QUERIES, linked=LINKED), device=device)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                    if LDAC_LAMBDA > 0 or LDAC_SIGMA > 0:  # LDAC (council R29)
                        ce, pen = ldac_forward(model, arm, x, step)
                        loss = ce + LDAC_LAMBDA * min(1., step / max(LDAC_WARM, 1)) * pen
                    else:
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
        cap = ASOS_R if MODE in ('asos', 'asosreplay') else DASH_NMAX + 2 if MODE == 'dash' else (int(TRAIN_K[-1]) + RMAX_EXTRA) if MODE in ('retain', 'retainperm', 'lastread') else int(TRAIN_K[-1]) + 1 if MODE != 'standard' else int(r_train[1])
        st = dict(t=0, m=cap, cfg='base', vm={})
        pce.install(model, st)
        for cfg in POST:
            st['cfg'] = cfg
            post[cfg] = measure(model, arm, {'measurement': sets['measurement']}, tuple(R for R in depths if R >= 4), device)
        st['cfg'] = 'base'
    pdiv = None
    if DC == 'full':
        from scripts.dc_dot import phase_div
        xs = torch.as_tensor(sets['measurement'][8][0][:256], device=device)
        p0 = prefix_len()
        pdiv = {str(R): dict(zip(('all', 'query'), phase_div(model, xs, native_path(arm), R, p0))) for R in (2, 4, 8)}
    gprof = None
    if VPUB != 'none':
        from scripts.vpub_dot import gate_profile
        xs = torch.as_tensor(sets['measurement'][8][0][:256], device=device)
        p0 = prefix_len()
        gprof = {str(R): gate_profile(model, xs, native_path(arm), R, p0) for R in (4, 8, 16)}
    if MODE == 'asos':  # the replay control's schedule (Codex R27) and the by-k diagnosis
        steps_w = np.stack([ASOS_W[s] for s in range(steps)])  # (steps, Q, R)
        np.save(out/'asos_weights.npy', steps_w)
        byk = {k: np.mean(v, 0).tolist() for k, v in ASOS_W.get('byk', {}).items()}
        (out/'asos_weights_by_k.json').write_text(json.dumps(byk) + '\n')
        (out/'asos_diag.json').write_text(json.dumps(ASOS_W.get('diag', {})) + '\n')
    torch.save(dict(model=model.state_dict(), arm=arm, seed=seed, dc=DC, dc_rank=DC_RANK, vpub=VPUB, vpub_b0=VPUB_B0), out/'terminal.pt')
    summary = dict(post=post, task='carry16_linked' if LINKED else 'carry16', arm=arm, seed=seed, mode=MODE, params=params, steps=steps, batch=batch, queries=QUERIES,
                   r_train=list(r_train), cols=__import__('efficient_llm.warm_order.dot_synth', fromlist=['x']).CARRY_COLS,
                   asos=dict(R=ASOS_R, mu=ASOS_MU, T=ASOS_T, warm=ASOS_WARM, ramp_end=ASOS_RAMP_END, alpha=ASOS_ALPHA, shrink=ASOS_SHRINK, fresh=SETS['fresh']) if MODE in ('asos', 'asosreplay') else None, backprop=('all' if FULL_BP else 2) if MODE == 'standard' else 'dash 2+2' if MODE == 'dash' else 'all',
                   dash_nmax=DASH_NMAX if MODE == 'dash' else None, train_k=TRAIN_K, rmax_extra=RMAX_EXTRA,
                   dc=DC, dc_rank=DC_RANK if DC != 'none' else None, dc_core=dc_core, dc_params=sum(p.numel() for p in model.dc.parameters()) if DC != 'none' else 0,
                   phase_div=pdiv, vpub=VPUB, vpub_b0=VPUB_B0 if VPUB != 'none' else None, gate_profile=gprof,
                   vpub_params=sum(p.numel() for p in model.vpub.parameters()) if VPUB != 'none' else 0,
                   ldac=dict(sigma=LDAC_SIGMA, delta0=LDAC_DELTA, lam=LDAC_LAMBDA, warm=LDAC_WARM, log=LDAC_LOG) if (LDAC_LAMBDA > 0 or LDAC_SIGMA > 0) else None,
                   fresh=SETS['fresh'], train_seconds=train_seconds, results=results, matched=matched, log=log)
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
    p.add_argument('--mode', default='standard', choices=('standard', 'depthk', 'stepread', 'lastread', 'retain', 'retainperm', 'dash', 'asos', 'asosreplay'))
    p.add_argument('--cols', type=int, default=16, help='carry columns (28: carry28_linked, council R27)')
    p.add_argument('--asos-r', type=int, default=5)
    p.add_argument('--asos-warm', type=float, default=0., help='fraction of steps with flat pass weights before ASOS')
    p.add_argument('--asos-ramp-end', type=float, default=0., help='fraction of steps where the ASOS blend reaches --asos-alpha')
    p.add_argument('--asos-alpha', type=float, default=1., help='final blend weight of the ASOS weights (Gemini R28: 0.9)')
    p.add_argument('--ldac-sigma', type=float, default=0., help='LDAC (council R29): sphere input noise at passes >= 2')
    p.add_argument('--ldac-delta', type=float, default=.05, help='LDAC Lorentz width delta0')
    p.add_argument('--ldac-lambda', type=float, default=0., help='LDAC penalty weight after the warm-up')
    p.add_argument('--ldac-warm', type=int, default=2000, help='LDAC: steps of the linear lambda ramp from 0')
    p.add_argument('--asos-shrink', type=float, default=1., help='per-sample weight deviations scaled by this (Codex R28: 0.5)')
    p.add_argument('--fresh-seed', type=int, default=879, help='the fresh evaluation set (Codex R28: 880)')
    p.add_argument('--replay-from', default=None, help='asosreplay: the ASOS run folder (asos_weights.npy)')
    p.add_argument('--full-bp', action='store_true', help='standard mode with gradient through every pass (randR_fullbp)')
    p.add_argument('--dc', default='none', choices=('none', 'full', 'shared', 'exit'), help='DC-DOT draft / commit (scripts/dc_dot.py)')
    p.add_argument('--vpub', default='none', choices=('none', 'vpub', 'generic', 'perm'), help='VPub (scripts/vpub_dot.py)')
    p.add_argument('--vpub-b0', type=float, default=3.)
    p.add_argument('--dc-rank', type=int, default=16)
    p.add_argument('--dash-nmax', type=int, default=14)
    p.add_argument('--linked', action='store_true')
    p.add_argument('--rmax-extra', type=int, default=2)
    p.add_argument('--no-matched', action='store_true', help='skip the R = k + 1 / k + 3 readings (CPU smoke tests)')
    p.add_argument('--post', nargs='*', default=[], help='evaluation-only hooks on the final checkpoint (chain_post_cap_eval '
                   'configs: hfzm0.15, kvhold, vhold, ...) with m = the training R max')
    p.add_argument('--eval-run', default=None, help='evaluation only: load DIR/terminal.pt and run --post configs '
                   '(incl. pcycle / pfix5) at --depths; writes DIR/post_eval.json')
    p.add_argument('--cap', type=int, default=6)
    p.add_argument('--eval-sets', nargs='+', default=['measurement'], choices=('measurement', 'calibration', 'fresh'),
                   help='--eval-run: the sets to score (calibration first to lock a freeze point, Codex R25)')
    a = p.parse_args()
    global MODE, LINKED, RMAX_EXTRA, FULL_BP, DASH_NMAX
    MODE, LINKED, RMAX_EXTRA = a.mode, bool(a.linked), int(a.rmax_extra)
    FULL_BP, DASH_NMAX = bool(a.full_bp), int(a.dash_nmax)
    import efficient_llm.warm_order.dot_synth as ds
    ds.CARRY_COLS = int(a.cols)
    global ASOS_R, ASOS_REPLAY
    ASOS_R = int(a.asos_r)
    global ASOS_WARM, ASOS_STEPS, ASOS_SHRINK, ASOS_RAMP_END, ASOS_ALPHA
    ASOS_WARM, ASOS_STEPS, ASOS_SHRINK = float(a.asos_warm), int(a.steps), float(a.asos_shrink)
    ASOS_RAMP_END, ASOS_ALPHA = float(a.asos_ramp_end), float(a.asos_alpha)
    SETS['fresh'] = int(a.fresh_seed)
    global LDAC_SIGMA, LDAC_DELTA, LDAC_LAMBDA, LDAC_WARM
    LDAC_SIGMA, LDAC_DELTA, LDAC_LAMBDA, LDAC_WARM = float(a.ldac_sigma), float(a.ldac_delta), float(a.ldac_lambda), int(a.ldac_warm)
    if (LDAC_LAMBDA > 0 or LDAC_SIGMA > 0) and (a.mode != 'standard' or not a.full_bp):
        raise ValueError('LDAC is defined on the standard full-backprop recipe')
    if a.mode == 'asosreplay':
        ASOS_REPLAY = np.load(Path(a.replay_from) / 'asos_weights.npy')
        if ASOS_REPLAY.shape[0] < a.steps or ASOS_REPLAY.shape[2] != ASOS_R:
            raise SystemExit(f'replay schedule {ASOS_REPLAY.shape} does not cover {a.steps} steps at R {ASOS_R}')
    global DC, DC_RANK, VPUB, VPUB_B0
    DC, DC_RANK, VPUB, VPUB_B0 = a.dc, int(a.dc_rank), a.vpub, float(a.vpub_b0)
    if (DC != 'none' or VPUB != 'none') and (MODE != 'standard' or a.post or a.eval_run):  # train-time flags only
        raise SystemExit('--dc / --vpub: standard mode only, without --post / --eval-run (their hooks would count passes too)')
    if DC != 'none' and VPUB != 'none':
        raise SystemExit('--dc and --vpub are separate arms')
    POST[:] = list(a.post)
    global MATCHED
    MATCHED = not a.no_matched
    if a.eval_run:
        from efficient_llm.warm_order.loop_screen import make_model
        model = make_model(config(QUERIES), a.arm).to(a.device)
        state = torch.load(Path(a.eval_run) / 'terminal.pt', map_location=a.device, weights_only=False)
        probe = torch.as_tensor(carry_batch(2, TRAIN_K, np.random.default_rng(7), QUERIES, linked=LINKED), device=a.device)
        if state.get('vpub', 'none') != 'none':  # Gemini R26 step 0b: evaluate VPub checkpoints with forced gates
            from scripts.vpub_dot import install_vpub
            install_vpub(model, state['vpub'], probe, native_path(a.arm), b0=state.get('vpub_b0', 3.))
        if state.get('dc', 'none') != 'none':
            from scripts.dc_dot import install_dc
            install_dc(model, state['dc'], probe, native_path(a.arm), rank=state.get('dc_rank', 16))
        model.load_state_dict(state['model'])
        sets = eval_sets(a.quads)
        res = {}
        for cfg in ['base'] + list(a.post):
            if cfg in ('chg0', 'g1', 'chgrow', 'chgmean'):
                model._vpub_state['force'] = cfg
                res[cfg] = measure(model, a.arm, {k: sets[k] for k in a.eval_sets}, tuple(a.depths), a.device)
                model._vpub_state['force'] = None
            elif cfg.startswith('pta'):  # R34 (Codex 04): PTA test-time controls - kappa 0, frozen trace, calibration-mean trace
                mods = getattr(model, '_pta', [])
                if not mods:
                    raise SystemExit('--post pta*: not a PTA checkpoint')
                if cfg == 'ptamean':
                    for mod, mm in zip(mods, pta_means(model, a.arm, sets['calibration'], a.device, max(a.depths))):
                        mod.ev = {'mean': mm}
                elif cfg == 'ptaoff':
                    for mod in mods:
                        mod.ev = {'off': True}
                elif cfg.startswith('ptafrz'):
                    for mod in mods:
                        mod.ev = {'freeze': int(cfg[6:])}
                else:
                    raise SystemExit('unknown PTA control ' + cfg)
                try:
                    res[cfg] = measure(model, a.arm, {k: sets[k] for k in a.eval_sets}, tuple(a.depths), a.device)
                finally:
                    for mod in mods:
                        mod.ev = {}
            elif cfg in ('pcycle', 'pfix5'):
                undo = install_prefix_replay(model, cfg, a.cap)
                res[cfg] = measure(model, a.arm, {k: sets[k] for k in a.eval_sets}, tuple(a.depths), a.device)
                undo()
            elif cfg == 'base':
                res[cfg] = measure(model, a.arm, {k: sets[k] for k in a.eval_sets}, tuple(a.depths), a.device)
            else:
                import scripts.chain_post_cap_eval as pce
                st = dict(t=0, m=a.cap, cfg=cfg, vm={})
                o_r, o_h = model._recur, model.hidden
                pce.install(model, st)
                res[cfg] = measure(model, a.arm, {k: sets[k] for k in a.eval_sets}, tuple(a.depths), a.device)
                model._recur, model.hidden = o_r, o_h
            m = res[cfg][a.eval_sets[0]]
            print('%-9s' % cfg, a.eval_sets[0][:5], ' | '.join('R%s k5-8 %.1f k9-12 %.1f quad9-12 %.1f k1-2 %.1f' % (R, 100 * sum(m[R][str(k)]['pair'] for k in (5, 6, 7, 8)) / 4,
                  100 * sum(m[R][str(k)]['pair'] for k in (9, 10, 11, 12)) / 4,
                  100 * sum((m[R][str(k)]['quad'] or 0) for k in (9, 10, 11, 12)) / 4, 100 * sum(m[R][str(k)]['pair'] for k in (1, 2)) / 2)
                  for R in m), flush=True)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / 'post_eval.json').write_text(json.dumps(dict(run=str(a.eval_run), cap=a.cap, res=res), indent=1) + '\n')
        return
    train(a.arm, a.seed, Path(a.out), a.device, a.steps, tuple(a.r_train), a.batch, tuple(a.depths), a.quads)


if __name__ == '__main__':
    main()
