"""DRA (docs/DOT_ADAPTIVE_REENTRY_ANCHOR_20261231.md, Gemini, user 31 Dec: "chạy ngay"): adaptive re-entry anchor from pass 2.

Pass 1 (sph1) and everything else are unchanged; in pass t >= 2 the T_in anchor a0 = W_in n(e) (precomputed, a[0]) is
re-weighted per token before T_in = N(s_{t-1} + anchor). Features at the start of pass t >= 2 (rho = per-token RMS in fp32):
    s_hat = rms_norm(s_{t-1});  d = (s_{t-1} - u_{t-1}) / rho(s_{t-1})  (u_{t-1} = the core input of pass t-1);
    v = (s_{t-1} - s_{t-2}) / rho(s_{t-1})  (0 at t = 2);
    c = [<s_hat, a0_hat> / d, rho(s_{t-1} - u_{t-1}) / rho(u_{t-1}), log(rho(s_{t-1}) / rho(a0))]
Arms (all start bit-identical to the base: gate logits 0 -> gate 2 sigmoid(0) = 1, B_h = 0):
    V0 static  anchor = 2 sigmoid(beta) (.) a0, beta in R^d                                   (768 params)
    V1 scalar  anchor = tau a0, tau = 2 sigmoid(w_s.s_hat + w_d.d + w_v.v + w_c.c + b)          (2,308)
    V2 channel anchor = g (.) a0, g = 2 sigmoid(B_g (A_s s_hat + A_d d + A_v v) + b_g), rank 32  (99,072)
    V4 handoff anchor = tau a0 + B_h A_h s_hat  (V1 gate + rank-32 handoff, nn.Linear -> Muon)  (51,460)
Gate tensors are plain 2-D / 1-D tables (no '.weight') -> AdamW without decay; V4's A_h, B_h are nn.Linear -> Muon.
Test-time modes (env DOT_DRA_MODE or model._dra_mode; forced 'full' while training with gradients):
    full | off (gate 1, no handoff) | mean (gate replaced by its mean over the batch's tokens, per pass) |
    shuf (gate values permuted across positions within each row, fixed seed)
Pass counting lives in one hidden() call (state in model._link_state, replaced not mutated, as scripts/r45_links.py);
refuses full_backprop (activation checkpointing would re-run passes).
"""
import os

import torch
import torch.nn as nn

_MODES = ('full', 'off', 'mean', 'shuf')


def _rho(x):
    return x.float().square().mean(-1, keepdim=True).add(1e-6).sqrt()


def _hat(x):
    return torch.nn.functional.rms_norm(x.float(), (x.shape[-1],), eps=1e-6)


def install_dra(model, kind, rank=32):
    if kind not in ('v0', 'v1', 'v2', 'v4'):
        raise ValueError(kind)
    if model.f.get('full_backprop'):
        raise ValueError('DRA counts passes; activation checkpointing would re-run them')
    d = model.blocks[1].self_attn.c.d
    mod = nn.Module()
    if kind == 'v0':
        mod.beta = nn.Parameter(torch.zeros(1, d))
    if kind in ('v1', 'v4'):
        mod.w = nn.Parameter(torch.zeros(3, d))      # w_s, w_d, w_v
        mod.wc = nn.Parameter(torch.zeros(1, 4))     # w_c (3) and b
    if kind == 'v2':
        mod.A = nn.Parameter(torch.randn(3, rank, d) * d ** -.5)  # A_s, A_d, A_v (random, AdamW)
        mod.Bg = nn.Parameter(torch.zeros(d, rank))
        mod.bg = nn.Parameter(torch.zeros(1, d))
    if kind == 'v4':
        mod.h_a = nn.Linear(d, rank, bias=False)
        mod.h_b = nn.Linear(rank, d, bias=False)
        nn.init.normal_(mod.h_a.weight, std=d ** -.5)
        nn.init.zeros_(mod.h_b.weight)
    model.dra = mod.to(next(model.parameters()).device)
    model.dra_kind = kind
    st = {}
    model._link_state = st

    def reset():
        st.clear()
        st.update(t=0, prev_s=None, u=None, cur_u=None)
    reset()

    def mode():
        if model.training and torch.is_grad_enabled():
            return 'full'
        m = getattr(model, '_dra_mode', None) or os.environ.get('DOT_DRA_MODE', 'full')
        if m not in _MODES:
            raise ValueError(f'DRA: unknown test-time mode {m!r}')
        return m

    def capture(mod_, args):
        if st['cur_u'] is None and st.get('in_pass'):
            st['cur_u'] = args[0]
    model.blocks[1].register_forward_pre_hook(capture)

    def gate(s, a0, u_prev, s_prev2, t):
        """(gate (B, T, 1 or d), extra (B, T, d) or None) for pass t >= 2."""
        P = model.dra
        if kind == 'v0':
            g = 2 * torch.sigmoid(P.beta.float())
            return g.expand(*s.shape[:-1], -1), None
        rs = _rho(s)
        s_hat = _hat(s)
        dd = (s.float() - u_prev.float()) / rs
        vv = torch.zeros_like(dd) if s_prev2 is None else (s.float() - s_prev2.float()) / rs
        if kind == 'v2':
            z = (torch.einsum('btd,rd->btr', s_hat, P.A[0].float()) + torch.einsum('btd,rd->btr', dd, P.A[1].float())
                 + torch.einsum('btd,rd->btr', vv, P.A[2].float()))
            return 2 * torch.sigmoid(z @ P.Bg.float().t() + P.bg.float()), None
        a_hat = _hat(a0)
        c = torch.cat([(s_hat * a_hat).mean(-1, keepdim=True), _rho(s.float() - u_prev.float()) / _rho(u_prev),
                       torch.log(rs / _rho(a0))], -1)
        logit = (s_hat * P.w[0].float() + dd * P.w[1].float() + vv * P.w[2].float()).sum(-1, keepdim=True) \
            + (c * P.wc[0, :3].float()).sum(-1, keepdim=True) + P.wc[0, 3].float()
        tau = 2 * torch.sigmoid(logit)
        extra = P.h_b(P.h_a(s_hat.to(a0.dtype))) if kind == 'v4' else None
        return tau, extra

    def apply_mode(g, m):
        if m == 'mean':
            return g.mean(dim=(0, 1), keepdim=True).expand_as(g)
        if m == 'shuf':
            gen = torch.Generator(device=g.device).manual_seed(4521 + int(st['t']))
            perm = torch.argsort(torch.rand(g.shape[0], g.shape[1], generator=gen, device=g.device), dim=1)
            return torch.gather(g, 1, perm[..., None].expand_as(g))
        return g

    orig_recur, orig_hidden = model._recur, model.hidden

    def rec(s, e, pos, segments, a=None, *rest, **kw):
        st['t'] = st['t'] + 1
        t, m = st['t'], mode()
        if t >= 2 and m != 'off':
            if a is None or st['u'] is None:
                raise ValueError('DRA expects the precomputed anchors and the previous pass core input')
            g, extra = gate(s, a[0], st['u'], st['prev_s'] if t >= 3 else None, t)  # v = 0 at t = 2 (spec 3.1)
            if kind != 'v0':
                g = apply_mode(g, m)
            hold = getattr(model, '_dra_hold', None)  # eval-only (scripts/dra_hold_g.py): use a given gate at pass t
            if hold is not None and t in hold:
                g = hold[t]
            anc = (g * a[0].float()).to(a[0].dtype)
            if extra is not None:
                anc = anc + extra.to(anc.dtype)
            rec_list = getattr(model, '_dra_record', None)  # eval-only statistics (scripts/dra_tau_stats.py)
            if rec_list is not None:
                rec_list.append(dict(t=t, g=g.detach().float(), extra_ratio=None if extra is None else
                                     (_rho(extra) / _rho(g * a[0].float())).detach()))
            a = (anc, *a[1:])
        st['cur_u'], st['in_pass'] = None, True
        try:
            out = orig_recur(s, e, pos, segments, a, *rest, **kw)
        finally:
            u_new = st['cur_u']
            st['in_pass'], st['cur_u'] = False, None
        if u_new is None:
            raise RuntimeError('DRA: the first core block input was not captured in this pass')
        st['prev_s'], st['u'] = s, u_new  # replaced, not mutated (probes restore shallow copies)
        return out

    def hidden(*args, **kw):
        reset()
        try:
            return orig_hidden(*args, **kw)
        finally:
            reset()
    model._recur, model.hidden = rec, hidden
    return model.dra
