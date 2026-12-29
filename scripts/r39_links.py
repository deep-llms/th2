"""R39 (council R39: temp/council/R39/01_codex.md, 02_gemini.md): two cheap inter-loop links for the LM DOT (1, 6, 1),
installed by hooks (as scripts/dc_dot.py) so dot_recurrent.py is untouched. Both add only to the T_in anchor of passes
t >= 2 (T_in = N(s' + a), the DC-DOT injection point), start bit-identical to the source model (output matrices zero),
and leave R = 1 unchanged. model._link_off = True switches the injection off (test-time ablation).

SBR (Gemini, Split-Bridge Recurrence): the core runs blocks[1], blocks[2], core_extra[0..3]; m_t = the state after the
  third core block (core_extra[0]) in pass t, s_t = the pass output. Pass t >= 2 adds B A rms(m_{t-1} - s_{t-1}) to its
  anchor (rank 32; A ~ N(0, 1/d), B = 0): the part of the mid-core working state that the second half of the core did not
  keep. 2 x 768 x 32 = 49,152 parameters.
ASM (Codex, antisymmetric segment merge): after pass 1, per token a = P n(s_1), b = Q n(s_1) (32 each), memory
  m_1[i] = causal mean of (a, b) over the 4 positions ending at i. Entering pass t + 1 (t >= 1) with w = 4 * 2^(t - 1):
  L = m_t[i - w], R = m_t[i]; z = a_L * b_R - b_L * a_R (zero when i < w); the anchor gets O n(z); then
  g = sigmoid(G n(s_t)), m_{t+1} = (1 - g) L + g R (R alone when i < w). Segments merged by pass 2 / 3 / 4 / 5 / 6 span
  8 / 16 / 32 / 64 / 128 tokens. P, Q random, G = O = 0. 4 x 768 x 32 = 98,304 parameters. (Rows here hold one example
  each, or packed text; document boundaries are not tracked.)
SVL (Gemini R40 P3, Stormer-Verlet leapfrog, 0 parameters): pass 1 unchanged (s_1, p_1 = 0); pass t >= 2 runs the same
  T_in + core, Delta = core output - T_in output, p_t = p_{t-1} + Delta, s_t = s_{t-1} + p_t (the transition (s, p) ->
  (s', p') has Jacobian determinant 1). model._svl_mode: 'svl' (default), 'cut' (p_t = Delta, test-time ablation),
  'off' (the base update).
All matrices are nn.Linear '.weight' (Muon). The pass counter lives in one hidden() call; the arms have no activation
checkpointing of passes (full_backprop off), so every pass runs once.
"""
import torch
import torch.nn as nn


def _n(x):
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)


def _lin(i, o, zero):
    m = nn.Linear(i, o, bias=False)
    if zero:
        nn.init.zeros_(m.weight)
    else:
        nn.init.normal_(m.weight, std=i ** -.5)
    return m


class SBRParams(nn.Module):
    def __init__(self, d, rank=32):
        super().__init__()
        self.A, self.B = _lin(d, rank, False), _lin(rank, d, True)


class ASMParams(nn.Module):
    def __init__(self, d, k=32):
        super().__init__()
        self.P, self.Q, self.G = _lin(d, k, False), _lin(d, k, False), _lin(d, k, True)
        self.O = _lin(k, d, True)


def _shift(x, w):
    """x[:, i - w] at position i (zeros for i < w), along the sequence dimension 1."""
    if w >= x.shape[1]:
        return torch.zeros_like(x)
    return torch.cat([torch.zeros_like(x[:, :w]), x[:, :-w]], 1)


def _causal_mean(x, n=4):
    c = torch.cumsum(x, 1)
    prev = torch.cat([torch.zeros_like(c[:, :n]), c[:, :-n]], 1) if x.shape[1] > n else torch.zeros_like(c)
    cnt = torch.clamp(torch.arange(1, x.shape[1] + 1, device=x.device), max=n).to(x.dtype)
    return (c - prev) / cnt[None, :, None]


def install_link(model, kind, rank=32):
    if model.f.get('full_backprop'):
        raise ValueError('R39 links count passes; activation checkpointing would re-run them')
    extra = list(getattr(model, 'core_extra', []))
    if kind == 'sbr' and not extra:
        raise ValueError('SBR needs the LM core (core_extra blocks)')
    d = model.c.d
    dev = next(model.parameters()).device
    if kind == 'sbr':
        model.sbr = SBRParams(d, rank).to(dev)
    elif kind == 'asm':
        model.asm = ASMParams(d, rank).to(dev)
    elif kind == 'svl':
        model._svl_mode = 'svl'
    else:
        raise ValueError(kind)
    model._link_off = False
    st = {'t': 0, 'mid': None, 'mem': None}
    model._link_state = st
    if kind == 'sbr':
        extra[0].register_forward_hook(lambda m, i, o: st.__setitem__('mid', o))
    if kind == 'svl':
        model.translators[0].register_forward_hook(lambda m, i, o: st.__setitem__('u', o))
    orig_recur, orig_hidden = model._recur, model.hidden

    def hidden(x, path=None, **kw):
        st['t'], st['mid'], st['mem'], st['p'], st['u'] = 0, None, None, None, None
        try:
            return orig_hidden(x, path, **kw)
        finally:
            st['mid'] = st['mem'] = st['p'] = st['u'] = None

    def rec(s, e, pos, segments, a=None, *args, **kw):
        st['t'] += 1
        t = st['t']
        if kind == 'svl':
            out = orig_recur(s, e, pos, segments, a, *args, **kw)
            mode = model._svl_mode
            if t == 1 or mode == 'off':
                return out
            delta = out - st['u']
            p_ = delta if (st['p'] is None or mode == 'cut') else st['p'] + delta
            st['p'] = p_
            return s + p_
        if t >= 2:
            if a is None:
                raise ValueError('R39 links expect the precomputed anchors')
            if kind == 'sbr':
                corr = model.sbr.B(model.sbr.A(_n(st['mid'] - s).to(s.dtype)))
            else:
                p = model.asm
                if st['mem'] is None:  # entering pass 2: the memory from the pass-1 output
                    ns = _n(s).to(s.dtype)
                    st['mem'] = (_causal_mean(p.P(ns).float()), _causal_mean(p.Q(ns).float()))
                (am, bm), w = st['mem'], 4 * 2 ** (t - 2)
                aL, bL = _shift(am, w), _shift(bm, w)
                ok = (torch.arange(s.shape[1], device=s.device) >= w)[None, :, None]
                z = (aL * bm - bL * am) * ok
                corr = p.O(_n(z).to(s.dtype))
                g = torch.sigmoid(p.G(_n(s).to(s.dtype)).float())
                st['mem'] = (torch.where(ok, (1 - g) * aL + g * am, am), torch.where(ok, (1 - g) * bL + g * bm, bm))
            if not model._link_off:
                a = (a[0] + corr.to(a[0].dtype), *a[1:])
        return orig_recur(s, e, pos, segments, a, *args, **kw)
    model._recur, model.hidden = rec, hidden
    return model
