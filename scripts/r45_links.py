"""R45 (council temp/council/R45/, round 3 file 10_claude_round3.md): two cheap cross-token links between loops of the LM
DOT (1, 6, 1), installed by overriding the forward of the core blocks' attention (no hooks; dot_recurrent.py untouched).
Both start bit-identical to the base model (new scale / projection initialised to 0) and leave R = 1 unchanged.

I7 MVR (Markov value relay, 04_author_dcdot.md §2 Idea 1): in pass t >= 2, the values of core block b, head h get
      V~ = V + alpha_{b,h} * rms_D(c_{b,h}^{(t-1)}),    c^{(t)} = A^{(t)} V~^{(t)}   (the head output before o_proj),
  so what a head read in the previous pass travels to the next pass inside attention, around T_in and the last FFN.
  36 parameters (6 blocks x 6 heads, a 2-D table -> AdamW). Test-time modes (env DOT_R45_MODE or model._r45_mode):
    full   the trained relay
    off    alpha -> 0 (base function)
    self   relay rms_D(V^{(t-1)}) (the previous pass's raw values of the same token) instead of the read result c
    frz1   relay c^{(1)} (pass 1's read result) in every pass t >= 2 (Gemini R45/12: the main mechanism control)
    frz3   from pass 4 on, relay c^{(3)} instead of c^{(t-1)} (identical to full up to R = 4: the after-R4 control)
I4 PDV (pair-difference values, 01_codex.md §1): z = the normalised FFN input of the last core block (core_extra[3]) in
  pass t-1; b = 1/2 tanh(W z) per token and head (W: 6 x 768, zero init, Muon). In the FIRST core block (blocks[1]) of
  pass t >= 2 the head values split into halves (u, w) and
      (m, n) = Attention(Q, K, [u, w + b (.) u]),   output = [m, n - b_i m]   =>   n_i - b_i m_i = sum_j A_ij [w_j + (b_j - b_i) u_j]
  (the extra term vanishes on j = i and for constant b). b is computed at use (W applied in pass t), so W learns in the
  first pass of the backprop window too. 4,608 parameters. Modes: full / off (b = 0) / freeze (b from pass-1 z for every
  pass) / source (only + b_j u_j: no subtraction) / dest (only - b_i m_i: values unchanged).
Pass counting lives in one hidden() call; the arms refuse full_backprop (activation checkpointing would re-run passes).
The per-pass state is kept in model._link_state and replaced (never mutated in place) at pass ends, so the loop-dynamics
probes (scripts/r39_contraction.py, r44_sublayer_gain.py) that save / restore it around a re-run stay exact.
"""
import os

import torch
import torch.nn as nn


def _rms_head(x):
    # one fused kernel (the R45 timing showed the fp32 elementwise version cost ~3.7% of the step)
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), eps=1e-6)


_MODES = {'mvr': ('full', 'off', 'self', 'frz1', 'frz3'), 'pdv': ('full', 'off', 'freeze', 'source', 'dest')}


def _mode(model):
    if model.training and torch.is_grad_enabled():
        return 'full'  # review R45: a leftover DOT_R45_MODE must never change what is trained
    m = getattr(model, '_r45_mode', None) or os.environ.get('DOT_R45_MODE', 'full')
    if m not in _MODES[model.r45_kind]:
        raise ValueError(f'R45 {model.r45_kind}: unknown test-time mode {m!r}')
    return m


def _attn_parts(att, x, pos):
    """The base Attention.forward up to attend(): q, k (rotated), v as (B, T, H, D) (efficient_llm/dot_pool/model.py)."""
    b, t, _ = x.shape
    c = att.c
    q = att.q_norm(att.q_proj(x).view(b, t, c.heads, c.head_dim))
    k = att.k_norm(att.k_proj(x).view(b, t, c.kv_heads, c.head_dim))
    v = att.v_proj(x).view(b, t, c.kv_heads, c.head_dim)
    angles = pos.float()[..., None] * att.inv
    angles = torch.cat([angles, angles], -1)[:, :, None, :]
    cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)

    def rotary(z):
        return z * cos + torch.cat([-z[..., c.head_dim // 2:], z[..., :c.head_dim // 2]], -1) * sin
    return rotary(q), rotary(k), v


def _core_list(model):
    return [model.blocks[1], model.blocks[2], *model.core_extra]


def install_r45(model, kind):
    if kind not in ('mvr', 'pdv'):
        raise ValueError(kind)
    if model.f.get('full_backprop'):
        raise ValueError('R45 links count passes; activation checkpointing would re-run them')
    from efficient_llm.dot_pool.model import Attention, attend
    core = _core_list(model)
    if any(type(b.self_attn) is not Attention for b in core):
        raise ValueError('R45 links expect the plain dot_pool Attention in every core block')
    c0 = core[0].self_attn.c
    if c0.kv_heads != c0.heads:
        raise ValueError('R45 links expect MHA (kv_heads == heads)')
    H, D = c0.heads, c0.head_dim
    mod = nn.Module()
    if kind == 'mvr':
        mod.alpha = nn.Parameter(torch.zeros(len(core), H))  # 2-D table, not a module '.weight' -> AdamW (no decay)
    else:
        if D % 2:
            raise ValueError('PDV needs an even head_dim')
        mod.w = nn.Linear(c0.d, H, bias=False)  # module '.weight' -> Muon
        nn.init.zeros_(mod.w.weight)
    model.r45 = mod.to(next(model.parameters()).device)
    model.r45_kind = kind
    st = {}
    model._link_state = st

    def reset():
        st.clear()
        st.update(t=0, c=(), v=(), c1=(), c3=(), z=None, z1=None, cur_c=None, cur_v=None, cur_z=None)
    reset()

    for bi, blk in enumerate(core):
        att = blk.self_attn

        def fwd(x, pos, segments, att=att, bi=bi):
            q, k, v = _attn_parts(att, x, pos)
            t, mode = st['t'], _mode(model)
            in_pass = st['cur_c'] is not None
            if kind == 'mvr':
                if in_pass and t >= 2 and mode != 'off':
                    src = (st['v'] if mode == 'self' else st['c1'] if mode == 'frz1'
                           else st['c3'] if (mode == 'frz3' and t >= 4) else st['c'])
                    rel = _rms_head(src[bi])
                    v_in = torch.addcmul(v, model.r45.alpha[bi].to(v.dtype)[None, None, :, None], rel)
                else:
                    v_in = v
                out = attend(q, k, v_in, segments, att.c.backend)
                if in_pass:
                    st['cur_c'].append(out.view(out.shape[0], out.shape[1], H, D))
                    if mode == 'self':  # the raw values are only needed by the 'self' control
                        st['cur_v'].append(v)
                return att.o_proj(out)
            # PDV: only the first core block changes; z is taken in the last core block (see the FFN hook below)
            if bi == 0 and in_pass and t >= 2 and mode != 'off' and st['z'] is not None:
                z = st['z1'] if mode == 'freeze' else st['z']
                bcoef = (0.5 * torch.tanh(model.r45.w(z).float())).to(v.dtype)[..., None]  # (B, T, H, 1)
                u, w = v[..., :D // 2], v[..., D // 2:]
                if mode != 'dest':
                    w = w + bcoef * u
                out = attend(q, k, torch.cat([u, w], -1), segments, att.c.backend)
                out = out.view(out.shape[0], out.shape[1], H, D)
                m, n = out[..., :D // 2], out[..., D // 2:]
                if mode != 'source':
                    n = n - bcoef * m
                return att.o_proj(torch.cat([m, n], -1).flatten(2))
            return att.o_proj(attend(q, k, v, segments, att.c.backend))
        att.forward = fwd

    if kind == 'pdv':
        last = core[-1]
        orig_norm = last.post_attention_layernorm.forward

        def norm_fwd(x, orig_norm=orig_norm):
            o = orig_norm(x)
            if st['cur_c'] is not None:
                st['cur_z'] = o
            return o
        last.post_attention_layernorm.forward = norm_fwd

    orig_recur, orig_hidden = model._recur, model.hidden

    def rec(*a, **kw):
        st['t'] = st['t'] + 1
        st['cur_c'], st['cur_v'], st['cur_z'] = [], [], None
        try:
            out = orig_recur(*a, **kw)
        finally:
            c_new, v_new, z_new = tuple(st['cur_c']), tuple(st['cur_v']), st['cur_z']
            st['cur_c'] = st['cur_v'] = st['cur_z'] = None
        if kind == 'mvr' and len(c_new) != len(core):  # review R45: a pass that skips / reorders blocks would misalign
            raise RuntimeError(f'R45 mvr: {len(c_new)} core attention calls in a pass, expected {len(core)}')
        if kind == 'pdv' and z_new is None:
            raise RuntimeError('R45 pdv: the last core FFN input was not recorded in this pass')
        st['c'], st['v'] = c_new, v_new  # replaced, not mutated (probes restore shallow copies)
        if st['t'] == 1 and _mode(model) == 'frz1':
            st['c1'] = c_new
        if st['t'] == 3 and _mode(model) == 'frz3':
            st['c3'] = c_new
        st['z'] = z_new
        if st['t'] == 1:
            st['z1'] = z_new
        return out

    def hidden(*a, **kw):
        reset()
        try:
            return orig_hidden(*a, **kw)
        finally:
            reset()
    model._recur, model.hidden = rec, hidden
    return core
