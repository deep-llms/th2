"""VPub (docs/DOT_RESEARCH_DIRECTIONS_20261226.md, direction 1): preserve published attention values across loops and
refresh them when a dependency changes. Installed by overriding the core attention forward of the small DOT of the
carry / chain pilots (no change to dot_recurrent.py / model.py).

Per core attention layer and pass r (one forward of R passes):
    candidate V_r = W_V(x_r)                         (x_r: the layer's normalised input, as in the base attention)
    P_1 = V_1;   P_r = (1 - g_r) P_(r-1) + g_r V_r   (r >= 2)
    attention_r = attend(Q_r, K_r, P_r)
    g_r = sigmoid(W [features] + b) per token and kv head, W zero-initialised, b = b0 (default 3: g ~ 0.95)
kinds (same architecture and compute; only the gate's features differ):
    vpub     [n(x_r); read_(r-1); |read_(r-1) - read_(r-2)|] (read = the attention output before o_proj, both on the
             read's scale; r = 2: change 0)
    generic  [n(x_r); read_(r-1); |read_(r-1)|]               (no read-change feature; same parameter count; Codex R25)
    perm     as vpub, the read-change feature of an earlier position j(i) ~ U{0..i-1} of the same row (position 0: zero),
             one map per forward shared by all rows (Codex R25: causal, and the same map for the four paired problems)
The pass index is counted per hidden() call (no checkpoint recompute in the pilot: the installer refuses full_backprop).
"""
import torch
import torch.nn as nn

from efficient_llm.dot_pool.model import attend
from scripts.dc_dot import find_core_blocks


EVAL_MAP_SEED = 314159  # the perm control's evaluation map (declared before any result)


def _hat(x):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)


class VPubParams(nn.Module):
    """Gate W (n_core, features, kv_heads) as a plain parameter (no '.weight'): AdamW without weight decay, not Muon
    (Gemini R25: an orthogonalised step on a thin gate matrix saturates the sigmoid, as with the MoE routers)."""
    def __init__(self, d, read_dim, kv_heads, n_core, b0):
        super().__init__()
        self.gate_w = nn.Parameter(torch.zeros(n_core, d + 2 * read_dim, kv_heads))
        self.bias = nn.Parameter(torch.full((n_core, kv_heads), float(b0)))


def install_vpub(model, kind, probe_x, path, b0=3.):
    if kind not in ('vpub', 'generic', 'perm'):
        raise ValueError(kind)
    if model.f.get('full_backprop'):
        raise ValueError('VPub counts passes; activation checkpointing would re-run them')
    core = find_core_blocks(model, probe_x, path)
    c = model.blocks[core[0]].self_attn.c
    d, read_dim = model.blocks[core[0]].self_attn.q_proj.in_features, c.heads * c.head_dim
    model.vpub = VPubParams(d, read_dim, c.kv_heads, len(core), b0).to(next(model.parameters()).device)
    vp = model.vpub
    st = {'t': 0, 'P': {}, 'read1': {}, 'read2': {}, 'perm': None, 'gates': {}, 'record': False, 'draws': 0}
    model._vpub_state = st

    for ci, j in enumerate(core):
        base = model.blocks[j].self_attn

        def fwd(x, pos, segments, _base=base, _ci=ci):
            cc = _base.c
            b, T, _ = x.shape
            q = _base.q_norm(_base.q_proj(x).view(b, T, cc.heads, cc.head_dim))
            k = _base.k_norm(_base.k_proj(x).view(b, T, cc.kv_heads, cc.head_dim))
            v = _base.v_proj(x).view(b, T, cc.kv_heads, cc.head_dim)
            ang = pos.float()[..., None] * _base.inv
            ang = torch.cat([ang, ang], -1)[:, :, None, :]
            cos, sin = ang.cos().to(q.dtype), ang.sin().to(q.dtype)

            def rot(z):
                return z * cos + torch.cat([-z[..., cc.head_dim // 2:], z[..., :cc.head_dim // 2]], -1) * sin
            q, k = rot(q), rot(k)
            t = st['t']
            if t <= 1 or _ci not in st['P']:
                P = v
            else:
                r1 = st['read1'][_ci].float()
                r2 = st['read2'].get(_ci)
                rms1 = torch.sqrt(r1.square().mean(-1, keepdim=True) + 1e-12)
                if kind == 'generic':  # Codex R25: |read| keeps the parameter count, no change signal
                    chg = (r1 / (rms1 + 1e-6)).abs()
                else:
                    # Gemini R25: the change relative to the read's scale, not normalised itself (no noise blow-up once it
                    # settles); r = 2 has no read_0: read_0 := read_1, change 0 (no hidden "r == 2" flag)
                    # author review (R25): the magnitude of the change, |read_(r-1) - read_(r-2)| (a linear gate on the signed
                    # difference is only a two-read affine gate and cannot tell a large change of either sign)
                    chg = (r1 - r2.float()).abs() / (rms1 + 1e-6) if r2 is not None else torch.zeros_like(r1)
                    if kind == 'perm':  # Codex R25: the change signal of an earlier position j(i) < i of the same row
                        chg = chg[:, st['perm']] * st['perm_ok'].to(chg.dtype)[None, :, None]
                if st.get('force') == 'chg0':  # evaluation (Gemini R26 step 0b): the change feature removed at test
                    chg = torch.zeros_like(chg)
                elif st.get('force') == 'chgrow':  # Codex R26: the same feature from an independent problem (another quad:
                    chg = chg.roll(4, dims=0)        # rows come in quads of 4), same pass / layer / position / map
                elif st.get('force') == 'chgmean':  # Codex R26: its mean over the evaluation batch at the same coordinates
                    chg = chg.mean(0, keepdim=True).expand_as(chg)
                feat = torch.cat([_hat(x).float(), r1 / (rms1 + 1e-6), chg], -1)
                g = torch.sigmoid(feat @ vp.gate_w[_ci].float() + vp.bias[_ci].float())[..., None]  # (b, T, kv, 1)
                if st.get('force') == 'g1':  # evaluation: the gate fully open at test (published = candidate values)
                    g = torch.ones_like(g)
                if st['record']:  # per layer and kv head, prefix positions vs the query position (author review)
                    qp = st.get('query_pos')
                    gm = g[..., 0].float()
                    st['gates'].setdefault(t, []).append(dict(
                        layer=_ci, all=gm.mean((0, 1)).tolist(),
                        prefix=gm[:, :qp].mean((0, 1)).tolist() if qp else None,
                        query=gm[:, qp].mean(0).tolist() if qp is not None else None))
                P = ((1 - g) * st['P'][_ci].float() + g * v.float()).to(v.dtype)
            st['P'][_ci] = P
            out = attend(q, k, P, segments, cc.backend)
            if _ci in st['read1']:
                st['read2'][_ci] = st['read1'][_ci]
            st['read1'][_ci] = out
            return _base.o_proj(out)
        base.forward = fwd

    orig_recur, orig_hidden = model._recur, model.hidden

    def hidden(x, path=None, **kw):
        st['t'] = 0
        st['P'], st['read1'], st['read2'] = {}, {}, {}
        if kind == 'perm':  # j(i) ~ U{0..i-1} (position 0: zero signal), one map shared by every row of the forward, so
            # the four paired problems of a quad get the same map. Training: seeded by a training-forward counter (CPU /
            # GPU draw the same). Evaluation (author review): one fixed, replayable map (declared seed EVAL_MAP_SEED + map
            # index), the same for every batch and every R, and the training stream is not advanced
            T = x.shape[1]
            if model.training and torch.is_grad_enabled():
                st['draws'] += 1
                g = torch.Generator().manual_seed(271828 + st['draws'])
            else:
                g = torch.Generator().manual_seed(EVAL_MAP_SEED + int(st.get('eval_map', 0)))
            j = (torch.rand(T, generator=g) * torch.arange(T)).floor().long()
            st['perm'], st['perm_ok'] = j.to(x.device), (torch.arange(T) > 0).to(x.device)
        try:
            return orig_hidden(x, path, **kw)
        finally:
            st['P'], st['read1'], st['read2'] = {}, {}, {}

    def rec(s, e, pos, segments, a=None, *args, **kw):
        st['t'] += 1
        return orig_recur(s, e, pos, segments, a, *args, **kw)
    model._recur, model.hidden = rec, hidden
    return core


@torch.no_grad()
def gate_profile(model, x, path, R=8, query_pos=None):
    """Gate values per pass (r >= 2) on one batch at depth R: per layer and kv head, over all positions, the prefix
    (positions before query_pos) and the query position."""
    st = model._vpub_state
    was = model.training
    model.eval()
    model.eval_mode['steps'] = R
    st['record'], st['gates'], st['query_pos'] = True, {}, query_pos
    try:
        model.hidden(x, path)
    finally:
        st['record'] = False
        model.eval_mode.pop('steps', None)
        model.train(was)
    return {str(t): v for t, v in sorted(st['gates'].items())}
