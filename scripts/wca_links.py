"""R52 WCA-DOT (temp/council/R52: 01_gemini design, 03_codex revision, 04 synthesis; user 1 Jan: "hỏi agy về ý tưởng
DOT thứ tự linh hoạt layer rồi thử"): block-budget schedules, a per-block workspace codec, and fixed reordered paths.

Budget M = core block passes per forward (the six core blocks B0..B5 = blocks[1], blocks[2], core_extra[0..3]).
M in {6, 12, 18}: 1 / 2 / 3 full passes (T_in then B0..B5). M = 9: one full pass, T_in, then three blocks along a path
(e.g. (1, 3, 5)). Each training step draws M from the arm's mix (CPU generator seeded by the step, separate from the
data / init RNGs) and a path (same generator) for M = 9; gradient through the last min(2, R) passes (backprop 2).
Codec (kinds a2 / a3p), per block j, rank 32, up matrices zero (identity at init, bit-exact):
    x = w + Dup_j(Ddown_j(rms_norm(w)));  y = B_j(x);  w' = y + (w - x) + Eup_j(Edown_j(y - x))
Kinds: a0 (no codec, M in {6, 12, 18} only), a1 (no codec, M = 9 along 024 / 135), a2 (a1 + codec),
a3p (codec, M = 9 along 024 / 204 / 135 / 315). The mix and paths come from the spec.
Evaluation: model.eval_mode = dict(steps=R) as usual; the last pass follows model._wca_eval_path, eval_mode['wca_path']
('p135'; node_depth_items --cfg ev:wca_path=p135) or the env DOT_WCA_EVAL_PATH ('135') when set, otherwise a full pass.
The eqw2 recipe's pass is h = _tx(0, s, e, a) then the six blocks in order (checked bit-exact against the original
_recur in tests/test_wca_links.py); other recipes are refused.
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class Codec(nn.Module):
    def __init__(self, d, rank):
        super().__init__()
        self.d_down, self.d_up = nn.Linear(d, rank, bias=False), nn.Linear(rank, d, bias=False)
        self.e_down, self.e_up = nn.Linear(d, rank, bias=False), nn.Linear(rank, d, bias=False)
        for m in (self.d_down, self.e_down):
            nn.init.normal_(m.weight, std=d ** -.5)
        for m in (self.d_up, self.e_up):
            nn.init.zeros_(m.weight)


def _path(spec):
    if spec is None:
        return None
    if isinstance(spec, str):
        spec = [int(c) for c in spec.strip()]
    p = tuple(int(j) for j in spec)
    if not p or any(j < 0 or j > 5 for j in p):
        raise ValueError(f'WCA: bad path {spec!r}')
    return p


def install_wca(model, cfg, rank=32):
    kind = cfg['kind']
    if kind not in ('a0', 'a1', 'a2', 'a3p', 'eval'):
        raise ValueError(kind)
    f = model.f
    bad = [k for k in ('multires', 'highway', 'core_norm', 'core_order_alt', 'core_rev_alt', 'qkv_bank', 'loop_blocks',
                       'layerdrop', 'udrop', 'ffn_later', 'sand', 'prms', 'cprms', 't_proj', 'tout_every',
                       'full_backprop', 'feedback') if f.get(k)]
    if bad or getattr(model, 'loop_layers', None) is not None or getattr(model, 'masa_embed', None) is not None:
        raise ValueError(f'WCA supports the plain eqw2-style core only (found {bad})')
    core = (model.blocks[1], model.blocks[2], *model.core_extra)
    if len(core) != 6:
        raise ValueError('WCA expects six core blocks')
    d = model.blocks[1].self_attn.c.d
    use_codec = kind in ('a2', 'a3p')
    if use_codec:
        model.wca = nn.ModuleList([Codec(d, rank) for _ in range(6)]).to(next(model.parameters()).device)
    model.wca_kind = kind
    mix = [(float(p), int(m)) for p, m in cfg.get('mix', [])]
    paths = [_path(p) for p in cfg.get('paths', [])]
    if kind != 'eval':
        if abs(sum(p for p, _ in mix) - 1) > 1e-6 or any(m % 6 not in (0, 3) or m < 6 for _, m in mix):
            raise ValueError(f'WCA: bad mix {mix}')
        if any(m % 6 == 3 for _, m in mix) and not paths:
            raise ValueError('WCA: a half-pass budget needs paths')
    st = dict(t=0, R=None, path=None)
    model._wca_state = st
    model._wca_eval_path = None

    def block_pass(j, h, pos, segments):
        if not use_codec:
            return core[j](h, pos, segments)
        c = model.wca[j]
        dlt = c.d_up(c.d_down(F.rms_norm(h, (h.shape[-1],))))
        x = h + dlt
        y = core[j](x, pos, segments)
        return y - dlt + c.e_up(c.e_down(y - x))  # = y + (h - x) + E(y - x); this form is bit-exact at init in backward too

    orig_recur, orig_hidden, orig_train_loss = model._recur, model.hidden, model.train_loss

    def rec(s, e, pos, segments, a=None, *rest, **kw):
        st['t'] += 1
        last_path = st['path'] if (st['path'] is not None and st['t'] == st['R']) else None
        if last_path is None and not use_codec:
            return orig_recur(s, e, pos, segments, a, *rest, **kw)
        if rest or kw.get('dsig') is not None or kw.get('fb') is not None:
            raise ValueError('WCA: unexpected _recur arguments for the eqw2 recipe')
        h = model._tx(0, s, e, a)
        for j in (last_path if last_path is not None else range(6)):
            h = block_pass(j, h, pos, segments)
        return h

    def hidden(*args, **kw):
        st['t'] = 0
        if model.training and torch.is_grad_enabled() and model.train_steps is not None:
            st['R'] = int(sum(model.train_steps))
        else:
            ev = getattr(model, 'eval_mode', {}) or {}
            st['R'] = int(ev['steps']) if 'steps' in ev else None
            p = model._wca_eval_path or ev.get('wca_path') or os.environ.get('DOT_WCA_EVAL_PATH') or None
            p = str(p).lstrip('p') if p is not None else None  # eval_mode 'wca_path' as 'p024' (node_depth_items --cfg ev:)
            st['path'] = _path(p) if (p and st['R']) else None
        try:
            return orig_hidden(*args, **kw)
        finally:
            st['t'] = 0
            if not model.training:
                st['path'] = None

    def train_loss(x, path, step, total):
        g = torch.Generator().manual_seed(918273 + int(step))
        u, acc, m = float(torch.rand(1, generator=g)), 0., None
        for p, mm in mix:
            acc += p
            if u < acc:
                m = mm
                break
        m = mix[-1][1] if m is None else m
        R = math.ceil(m / 6)
        st['path'] = paths[int(torch.randint(len(paths), (1,), generator=g))] if m % 6 else None
        keep = f.get('depth_mix')
        f['depth_mix'] = [(1.0, R)]  # the trainer's discrete depth mixture: R passes, gradient through the last 2
        model._wca_last_m = m
        try:
            return orig_train_loss(x, path, step, total)
        finally:
            f['depth_mix'] = keep
            st['path'] = None
    model._recur, model.hidden = rec, hidden
    if kind != 'eval':
        if f.get('depth_p1') or int(model.backprop) != 2:
            raise ValueError('WCA arms: depth_p1 off and backprop 2 (the budget mix replaces the depth sampler)')
        model.train_loss = train_loss
    return getattr(model, 'wca', None)
