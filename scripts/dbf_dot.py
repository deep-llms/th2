"""DBF-DOT (council R31, Gemini 02 design 1): dual-bus within-pass sub-layer fork, installed by hooks.

Inside one pass of the shared core, every sub-layer m (attention, FFN of each core block, M = 2 x core blocks) writes its
output delta_m twice:
  hand-off bus  h_{m+1}  = h_m  + alpha_m * delta_m   (the ordinary residual stream; its end s_tr goes to the next pass)
  exit bus      c_{m+1}  = c_m  + beta_m  * delta_m   (c_0 = h_0 = the core input u_t; its end s_cm goes to T_out)
alpha_m, beta_m in R^d start at 1 (AdamW tables, no weight decay). A forward of R passes hands s_tr from pass t to pass
t + 1 and reads out s_cm of pass R. Every depth shares one trajectory (s_tr does not depend on R), there is no pass
counter, and at initialisation both buses equal the base residual stream bit for bit (the exit bus repeats the stream's
additions in the same order and dtype).
kind 'shared' (control, Gemini 02): beta tied to alpha, i.e. one per-sub-layer gate (LayerScale-like) on both exits.
"""
import torch
import torch.nn as nn

from scripts.dc_dot import core_modules


class DBFParams(nn.Module):
    def __init__(self, d, n_core, kind):
        super().__init__()
        self.kind = kind
        self.alpha = nn.Parameter(torch.ones(2 * n_core, d))
        self.beta = nn.Parameter(torch.ones(2 * n_core, d)) if kind == 'dbf' else None


def install_dbf(model, kind, probe_x, path):
    if kind not in ('dbf', 'shared'):
        raise ValueError(kind)
    if model.f.get('full_backprop'):
        raise ValueError('DBF-DOT counts passes; activation checkpointing would re-run them')
    cmods = core_modules(model, probe_x, path)
    if any(('norm_2' in b._modules) or ('norm_4' in b._modules) for b in cmods):
        raise ValueError('DBF-DOT expects plain residual blocks (no sandwich norms)')
    d = cmods[0].self_attn.o_proj.out_features
    model.dbf = DBFParams(d, len(cmods), kind).to(next(model.parameters()).device)
    p = model.dbf
    st = {'t': 0, 'R': None, 'c': None}
    model._dbf_state = st

    def first_in(m, args):
        if st['t'] == st['R']:
            st['c'] = args[0]  # the last pass's core input u_R (T_in output): the exit bus starts here
        return None
    cmods[0].register_forward_pre_hook(first_in)

    for ci, blk in enumerate(cmods):
        def sub_hook(m, i, o, row):
            if p.beta is not None and st['c'] is not None and st['t'] == st['R']:  # Codex R31: the exit bus only at the
                st['c'] = st['c'] + p.beta[row].to(o.dtype) * o                     # last pass (the only one read out)
            return p.alpha[row].to(o.dtype) * o
        blk.self_attn.register_forward_hook(lambda m, i, o, row=2 * ci: sub_hook(m, i, o, row))
        blk.mlp.register_forward_hook(lambda m, i, o, row=2 * ci + 1: sub_hook(m, i, o, row))

    orig_recur, orig_hidden = model._recur, model.hidden

    def hidden(x, path=None, **kw):
        drawn = False
        if model.training and torch.is_grad_enabled():
            if model.train_steps is None:  # draw once and hand the same depth to the base forward
                model.train_steps, drawn = model.sample_steps(0), True
            n, k = model.train_steps
            R = int(n) + int(k)
        else:
            R = int(model.eval_mode.get('steps', model.mean_recurrence))
        st['t'], st['R'], st['c'] = 0, R, None
        try:
            return orig_hidden(x, path, **kw)
        finally:
            st['c'] = None
            if drawn:
                model.train_steps = None

    def rec(s, e, pos, segments, a=None, *args, **kw):
        st['t'] += 1
        out = orig_recur(s, e, pos, segments, a, *args, **kw)
        c, st['c'] = st['c'], None
        if p.beta is not None and st['t'] == st['R']:
            if c is None or c.shape != out.shape:
                raise RuntimeError('DBF-DOT: the exit bus was not built in this pass')
            if st.get('probe'):
                st['pair'] = (out.detach(), c.detach())
            return c.to(out.dtype)  # the readout (T_out) reads the exit bus of the last pass
        return out
    model._recur, model.hidden = rec, hidden
    return cmods


@torch.no_grad()
def bus_div(model, x, path, R=4):
    """Mechanism probe (Gemini R31): 1 - cos(s_tr, s_cm) of the last pass at depth R (mean over tokens), and the RMS
    gap |alpha - beta| per sub-layer row."""
    if model.dbf.beta is None:
        return None
    st, was = model._dbf_state, model.training
    model.eval()
    model.eval_mode['steps'] = R
    st['probe'] = True
    try:
        model.hidden(x, path)
        tr, cm = st.pop('pair')
    finally:
        st['probe'] = False
        model.eval_mode.pop('steps', None)
        model.train(was)
    cos = torch.nn.functional.cosine_similarity(tr.float(), cm.float(), dim=-1)
    gap = (model.dbf.alpha - model.dbf.beta).float().square().mean(-1).sqrt().tolist()
    return dict(R=R, one_minus_cos=float(1 - cos.mean()), alpha_beta_rms=gap)
