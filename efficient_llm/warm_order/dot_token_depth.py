"""L227 (user, 13 Dec: "we can return to this branch now"): per-token depth on the current DotPair recipe.

A token that halts after loop k keeps (a) its loop state s_k for T_out / coda, and (b) for every later loop, the exact
input it last fed to each core block, so the keys / values other tokens read from it equal a cache taken at loop k
(copy-through, as docs/LOOP_STOP_20261123.md and the Depth-Adaptive Transformer). Halting decisions use only the token's
own causal state. Compute is logical: halted tokens still pass through the dense kernels and their results are discarded.

Defined for the plain we pair (T_in -> 6 shared core blocks per loop -> T_out -> coda) without per-loop options.
"""
import math

import torch
from torch.nn import functional as F

LOOP_OPTIONS = ('loop_mod', 'loop_mod_attn', 'loop_bank', 'loop_heads', 'loop_layers', 'loop_rows', 'loop_slice_attn',
                'loop_slice_mlp', 't_first', 'highway', 'multires', 'prms', 'cprms', 'core_norm', 'core_order_alt',
                'core_rev_alt', 'sand', 'loop_blocks', 'layerdrop', 'udrop', 'ffn_later', 'qkv_bank', 'masa_loop',
                'masa_core', 'feedback', 'tout_lens', 'traj_out', 'depth_signal', 't_depth', 't_proj', 'full_backprop')


def check_model(model):
    f = model.f
    bad = [k for k in LOOP_OPTIONS if f.get(k)]
    if bad or f.get('t_form') != 'we' or not model.coda or not model.final_t or f.get('s0') == 'zero' \
            or getattr(model, 't_mid', None) is not None or f.get('layout') != 'pair':
        raise ValueError(f'per-token depth is defined for the plain we pair only (options {bad})')


def core_blocks(model):
    return [model.blocks[1], model.blocks[2], *getattr(model, 'core_extra', ())]


@torch.no_grad()
def token_depth_hidden(model, x, kmax, depths=None, decide=None, keep_states=False):
    """Hidden states for per-token depth. depths: (B, T) loop counts in [1, kmax]; or decide(k, s_k) -> (B, T) bool
    "halt now" (called after loops 1..kmax-1; loop kmax always halts). Returns (hidden, used, states): used (B, T) the
    loops each token ran; states the per-loop states s_1..s_kmax of the never-halt run when keep_states (else [])."""
    check_model(model)
    if (depths is None) == (decide is None):
        raise ValueError('give exactly one of depths / decide')
    pos = torch.arange(x.shape[1], device=x.device).expand_as(x)
    e = model.blocks[0](model.embed(x) * math.sqrt(model.c.d), pos, None)
    for block in getattr(model, 'prelude_extra', ()):
        e = block(e, pos, None)
    if getattr(model, 'pre_mlp', None) is not None:
        e = e + model.pre_mlp(model.pre_norm(e))
    s, a = e, model._anchors(e)
    blocks = core_blocks(model)
    caches = [None] * len(blocks)
    active = torch.ones(x.shape, dtype=torch.bool, device=x.device)
    used = torch.zeros(x.shape, dtype=torch.long, device=x.device)
    states = []
    for k in range(1, kmax + 1):
        h = model._tx(0, s, e, a)
        for b, block in enumerate(blocks):
            h_in = h if caches[b] is None else torch.where(active.unsqueeze(-1), h, caches[b])
            caches[b] = h_in
            h = block(h_in, pos, None)
        s = torch.where(active.unsqueeze(-1), h, s)
        used = used + active.long()
        if keep_states:
            states.append(s)
        if k == kmax:
            break
        stop = (depths <= k) if depths is not None else decide(k, s)
        active = active & ~stop
        if not keep_states and not bool(active.any()):
            break
    model._exit_r = int(used.max())
    return model._out(s, e, pos, None, a), used, states


def suffix_losses(model, x, h):
    """Per-token NLL of the scored suffix (as token_losses): (B, T - prefix)."""
    p = model.c.prefix
    hh = model.readout_hidden(h)[:, p - 1:-1]
    y = x[:, p:]
    logits = F.linear(hh.reshape(-1, model.c.d), model.embed.weight).float()
    return F.cross_entropy(logits, y.reshape(-1), reduction='none').reshape_as(y)
