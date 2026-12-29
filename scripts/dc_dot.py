"""DC-DOT (docs/DOT_DRAFT_COMMIT_RECURRENCE_20261226.md): draft / commit phases of the shared core, installed by hooks on
the small DOT of the carry / chain pilots (d256, (1, 2, 1)), without touching dot_recurrent.py.

A forward of R passes runs passes 1..R-1 in the draft phase and pass R in the commit phase (R = 1: commit only). Nothing
depends on the pass index beyond "last or not", so any test depth reuses the trained operators.

kind 'full' (the proposal's dc_diag + dc_lora, both levels at once so a weak modulation cannot hide the idea):
  - per core block and sub-layer (attention, FFN) a phase gain on the input RMSNorm output and a phase gate on the residual
    write (o_proj / down_proj output), all initialised to 1 (AdamW: 2-D tables, not module weights);
  - commit only: LoRA (rank r, B = 0) added to o_proj and down_proj of every core block, a low-rank anchor correction
    a_in + B_e A_e rms(e) and a low-rank state correction s + B_s A_s rms(s) at the commit pass's T_in (Muon: .weight).
kind 'shared' (capacity control): the same LoRA modules and one set of gains / gates, applied at every pass (no phase).
At initialisation both are bit-identical to the base model.

The phase is decided by counting passes inside one hidden() call; activation checkpointing would re-run passes, so the
installer refuses models with full_backprop (the carry pilot's full backprop sets train_steps = (0, R) instead).
"""
import torch
import torch.nn as nn


def _hat(x):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)


class DCParams(nn.Module):
    def __init__(self, d, ff, n_core, kind, rank):
        super().__init__()
        self.kind, self.n_core, self.phases = kind, n_core, (2 if kind == 'full' else 1)
        if kind == 'exit':  # exit-adapter control (docs/DOT_RESEARCH_DIRECTIONS_20261226.md): no gains, LoRA on the coda
            # one coda block; its rank is chosen so the parameter count matches kind 'full' at rank r
            n_full = 2 * (n_core * 2 * 2 * d) + n_core * rank * (2 * d + ff + d) + 2 * (2 * d * rank)
            n_core, rank = 1, max(1, round(n_full / (7 * d + ff)))
        # one tensor per phase (Codex R25): a step at R = 1 leaves the draft tensors without gradients, so AdamW skips
        # them entirely (no step count, no momentum drift); rows = (core block, sub-layer)
        rows = n_core * 2
        self.gain = nn.ParameterList([nn.Parameter(torch.ones(rows, d)) for _ in range(self.phases)])
        self.gate = nn.ParameterList([nn.Parameter(torch.ones(rows, d)) for _ in range(self.phases)])

        def lin(i, o, zero):
            m = nn.Linear(i, o, bias=False)
            if zero:
                nn.init.zeros_(m.weight)
            else:
                nn.init.normal_(m.weight, std=i ** -.5)
            return m
        self.o_A = nn.ModuleList([lin(d, rank, False) for _ in range(n_core)])
        self.o_B = nn.ModuleList([lin(rank, d, True) for _ in range(n_core)])
        self.f_A = nn.ModuleList([lin(ff, rank, False) for _ in range(n_core)])
        self.f_B = nn.ModuleList([lin(rank, d, True) for _ in range(n_core)])
        self.e_A, self.e_B = lin(d, rank, False), lin(rank, d, True)
        self.s_A, self.s_B = lin(d, rank, False), lin(rank, d, True)

    def row(self, ci, sub):
        return ci * 2 + sub


def find_core_blocks(model, probe_x, path, R=3):
    """Core blocks = the blocks that run R times in a forward of R passes."""
    counts = {i: 0 for i in range(len(model.blocks))}
    hs = [b.register_forward_hook(lambda m, i, o, j=j: counts.__setitem__(j, counts[j] + 1)) for j, b in enumerate(model.blocks)]
    try:
        was = model.training
        model.eval()
        model.eval_mode['steps'] = R
        with torch.no_grad():
            model.hidden(probe_x, path)
    finally:
        model.eval_mode.pop('steps', None)
        model.train(was)
        for h in hs:
            h.remove()
    core = [j for j, c in counts.items() if c == R]
    if not core or any(c not in (1, R) for c in counts.values()):
        raise ValueError(f'unexpected block call counts {counts}')
    return core


def core_modules(model, probe_x, path, R=3):
    """The core blocks as modules: model.blocks entries and, on the LM DOT (1, 6, 1), the core_extra blocks, that run R
    times in a forward of R passes (the carry / chain pilots have no core_extra: the same blocks as find_core_blocks)."""
    mods = list(model.blocks) + list(getattr(model, 'core_extra', []))
    counts = [0] * len(mods)
    hs = [b.register_forward_hook(lambda m, i, o, j=j: counts.__setitem__(j, counts[j] + 1)) for j, b in enumerate(mods)]
    try:
        was = model.training
        model.eval()
        model.eval_mode['steps'] = R
        with torch.no_grad():
            model.hidden(probe_x, path)
    finally:
        model.eval_mode.pop('steps', None)
        model.train(was)
        for h in hs:
            h.remove()
    core = [mods[j] for j, c in enumerate(counts) if c == R]
    if not core or any(c not in (1, R) for c in counts):
        raise ValueError(f'unexpected block call counts {counts}')
    return core


def _fuse_core(model, dc, cmods, mode):
    """R43 (Gemini R43/02: the hooks cost ~8% step time at ~0.5% FLOP): the same function as the hooks, with the phase
    gain folded into the RMSNorm weight and the phase gate (+ commit LoRA) folded into the o_proj / down_proj weight,
    W_eff = (W + B A) * gate[:, None], so no extra activation-sized tensor is read or written. The folded weights are
    formed in fp32 outside autocast (the matmul then casts W_eff to bf16 like any linear under autocast)."""
    import torch.nn.functional as F
    from efficient_llm.dot_pool.model import RMSNorm

    for ci, blk in enumerate(cmods):
        # review R43: the fused norm re-implements the plain dot_pool RMSNorm, so refuse any other norm / projection type
        for m in (blk.input_layernorm, blk.post_attention_layernorm):
            if type(m) is not RMSNorm:
                raise ValueError(f'fused DC expects plain RMSNorm, got {type(m).__name__}')
        for m in (blk.self_attn.o_proj, blk.mlp.down_proj):
            if type(m) is not nn.Linear:
                raise ValueError(f'fused DC expects nn.Linear, got {type(m).__name__}')
        for sub, norm in ((0, blk.input_layernorm), (1, blk.post_attention_layernorm)):
            orig = norm.forward

            def norm_fwd(x, norm=norm, orig=orig, ci=ci, sub=sub):
                md = mode()
                if md is None:
                    return orig(x)
                w = norm.weight * dc.gain[md[0]][dc.row(ci, sub)]
                return w * (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)
            norm.forward = norm_fwd
        for sub, lin in ((0, blk.self_attn.o_proj), (1, blk.mlp.down_proj)):
            if lin.bias is not None:
                raise ValueError('fused DC expects bias-free projections')
            orig = lin.forward

            def lin_fwd(x, lin=lin, orig=orig, ci=ci, sub=sub):
                md = mode()
                if md is None:
                    return orig(x)
                with torch.autocast(x.device.type, enabled=False):
                    w = lin.weight.float()
                    if md[1]:
                        A, B = (dc.o_A[ci], dc.o_B[ci]) if sub == 0 else (dc.f_A[ci], dc.f_B[ci])
                        w = w + B.weight.float() @ A.weight.float()
                    w = w * dc.gate[md[0]][dc.row(ci, sub)].float()[:, None]
                if not torch.is_autocast_enabled() and w.dtype != x.dtype:
                    w = w.to(x.dtype)  # review R43: low-precision weights without autocast, as nn.Linear would run
                return F.linear(x, w)
            lin.forward = lin_fwd


def install_dc(model, kind, probe_x, path, rank=16, fused=False):
    """Adds model.dc (registered before the optimizer is built) and the hooks; returns the core block indices.
    fused=True (R43): the same function with the phase tensors folded into the weights (_fuse_core) instead of hooks."""
    if kind not in ('full', 'shared', 'exit'):
        raise ValueError(kind)
    if fused and kind == 'exit':
        raise ValueError('fused: core kinds only')
    if model.f.get('full_backprop'):
        raise ValueError('DC-DOT hooks count passes; activation checkpointing would re-run them')
    core = find_core_blocks(model, probe_x, path)
    cmods = core_modules(model, probe_x, path)  # LM (1, 6, 1): blocks[1], blocks[2] and the four core_extra blocks
    b0 = cmods[0]
    d, ff = b0.self_attn.o_proj.out_features, b0.mlp.down_proj.in_features
    model.dc = DCParams(d, ff, len(cmods), kind, rank).to(next(model.parameters()).device)
    dc = model.dc
    if kind == 'exit':
        return _install_exit(model, dc, core)
    st = {'t': 0, 'R': None, 'mode': None, 'force_draft': False}
    model._dc_state = st

    def mode():
        return st['mode']  # None outside a core pass, else (phase, lora_on)

    if fused:
        _fuse_core(model, dc, cmods, mode)
    for ci, blk in enumerate([] if fused else cmods):

        def norm_hook(m, i, o, ci=ci, sub=0):
            md = mode()
            return o if md is None else o * dc.gain[md[0]][dc.row(ci, sub)].to(o.dtype)

        def proj_hook(m, i, o, ci=ci, sub=0):
            md = mode()
            if md is None:
                return o
            if md[1]:
                A, B = (dc.o_A[ci], dc.o_B[ci]) if sub == 0 else (dc.f_A[ci], dc.f_B[ci])
                o = o + B(A(i[0])).to(o.dtype)
            return o * dc.gate[md[0]][dc.row(ci, sub)].to(o.dtype)
        blk.input_layernorm.register_forward_hook(lambda m, i, o, ci=ci: norm_hook(m, i, o, ci, 0))
        blk.post_attention_layernorm.register_forward_hook(lambda m, i, o, ci=ci: norm_hook(m, i, o, ci, 1))
        blk.self_attn.o_proj.register_forward_hook(lambda m, i, o, ci=ci: proj_hook(m, i, o, ci, 0))
        blk.mlp.down_proj.register_forward_hook(lambda m, i, o, ci=ci: proj_hook(m, i, o, ci, 1))

    orig_recur, orig_hidden = model._recur, model.hidden

    def hidden(x, path=None, **kw):
        drawn = False
        if model.training and torch.is_grad_enabled():
            if model.train_steps is None:  # Gemini R30: draw once and hand the same depth to the base forward
                model.train_steps, drawn = model.sample_steps(0), True
            n, k = model.train_steps
            R = int(n) + int(k)
        else:
            R = int(model.eval_mode.get('steps', model.mean_recurrence))
        st['t'], st['R'] = 0, R
        try:
            return orig_hidden(x, path, **kw)
        finally:
            st['mode'] = None
            if drawn:
                model.train_steps = None

    def rec(s, e, pos, segments, a=None, *args, **kw):
        st['t'] += 1
        commit = st['t'] == st['R'] and not st['force_draft']
        ph = 1 if (dc.kind == 'full' and commit) else 0
        lora = commit if dc.kind == 'full' else True
        if lora:
            if a is None:
                raise ValueError('DC-DOT expects the precomputed anchors')
            # both corrections go into the T_in anchor (Codex R25): T_in = N(s' + a) with s' = rms(s) at pass 1 under sph1,
            # so a state correction added to s itself would be normalised away at pass 1
            a = (a[0] + (dc.e_B(dc.e_A(_hat(e))) + dc.s_B(dc.s_A(_hat(s)))).to(a[0].dtype), *a[1:])
        st['mode'] = (ph, lora)
        try:
            return orig_recur(s, e, pos, segments, a, *args, **kw)
        finally:
            st['mode'] = None
    model._recur, model.hidden = rec, hidden
    return core


def _install_exit(model, dc, core):
    """Exit-adapter control: R plain passes, then LoRA (rank 2r) on o_proj / down_proj of the first coda block and a
    low-rank state / anchor correction at T_out: the same kind of extra computation as the commit pass, applied once
    after the loop instead of inside the shared core. Bit-identical to the base model at initialisation."""
    coda = [j for j in range(max(core) + 1, len(model.blocks))]
    if not coda:
        raise ValueError('no coda block')
    blk = model.blocks[coda[0]]

    def proj_hook(m, i, o, sub):
        A, B = (dc.o_A[0], dc.o_B[0]) if sub == 0 else (dc.f_A[0], dc.f_B[0])
        return o + B(A(i[0])).to(o.dtype)
    blk.self_attn.o_proj.register_forward_hook(lambda m, i, o: proj_hook(m, i, o, 0))
    blk.mlp.down_proj.register_forward_hook(lambda m, i, o: proj_hook(m, i, o, 1))
    orig_out = model._out

    def out(s, e, pos, segments, a=None, *args, **kw):
        if a is None:
            raise ValueError('DC exit expects the precomputed anchors')
        j = len(model.translators) - 1
        a = tuple((x + (dc.e_B(dc.e_A(_hat(e))) + dc.s_B(dc.s_A(_hat(s)))).to(x.dtype)) if i == j else x for i, x in enumerate(a))
        return orig_out(s, e, pos, segments, a, *args, **kw)
    model._out = out
    model._dc_state = {'t': 0, 'R': None, 'mode': None, 'force_draft': False}
    return coda


@torch.no_grad()
def phase_div(model, x, path, R=4, query_pos=None):
    """1 - cos(F_commit(u), F_draft(u)) at pass R (mean over tokens), u = the state entering pass R; and the same for
    the readout logits' argmax agreement is not needed. Runs the forward twice: pass R in commit, then forced draft."""
    st = model._dc_state
    outs = {}
    orig = model._recur

    def grab(tag):
        def rec(*a, **k):
            out = orig(*a, **k)
            if st['t'] == R:
                outs[tag] = out.float()
            return out
        return rec
    was = model.training
    model.eval()
    model.eval_mode['steps'] = R
    try:
        model._recur = grab('commit')
        model.hidden(x, path)
        st['force_draft'] = True
        model._recur = grab('draft')
        model.hidden(x, path)
    finally:
        st['force_draft'] = False
        model._recur = orig
        model.eval_mode.pop('steps', None)
        model.train(was)
    c, d_ = outs['commit'], outs['draft']
    cos = (c * d_).sum(-1) / (c.norm(dim=-1) * d_.norm(dim=-1) + 1e-12)
    if query_pos is None:
        return float((1 - cos).mean())
    return float((1 - cos).mean()), float((1 - cos[:, query_pos]).mean())
