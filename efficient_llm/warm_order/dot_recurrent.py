"""L24 (27 Nov 2026): recurrent DOT, a fair recurrent-depth counterpart of Huginn (docs/FULL_LOOPED_METHODS_20261126.md).

    e = B0(sqrt(d) embed(x));  s = e
    r times:  s = B1(T1(s));  s = B2(T2(s))          (a 2-block core shared over recurrences)
    h = T_out(s) -> DOT head FFN -> tied unembedding

Same three attention blocks, head FFN and per-recipient translators as DOT d8, but one block runs once before the loop
and two blocks recur (Huginn's core size). Each translator T (one per recipient B1, B2, head; shared over recurrences) is
a narrow SwiGLU MLP with a residual and the DOT-native RMSNorm on its output:
    T(s)    = norm_out(s + MLP(norm_in(s)))                       direction A (only the training recipe changes)
    T(s, e) = norm_out(s + MLP([norm_in(s), norm_e(e)]))          direction B, inject=True (T also sees the prelude e)
    T(s)    = norm_out(s)                                         control C, t='norm' (no MLP)
The recurrence count is drawn exactly as Huginn draws it (HuginnLM.sample_steps: Poisson-lognormal with mean
`mean_recurrence`, one CPU seed per optimizer step) with the same truncated backprop (gradients through the last
`backprop` recurrences), so the two models see the same depth sequence and the same training compute per recurrence
layout. Not taken from Huginn: random s0, the concat adapter (direction A), sandwich blocks, ELLISAdam.
"""
from contextlib import nullcontext
import math
import types

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from efficient_llm.dot_pool.model import RMSNorm
from .embedding_anchor import EmbeddingAnchor
from .full_methods import HuginnLM



# Code review round 2, F10 (12 Dec 2026): the vendored Parcae MuonAdamW (kept byte-identical to the official file, pinned
# in SHA256SUMS) treats a missing gradient as zero, and the orthogonalised momentum still has full size - an unused matrix
# took a full-LR "ghost step" along its old momentum. Our DOT optimizer skips such matrices instead (as AdamW and
# torch.optim do): weight, momentum and second moment unchanged that step. Groups in which every matrix has a gradient
# (every main DOT arm) step exactly as before. False restores the vendored behaviour (runs launched before 12 Dec 12:00 SGT).
SKIP_NONE_GRAD = True


def muon_skip_none(base):
    """A subclass of the vendored MuonAdamW whose Muon step leaves gradient-less matrices untouched (F10)."""
    class SkipNoneGrad(base):
        @torch.no_grad()
        def _muon(self, group):
            params = group['params']
            dead = [i for i, p in enumerate(params) if p.grad is None] if SKIP_NONE_GRAD else []
            if not dead:
                return super()._muon(group)
            if len(dead) == len(params):
                return
            s = self.state[params[0]]
            kept = [(params[i].detach().clone(), s['m'][i].clone() if 'm' in s else None,
                     s['v'][i].clone() if 'v' in s else None) for i in dead]
            super()._muon(group)
            s = self.state[params[0]]
            for i, (w, m_i, v_i) in zip(dead, kept):
                params[i].copy_(w)
                s['m'][i].copy_(m_i) if m_i is not None else s['m'][i].zero_()
                s['v'][i].copy_(v_i) if v_i is not None else s['v'][i].zero_()
    return SkipNoneGrad


def _bo_norm(x, eps=1e-6):
    """Parameter-free RMS normalisation (the Norm of Chen et al.'s boundary operator), computed in float32."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _anchored_attention_forward(self, x, pos, segments):
    """L251: the plain Attention.forward with the prelude anchor terms (set per forward by DotPair._anc_set) added to the
    key / value projections before k_norm and RoPE; the same ops as Attention.forward otherwise (_attend_heads)."""
    q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
    add = self.__dict__.get('_anc_add') or {}
    if 'k' in add:
        k = k + add['k'].to(k.dtype)
    if 'v' in add:
        v = v + add['v'].to(v.dtype)
    return self.o_proj(_attend_heads(self, x, q, k, v, pos, segments))


class ReLU2MLP(nn.Module):
    """Parcae's FFN (their BaseMLP with nonlin ReLU2): down(relu(up(x))^2); two maps, no gate."""

    def __init__(self, d, ff):
        super().__init__()
        self.up_proj = nn.Linear(d, ff, bias=False)
        self.down_proj = nn.Linear(ff, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.relu(self.up_proj(x)).square())


class LoopModMLP(nn.Module):
    """L145 (user, 5 Dec, direction B: "a layer that changes the core's weights", few parameters, no slowdown).
    Wraps a core block's SwiGLU FFN, down(silu(g) * u) with g = W_gate x, u = W_up x, x the FFN's normalized input, and
    changes the weights per token and per loop r (set by the recurrence before the block runs). Both kinds act before
    the nonlinearity, the only place where a weight change is not the same as a translator on the activations
    (W (R x) = (W R) x). Dense matmuls and elementwise ops only (no gathers of weights).

    kind 'lora' (B2): g = W_gate x + B (c * A x). A bank of k rank-q adapters (A: d -> k q, B: k q -> ff, zero init, so
    the model starts as DOT); c keeps the top-`top` adapters of the router logits W_r x + E[r] (softmax over those) and
    zeros the rest. use_state / use_loop drop the token or the loop term (controls); balance: Switch load balancing.

    kind 'signsoft' (B3 soft, L145b): the probability-weighted mixture of the k reflected FFNs, which is exact and cheap:
    sum_v p_v silu(D_v g) = silu(g) - q * g with q = p @ [D_v = -1] (silu(-z) = silu(z) - z), one (k x ff) matmul.

    kind 'sign' (B3): each token picks one of k reflections D_v of the FFN neuron basis (D_0 = I, the others fixed
    random +-1). W_down D (silu(D g) * D u) = W_down (silu(D g) * u) since D D = I, so the choice flips the gate's
    pre-activation of half the neurons (no parameters but the router). Router W_r x + E[r] + prior on D_0, argmax; the
    output is scaled by p / p.detach() (exactly 1 in the forward: the model starts as DOT; the router gets the gradient
    of the chosen variant's scale)."""

    def __init__(self, base, d, ff, kind, k, rank=4, top=2, use_state=True, use_loop=True, rmax=33, balance=.01,
                 prior=3., seed=0):
        super().__init__()
        if kind not in ('lora', 'sign', 'signsoft') or not (use_state or use_loop):
            raise ValueError('loop_mod kind is lora, sign or signsoft, with the token and / or the loop term')
        self.base, self.kind, self.k, self.top = base, kind, int(k), int(top)
        self.use_state, self.use_loop, self.balance, self.prior = use_state, use_loop, float(balance), float(prior)
        self.loop = 1  # the recurrence index (1-based), set by DotPair._recur
        self.aux = []
        self.router = nn.Linear(d, self.k, bias=False) if use_state else None
        if self.router is not None:
            nn.init.normal_(self.router.weight, std=.02)
        # loop term: a learned row per recurrence ('embed' in the name: AdamW, as Parcae groups embeddings); a loop-only
        # router starts from random rows (zero rows would tie every loop to the same adapters)
        self.loop_embed = nn.Parameter(torch.randn(rmax, self.k) * (1. if not use_state else 0.)) if use_loop else None
        if kind == 'lora':
            if not 1 <= self.top <= self.k:
                raise ValueError('top must be in 1..k')
            self.rank = int(rank)
            self.mod_a = nn.Linear(d, self.k * self.rank, bias=False)
            self.mod_b = nn.Linear(self.k * self.rank, ff, bias=False)
            nn.init.normal_(self.mod_a.weight, std=.02)
            nn.init.zeros_(self.mod_b.weight)
        else:  # sign / signsoft
            g = torch.Generator().manual_seed(20261205 + int(seed))
            signs = torch.ones(self.k, ff)
            signs[1:] = torch.randint(0, 2, (self.k - 1, ff), generator=g).float() * 2 - 1
            self.register_buffer('signs', signs)

    def _logits(self, x):
        with torch.autocast(x.device.type, enabled=False):  # router in float32 (also under bf16 autocast)
            return self._logits32(x)

    def _logits32(self, x):
        logits = 0.
        if self.router is not None:
            logits = F.rms_norm(x.float(), (x.shape[-1],), eps=1e-6) @ self.router.weight.float().t()
        if self.loop_embed is not None:
            row = self.loop_embed[min(int(self.loop), self.loop_embed.shape[0] - 1)].float()
            logits = logits + (row if self.router is not None else row.expand(*x.shape[:-1], self.k))
        if self.kind in ('sign', 'signsoft') and self.prior:
            logits = logits + self.prior * F.one_hot(torch.tensor(0, device=x.device), self.k).float()
        return logits

    def _balance(self, probs, chosen):
        if self.balance and self.training and torch.is_grad_enabled():
            frac = chosen.reshape(-1, self.k).float().mean(0) / chosen.reshape(-1, self.k).sum(-1).float().mean()
            self.aux.append(self.balance * self.k * (frac.detach() * probs.reshape(-1, self.k).mean(0)).sum())

    def forward(self, x):
        m = self.base
        g, u = m.gate_proj(x), m.up_proj(x)
        logits = self._logits(x)
        probs = torch.softmax(logits, -1)
        if self.kind == 'lora':
            top_v, top_i = logits.topk(self.top, -1)
            w = torch.zeros_like(logits).scatter(-1, top_i, torch.softmax(top_v, -1))
            self._balance(probs, torch.zeros_like(logits).scatter(-1, top_i, 1.))
            c = w.to(x.dtype).repeat_interleave(self.rank, -1)
            g = g + self.mod_b(c * self.mod_a(x))
            return m.down_proj(F.silu(g) * u)
        if self.kind == 'signsoft':  # L145b: the exact mixture over the reflections (sum_v p_v silu(D_v g) = silu(g) - q g)
            q = probs @ self.signs.lt(0).float()  # q_i = probability mass on the reflections that flip neuron i
            return m.down_proj((F.silu(g) - q.to(g.dtype) * g) * u)
        choice = logits.argmax(-1)
        self._balance(probs, F.one_hot(choice, self.k))
        p = probs.gather(-1, choice.unsqueeze(-1))
        out = m.down_proj(F.silu(g * self.signs[choice].to(g.dtype)) * u)
        return out * (p / p.detach()).to(out.dtype)

    def pop_aux(self):
        aux, self.aux = self.aux, []
        return aux


def _pta_first_eager(g, u, eta):
    sg = torch.sigmoid(g)
    return g * sg * u, eta * sg


def _pta_mid_eager(g, u, m, kappa, eta):
    gt = g - kappa * m
    sg = torch.sigmoid(gt)
    return gt * sg * u, m + eta * (sg - m)


def _pta_last_eager(g, u, m, kappa):
    gt = g - kappa * m
    return gt * torch.sigmoid(gt) * u


_PTA_FNS = {}


def _pta_compiled(name, fn):
    if name not in _PTA_FNS:  # compiled on first use (training only), so imports and CPU tests stay eager-cheap
        _PTA_FNS[name] = torch.compile(fn, dynamic=None)
    return _PTA_FNS[name]


def _pta_first():
    return _pta_compiled('first', _pta_first_eager)


def _pta_mid():
    return _pta_compiled('mid', _pta_mid_eager)


def _pta_last():
    return _pta_compiled('last', _pta_last_eager)


class PTAMLP(nn.Module):
    """R34 PTA-DOT (Gemini R34 02; agreed by Codex 04 / Claude 03): a phasic-tonic adaptive threshold on a core SwiGLU
    FFN. Pass 1 is the plain FFN, down(silu(g) * u) with g = W_gate x. Pass t >= 2 shifts the gate's pre-activation by
    a per-neuron trace of this token's earlier gate openings in the same block:
        g~_t = g_t - kappa * m_t,  kappa = kmax tanh(theta)  (theta in R^ff, zero init: the model starts as DOT),
        m_{t+1} = (1 - eta) m_t + eta sigmoid(g~_t),  m_1 = 0,
    eta a fixed geometric bank over the neurons from eta_max to eta_min (no parameters). The trace keeps its graph
    inside the backprop window (Codex 04) and is not written after the last pass (R set by hidden via reset; the loop
    index arrives through loop_mods). No activation checkpointing (a recomputed pass would read a later trace).
    ev (evaluation only): {'off': True} kappa = 0; {'freeze': f} m stops changing from pass f on (m_t = m_f, t >= f);
    {'mean': {t: tensor(ff)}} a calibration mean trace per pass replaces the token's own (the 'hidden clock' control)."""

    def __init__(self, base, ff, kmax=1.5, eta_max=.65, eta_min=.18, fuse=True):
        super().__init__()
        self.base, self.kmax, self.loop, self.R = base, float(kmax), 1, None
        self.fuse = bool(fuse)  # training: the element-wise part as one compiled kernel per pass kind (same function)
        self.pta_theta = nn.Parameter(torch.zeros(ff))
        j = torch.arange(ff, dtype=torch.float32)
        self.register_buffer('pta_eta', float(eta_max) * (float(eta_min) / float(eta_max)) ** (j / max(ff - 1, 1)),
                             persistent=False)
        self._m, self.ev = None, {}

    def pop_aux(self):  # listed in loop_mods for the recurrence index; no auxiliary loss
        return []

    def reset(self, R):
        self._m, self.R = None, int(R)

    def forward(self, x):
        b = self.base
        g, u = b.gate_proj(x), b.up_proj(x)
        t = int(self.loop or 1)
        m = None if t == 1 else self._m
        mean = self.ev.get('mean')
        if mean is not None and t >= 2:
            m = mean.get(t, mean[max(mean)]).to(device=g.device, dtype=g.dtype)
        if self.fuse and g.is_cuda and self.training and not self.ev and self.R is not None and self.R > 1:
            eta = self.pta_eta.to(g.dtype)
            if m is None:  # pass 1 of a multi-pass forward: plain output, first trace
                h, self._m = _pta_first()(g, u, eta)
                return b.down_proj(h)
            kappa = (self.kmax * torch.tanh(self.pta_theta)).to(g.dtype)
            if t >= self.R:
                self._m = None
                return b.down_proj(_pta_last()(g, u, m, kappa))
            h, self._m = _pta_mid()(g, u, m, kappa, eta)
            return b.down_proj(h)
        if m is not None and not self.ev.get('off'):
            g = g - (self.kmax * torch.tanh(self.pta_theta)).to(g.dtype) * m
        if self.R is not None and t >= self.R:
            self._m = None  # the last pass: no trace for a pass that never runs
        elif m is not None and self.ev.get('freeze') is not None and t >= int(self.ev['freeze']):
            self._m = m
        else:
            sg = torch.sigmoid(g)
            eta = self.pta_eta.to(g.dtype)
            self._m = eta * sg if m is None else m + eta * (sg - m)
        return b.down_proj(F.silu(g) * u)


class _SwiGLUExpert(nn.Module):
    """A SwiGLU FFN expert d -> h -> d (the standard expert type), weights N(0, 0.02) as OLMoE."""

    def __init__(self, d, h):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _LoRAExpert(nn.Module):
    """A low-rank expert B A x (MoLoRA / LoRAMoE): A N(0, 0.02), B zero (the LoRA init)."""

    def __init__(self, d, r):
        super().__init__()
        self.lora_a, self.lora_b = nn.Linear(d, r, bias=False), nn.Linear(r, d, bias=False)

    def forward(self, x):
        return self.lora_b(self.lora_a(x))


class _RowGather(torch.autograd.Function):
    """rows = src[idx] for an injective idx (no repeated row): the backward writes each gradient row back with
    index_copy (no atomic add, unlike index_select's generic backward)."""

    @staticmethod
    def forward(ctx, src, idx):
        ctx.save_for_backward(idx)
        ctx.n = src.shape[0]
        return src.index_select(0, idx)

    @staticmethod
    def backward(ctx, g):
        idx, = ctx.saved_tensors
        return g.new_zeros(ctx.n, g.shape[-1]).index_copy_(0, idx, g), None


class _MoEFFN(nn.Module):
    """L243: a block's FFN as the standard sparse MoE - experts and router read the block's normalised FFN input."""

    def __init__(self, moe):
        super().__init__()
        self.moe = moe

    def forward(self, x):
        return self.moe(x, x)


class _StackExperts(torch.autograd.Function):
    """torch.stack of E same-shape expert matrices (optionally transposed). Backward: the stacked gradient goes into
    one fp32 buffer per projection whose slices are assigned as the experts' .grad (later calls in the same step
    find it as w.grad._base and add into it); autograd gets None for the experts, so no per-expert AccumulateGrad copy
    runs. The buffer is held only by the experts' .grad (zero_grad(set_to_none=True) frees it); one cast-and-copy.
    Review OPT-2: an expert that received no token in the whole step gets its zero .grad set back to None by
    SparseTMoE.release_empty_experts() after the backward (the fit calls it before clipping, where the step syncs
    anyway), so muon_skip_none / F10 leaves it untouched as with the sorted dispatch - no host read in the forward
    or the backward (a per-call pinned flag cost ~1.6 ms per OLMoE-T call on the B200: dropped)."""

    @staticmethod
    def forward(ctx, transpose, *ws):
        ctx.transpose, ctx.ws = transpose, ws
        return torch.stack([w.t() if transpose else w for w in ws])

    @staticmethod
    def backward(ctx, g):
        ws = ctx.ws
        dt = ws[0].dtype
        gt = g.transpose(1, 2) if ctx.transpose else g  # (E, out, in): the parameters' layout
        buf = next((w.grad._base for w in ws if w.grad is not None and w.grad._base is not None), None)
        linked = buf is not None and buf.shape == gt.shape and buf.device == gt.device and buf.dtype == dt and all(
            w.grad is not None and w.grad._base is buf and w.grad.data_ptr() == buf[e].data_ptr()
            for e, w in enumerate(ws))
        if linked:  # a later call in the same step (route s, a core-block MoE at r >= 2, ...)
            buf.add_(gt)
        else:
            old = [w.grad for w in ws]
            buf = gt.to(dtype=dt, memory_format=torch.contiguous_format, copy=True)
            for e, w in enumerate(ws):
                if old[e] is not None:
                    buf[e].add_(old[e])
                w.grad = buf[e]
        return (None,) + (None,) * len(ws)


class _PairExpand(torch.autograd.Function):
    """rows = x[order // top]: each token row copied to its top-k (token, slot) pairs in expert-sorted order. The
    backward puts the pair gradients back in pair order (a permutation gather with inv = order^-1) and sums the top-k
    rows of each token - no atomic add (index_select's generic backward would use index_add)."""

    @staticmethod
    def forward(ctx, x, order, inv, top):
        ctx.save_for_backward(inv)
        ctx.top = top
        return x.index_select(0, torch.div(order, top, rounding_mode='floor'))

    @staticmethod
    def backward(ctx, g):
        inv, = ctx.saved_tensors
        return g.index_select(0, inv).view(-1, ctx.top, g.shape[-1]).sum(1), None, None, None


class SparseTMoE(nn.Module):
    """L231 / L232 (user, 13 Dec: "phải theo MoE chuẩn ... mọi thứ theo best practice"): a standard sparse top-k MoE on
    a DOT translator's injection (in place of W, or next to W kept as a shared expert, DeepSeekMoE style).

    Mechanics ported from transformers' MixtralSparseMoeBlock / load_balancing_loss_func (4.57.3) plus the ST-MoE
    router z-loss (Zoph et al. 2022): router logits = Linear(d, E)(z) in float32 on the normalised layer input;
    probs = softmax over all E; top-k per token; top-2+: gates renormalised over the chosen experts (Mixtral);
    top-1: gate = its probability (Switch); dropless dispatch; load-balance loss = alpha * E * sum_e (share of top-k
    assignments to e) * (mean probability of e) [HF form], alpha 0.01; z-loss = beta * mean(logsumexp(logits)^2),
    beta 1e-3. Experts: 'linear' d x d, 'swiglu' d -> h -> d, or 'lora' rank r; every weight N(0, 0.02) (LoRA B zero)
    and 2-D, so the vendored grouping trains experts and router with Muon, like W. Aux losses are collected only on
    recurrences with gradient (pop_aux). Running load / entropy are buffers, logged by router_stats()."""

    def __init__(self, d, n_experts=8, top=2, balance=.01, zloss=1e-3, kind='linear', hidden=None, rank=None):
        super().__init__()
        self.E, self.top, self.balance, self.zloss, self.kind = int(n_experts), int(top), float(balance), float(zloss), kind
        self.dispatch = 'loop'  # 'sorted': the same mixture with one host sync per call (speed only; set by the arm)
        self.lb_norm = False  # review M4 (set by std2): balance loss with f_e normalised by top
        self.renorm = True  # top-k gates renormalised to sum 1 (Mixtral); False: raw softmax gates (OLMoE)
        if not 1 <= self.top <= self.E:
            raise ValueError('top must be in 1..E')
        self.router = nn.Linear(d, self.E, bias=False)
        if kind == 'linear':
            self.experts = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(self.E))
        elif kind == 'swiglu':
            self.experts = nn.ModuleList(_SwiGLUExpert(d, int(hidden)) for _ in range(self.E))
        elif kind == 'lora':
            self.experts = nn.ModuleList(_LoRAExpert(d, int(rank)) for _ in range(self.E))
        else:
            raise ValueError('expert kind is linear, swiglu or lora')
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        if kind == 'lora':
            for ex in self.experts:
                nn.init.zeros_(ex.lora_b.weight)
        self.register_buffer('load_ema', torch.full((self.E,), 1. / self.E))
        self.register_buffer('entropy_ema', torch.ones(()))
        self.register_buffer('aux_ema', torch.zeros(()))
        self.aux = []

    def forward(self, x, z):
        """x: the experts' input (B, T, d); z: the router's input (B, T, d), already normalised. Returns (B, T, d)."""
        B, T, d = x.shape
        with torch.autocast(x.device.type, enabled=False):  # router in float32 (also under bf16 autocast)
            logits = z.reshape(-1, d).float() @ self.router.weight.float().t()
        probs = torch.softmax(logits, -1)
        gate, idx = probs.topk(self.top, -1)
        if self.top > 1 and self.renorm:  # Mixtral renormalises the top-k gates; OLMoE does not (norm_topk_prob False)
            gate = gate / gate.sum(-1, keepdim=True)
        xf = x.reshape(-1, d)
        # per-expert token counts, once per call (follow-up review 4: recorded for the step before any dispatch or
        # fallback; reused by the balance loss and the dispatch)
        counts = torch.bincount(idx.reshape(-1), minlength=self.E)
        if self.training and torch.is_grad_enabled():
            prev = self.__dict__.get('_step_counts')
            self.__dict__['_step_counts'] = counts.clone() if prev is None else prev + counts
        cdt = torch.get_autocast_dtype(xf.device.type) if torch.is_autocast_enabled(xf.device.type) else xf.dtype
        if self.dispatch == 'grouped' and xf.is_cuda and cdt == torch.bfloat16 and hasattr(F, 'grouped_mm'):
            out = self._dispatch_grouped(xf, gate, idx, counts)
        elif self.dispatch in ('bmm', 'grouped'):
            # grouped falls back to bmm without F.grouped_mm (torch < 2.8, CPU) and - review OPT-1 - whenever the compute
            # is not bf16 (qualify / calibration / evaluation / downstream run fp32 without autocast; bmm is exact there)
            out = self._dispatch_bmm(xf, gate, idx, counts)
        elif self.dispatch == 'sorted':
            out = self._dispatch_sorted(xf, gate, idx, counts)
        else:
            out = None
            for k in range(self.E):  # dropless dispatch, as MixtralSparseMoeBlock (variable tokens per expert)
                hit = idx == k
                rows = hit.any(-1).nonzero(as_tuple=True)[0]
                if rows.numel():
                    g = (gate[rows] * hit[rows]).sum(-1, keepdim=True)
                    y = self.experts[k](xf[rows])
                    if out is None:
                        out = torch.zeros(xf.shape[0], d, dtype=y.dtype, device=y.device)
                    out.index_add_(0, rows, g.to(y.dtype) * y)
        if self.training and torch.is_grad_enabled():
            # share of the top-k assignments per expert, from one bincount (15 Dec; was one_hot(idx).mean(0): equal)
            share = counts.float() / idx.numel()
            if self.lb_norm:  # MoE-T review M4: f_e = share of the top-k assignments (sum_e f_e = 1; Megatron / Switch)
                lb = self.balance * self.E * (share * probs.mean(0)).sum()
            else:  # the HF Mixtral form (not divided by top; L231 / L232): f_e = share * top
                lb = self.balance * self.E * self.top * (share * probs.mean(0)).sum()
            zl = self.zloss * torch.logsumexp(logits, -1).pow(2).mean()
            self.aux.append(lb + zl)
            self._calls = getattr(self, '_calls', 0) + 1
            if self._calls % 8 == 1:  # logging only: running stats every 8th call (decay 0.99^8 per update)
                with torch.no_grad():
                    ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1).mean() / math.log(self.E)
                    self.load_ema.lerp_(share.to(self.load_ema.dtype), .077)
                    self.entropy_ema.lerp_(ent.to(self.entropy_ema.dtype), .077)
                    self.aux_ema.lerp_((lb + zl).detach().to(self.aux_ema.dtype), .077)
        return out.view(B, T, d)

    def _dispatch_sorted(self, xf, gate, idx, counts=None):
        """The same dropless top-k mixture with one host sync per call: the (token, slot) pairs are sorted by expert
        once (stable), each expert reads a contiguous slice, and the outputs are scattered back with one index_add."""
        N, d = xf.shape
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        tok = order // self.top
        counts = (torch.bincount(flat, minlength=self.E) if counts is None else counts).tolist()  # the only host sync
        xs = xf.index_select(0, tok)
        ys = torch.cat([self.experts[k](part) for k, part in enumerate(torch.split(xs, counts)) if counts[k]], 0)
        ys = ys * gate.reshape(-1)[order].unsqueeze(-1).to(ys.dtype)
        return torch.zeros(N, d, dtype=ys.dtype, device=ys.device).index_add_(0, tok, ys)

    def release_empty_experts(self):
        """Review OPT-2 / follow-up 4 (call after the backward, before the optimizer): experts that received no token
        in any gradient call since the last release - counts summed on the device over every call, whatever the
        dispatch or fallback - get .grad None (their stacked-buffer gradient is exactly zero), as with the sorted
        dispatch. One host read per module and step, where the step syncs for clipping anyway. Also updates the
        empty-expert / minimum-load log (stats). Returns the number released."""
        total = self.__dict__.pop('_step_counts', None)
        if total is None:
            return 0
        tot = total.tolist()
        n = sum(tot)
        dead = [e for e, c in enumerate(tot) if c == 0]
        log = self.__dict__.setdefault('_empty_log', dict(steps=0, empty_steps=0, empty_experts=0, min_share=1.))
        log['steps'] += 1
        log['empty_steps'] += bool(dead)
        log['empty_experts'] += len(dead)
        log['min_share'] = min(log['min_share'], min(tot) / max(n, 1))
        for e in dead:
            for p in self.experts[e].parameters():
                p.grad = None
        return len(dead)

    def _stacked(self, proj, transpose, route=None):
        """The experts' weights of one projection stacked as (E, out, in) (transpose: (E, in, out)), through
        _StackExperts: the backward writes the (E, ...) gradient into one shared fp32 buffer whose slices ARE the
        experts' .grad (one add per projection instead of E AccumulateGrad copies); experts without tokens are set
        back to .grad None by release_empty_experts. The parameters stay separate 2-D matrices (Muon per expert,
        checkpoints unchanged). route: unused (kept for the call sites)."""
        ws = [ex.weight if proj is None else getattr(ex, proj).weight for ex in self.experts]
        # follow-up review (smaller): ordinary autograd when any expert is frozen or for diagnostics using
        # torch.autograd.grad (set plain_stack = True) - _StackExperts writes .grad directly
        if (not torch.is_grad_enabled() or getattr(self, 'plain_stack', False)
                or not all(w.requires_grad for w in ws)):
            return torch.stack([w.t() if transpose else w for w in ws])
        return _StackExperts.apply(transpose, *ws)

    def _dispatch_grouped(self, xf, gate, idx, counts=None):
        """User, 15 Dec ("optimise all MoE first"): the same dropless top-k mixture with F.grouped_mm (torch >= 2.8,
        as dot_pool.Experts on the B200): the (token, slot) pairs sorted by expert are multiplied group by group with
        offsets computed on the device - no padding, no padded buffer and no host sync. The token rows are expanded
        to the sorted pairs with a gather whose backward is a permutation gather + a top-k sum (_PairExpand, no
        atomic add); the gates multiply the SwiGLU activation (linear experts: the output rows); the pair outputs are
        put back in token order with an injective gather (_RowGather) and summed over the top-k. Expert weights are
        stacked per call as contiguous (E, in, out) bf16 tensors; the parameters stay the separate per-expert
        matrices (Muon per expert, checkpoints unchanged). Equal to sorted / bmm up to rounding."""
        N, d = xf.shape
        flat = idx.reshape(-1)  # pair p = token * top + k -> its expert
        order = torch.argsort(flat, stable=True)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(flat.numel(), device=xf.device)
        counts = torch.bincount(flat, minlength=self.E) if counts is None else counts
        offs = counts.cumsum(0, dtype=torch.int32)
        route = None
        dt = torch.get_autocast_dtype(xf.device.type) if torch.is_autocast_enabled(xf.device.type) else xf.dtype
        xs = _PairExpand.apply(xf.to(dt), order, inv, self.top)  # (N * top, d), expert-sorted
        gs = gate.reshape(-1).index_select(0, order).to(dt).unsqueeze(-1)
        with torch.autocast(xf.device.type, enabled=False):
            if self.kind == 'swiglu':
                wg = self._stacked('gate_proj', True, route).to(dt)  # (E, d, h) contiguous
                wu = self._stacked('up_proj', True, route).to(dt)
                wd = self._stacked('down_proj', True, route).to(dt)  # (E, h, d)
                act = F.silu(F.grouped_mm(xs, wg, offs=offs)) * F.grouped_mm(xs, wu, offs=offs) * gs
                ys = F.grouped_mm(act, wd, offs=offs)
            elif self.kind == 'linear':
                w = self._stacked(None, True, route).to(dt)  # (E, d, d_out)
                ys = F.grouped_mm(xs, w, offs=offs) * gs
            else:
                raise ValueError('grouped dispatch: linear or swiglu experts')
        return _RowGather.apply(ys, inv).view(N, self.top, -1).sum(1)

    def _dispatch_bmm(self, xf, gate, idx, counts=None):
        """User, 15 Dec ("is equal-time only the code? optimise the MoE code"): the same dropless top-k mixture as
        _dispatch_sorted, with batched matmuls and no atomic scatter-adds. Each (token, slot) pair p = token * top + k
        gets a row dest[p] of an (E, C, d) buffer (expert-major, C = the largest expert load this call; padding rows
        are never read back, so nothing is dropped).
          dispatch: the token rows expanded to the N * top pairs and copied into the buffer (index_copy: injective).
          experts:  SwiGLU as one bmm per projection (linear experts: one bmm); weights stacked per call, the
                    parameters stay the separate per-expert matrices (optimizer: Muon per expert; checkpoints
                    unchanged).
          gates:    each buffer row's gate multiplies the SwiGLU activation before the down projection
                    (g * (a @ Wd^T) = (g * a) @ Wd^T; linear experts: the output rows), so no pass over the outputs.
          combine:  the pair rows read back with an injective gather (backward: index_copy, not index_add) and the
                    top-k rows of a token summed by a reshape.
        Timed alternatives that were slower on A100 (15 Dec): embedding / embedding_bag gathers (sort-based
        backward), one bmm for gate + up (concatenated weights), per-expert casts. One host sync (C), as sorted;
        equal to sorted up to rounding (tests/test_smoe_bmm.py)."""
        N, d = xf.shape
        flat = idx.reshape(-1)  # pair p = token * top + k -> its expert
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.E) if counts is None else counts
        C = int(counts.max())  # the only host sync
        if self.E * C > 4 * flat.numel():  # review OPT-3a: a degenerate load would pad the buffer far past N * top
            return self._dispatch_sorted(xf, gate, idx, counts)
        route = None
        e_sorted = flat[order]
        starts = torch.cumsum(counts, 0) - counts
        dest = torch.empty_like(order)
        dest[order] = e_sorted * C + (torch.arange(flat.numel(), device=xf.device) - starts[e_sorted])
        dt = torch.get_autocast_dtype(xf.device.type) if torch.is_autocast_enabled(xf.device.type) else xf.dtype
        xrep = xf.to(dt).unsqueeze(1).expand(N, self.top, d).reshape(N * self.top, d)
        xs = xrep.new_zeros(self.E * C, d).index_copy(0, dest, xrep).view(self.E, C, d)
        gb = gate.new_zeros(self.E * C).index_copy(0, dest, gate.reshape(-1)).to(dt).view(self.E, C, 1)
        if self.kind == 'swiglu':
            wg = self._stacked('gate_proj', False, route).to(dt)  # (E, h, d): one copy, one cast
            wu = self._stacked('up_proj', False, route).to(dt)
            wd = self._stacked('down_proj', False, route).to(dt)  # (E, d, h)
            act = F.silu(torch.bmm(xs, wg.transpose(1, 2))) * torch.bmm(xs, wu.transpose(1, 2)) * gb
            ys = torch.bmm(act, wd.transpose(1, 2))
        elif self.kind == 'linear':
            w = self._stacked(None, False, route).to(dt)  # (E, d_out, d)
            ys = torch.bmm(xs, w.transpose(1, 2)) * gb
        else:
            raise ValueError('bmm dispatch: linear or swiglu experts')
        yp = _RowGather.apply(ys.reshape(self.E * C, -1), dest)  # (N * top, d_out), pair order, gated
        return yp.view(N, self.top, -1).sum(1)

    def pop_aux(self):
        aux, self.aux = self.aux, []
        return aux

    def stats(self):
        out = dict(load=[round(float(v), 4) for v in self.load_ema], entropy=round(float(self.entropy_ema), 4),
                   aux=round(float(self.aux_ema), 5))
        log = self.__dict__.pop('_empty_log', None)  # since the last stats(): steps with an empty expert, min share
        if log is not None:
            out.update(steps=log['steps'], empty_steps=log['empty_steps'], empty_experts=log['empty_experts'],
                       min_share=round(log['min_share'], 5))
        return out


def _attend_heads(base, x, q, k, v, pos, segments):
    """Our Attention.forward after the projections (per-head q/k norms, RoPE, causal attention), for any head count."""
    from efficient_llm.dot_pool.model import attend
    b, t, _ = x.shape
    hd = base.c.head_dim
    q = base.q_norm(q.view(b, t, -1, hd))
    k = base.k_norm(k.view(b, t, -1, hd))
    v = v.view(b, t, -1, hd)
    angles = pos.float()[..., None] * base.inv
    angles = torch.cat([angles, angles], -1)[:, :, None, :]
    cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)

    def rotary(z):
        return z * cos + torch.cat([-z[..., hd // 2:], z[..., :hd // 2]], -1) * sin
    return attend(rotary(q), rotary(k), v, segments, base.c.backend).reshape(b, t, -1)


class CQPAttention(nn.Module):
    """G7 / CQP-Attn, Conjugate Query Pursuit (Gemini, 25 Dec; council-agreed): in a core block, from pass 2 the query
    (after q_norm, before RoPE) drops a learned share of its projection on the EMA of the earlier passes' queries,
    q' = q - beta_h <q, qbar> / (|qbar|^2 + eps) qbar, beta_h = tanh(theta_h) (zero-init: the plain recurrence), then
    qbar <- (1 - mu_R) qbar + mu_R q (the raw query; mu_R = min(0.5, 4 / R); pass 1 sets qbar = q). Evaluation overrides
    through the owner's shared dict ev: 'off' (beta 0), 'freeze' f (qbar fixed after pass f), 'mu' (a fixed mu), 'dir'
    (q' rescaled to |q|: direction only), 'scale' (q rescaled to |q'|: magnitude only) - Codex's controls."""

    def __init__(self, base, ev):
        super().__init__()
        c = base.c
        self.base, self.loop, self.ev = base, 1, ev
        self.cqp_theta = nn.Parameter(torch.zeros(c.heads))
        self._qbar = None

    def pop_aux(self):  # listed in loop_mods for the recurrence index; no auxiliary loss
        return []

    def forward(self, x, pos, segments):
        from efficient_llm.dot_pool.model import attend
        bse, c = self.base, self.base.c
        b, t, _ = x.shape
        q = bse.q_norm(bse.q_proj(x).view(b, t, c.heads, c.head_dim))
        k = bse.k_norm(bse.k_proj(x).view(b, t, c.kv_heads, c.head_dim))
        v = bse.v_proj(x).view(b, t, c.kv_heads, c.head_dim)
        r_, ev = int(self.loop or 1), self.ev
        if r_ <= 1 or self._qbar is None or self._qbar.shape != q.shape:
            self._qbar = q
        else:
            qb = self._qbar.to(q.dtype)
            beta = 0. if ev.get('off') else torch.tanh(self.cqp_theta.float())[None, None, :, None]
            qf, qbf = q.float(), qb.float()
            proj = (qf * qbf).sum(-1, keepdim=True) / (qbf.pow(2).sum(-1, keepdim=True) + 1e-6)
            qn = qf - beta * proj * qbf
            if ev.get('dir'):
                qn = qn * (qf.norm(dim=-1, keepdim=True) / (qn.norm(dim=-1, keepdim=True) + 1e-6))
            elif ev.get('scale'):
                qn = qf * (qn.norm(dim=-1, keepdim=True) / (qf.norm(dim=-1, keepdim=True) + 1e-6))
            fz = ev.get('freeze')
            if fz is None or r_ <= int(fz):
                R = ev.get('R') or r_
                mu = float(ev['mu']) if ev.get('mu') is not None else min(0.5, 4.0 / float(R))
                self._qbar = (1 - mu) * qb + mu * q
            q = qn.to(q.dtype)
        angles = pos.float()[..., None] * bse.inv
        angles = torch.cat([angles, angles], -1)[:, :, None, :]
        cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)

        def rotary(z):
            return z * cos + torch.cat([-z[..., c.head_dim // 2:], z[..., :c.head_dim // 2]], -1) * sin
        return bse.o_proj(attend(rotary(q), rotary(k), v, segments, c.backend))


class HelixAttention(nn.Module):
    """G2 / Helical-RoPE (Gemini, 25 Dec; agreed by Codex / Claude): a depth phase on the query's RoPE in a core block.
    Pass t turns the query's frequency pair m of head h by i omega_m + (t - 1) delta_{h,m} while the keys keep
    j omega_m, so the pair (i, j) scores at the relative angle (i - j) omega_m + (t - 1) delta_{h,m}: the same token
    distance is read differently at each pass (a time-varying loop map) and pass 1 is unchanged. delta zero-init (the
    start equals the plain recurrence; 2-D, not a '.weight', so AdamW without decay). The loop index arrives through
    loop_mods (set inside _recur: recompute-safe). Evaluation overrides (the owner's shared dict ev, set by hidden):
    mode 'pi' (delta / max(1, (R - 1) / (R_ref - 1))) or 'yarn' (that only for the pairs turning fewer than a turns
    over R_ref - 1 passes, kept above b, a ramp between), 'freeze' (the phase stops growing after pass f), 'off'."""

    def __init__(self, base, ev):
        super().__init__()
        c = base.c
        self.base, self.loop, self.ev = base, 1, ev
        self.helix_delta = nn.Parameter(torch.zeros(c.heads, c.head_dim // 2))

    def pop_aux(self):  # listed in loop_mods for the recurrence index; no auxiliary loss
        return []

    def forward(self, x, pos, segments):
        from efficient_llm.dot_pool.model import attend
        bse, c = self.base, self.base.c
        b, t, _ = x.shape
        q = bse.q_norm(bse.q_proj(x).view(b, t, c.heads, c.head_dim))
        k = bse.k_norm(bse.k_proj(x).view(b, t, c.kv_heads, c.head_dim))
        v = bse.v_proj(x).view(b, t, c.kv_heads, c.head_dim)
        ang = pos.float()[..., None] * bse.inv
        ang = torch.cat([ang, ang], -1)[:, :, None, :]

        def rot(z, a):
            cos, sin = a.cos().to(z.dtype), a.sin().to(z.dtype)
            return z * cos + torch.cat([-z[..., c.head_dim // 2:], z[..., :c.head_dim // 2]], -1) * sin
        ev = self.ev
        tt = int(self.loop or 1) - 1
        if ev.get('freeze') is not None:
            tt = min(tt, int(ev['freeze']) - 1)
        if ev.get('off') or tt <= 0:
            qa = ang
        else:
            dl = self.helix_delta.float()
            mode, R = ev.get('mode'), ev.get('R')
            if mode is not None and R is not None:
                R_ref = float(mode[1])
                if R > R_ref:
                    sfac = (R - 1) / (R_ref - 1)
                    if mode[0] == 'pi':
                        dl = dl / sfac
                    elif mode[0] == 'yarn':
                        turns = dl.abs() * (R_ref - 1) / (2 * math.pi)
                        ramp = ((turns - float(mode[2])) / max(float(mode[3]) - float(mode[2]), 1e-6)).clamp(0, 1)
                        dl = dl * (ramp + (1 - ramp) / sfac)
                    else:
                        raise ValueError(f'helix mode {mode!r}')
            qa = ang + tt * torch.cat([dl, dl], -1)[None, None]
        return bse.o_proj(attend(rot(q, qa), rot(k, ang), v, segments, c.backend))


class LoopHeadAttention(nn.Module):
    """L151 (user, 5 Dec): attention heads of two kinds in a core block - heads shared by every loop, and heads that belong
    to one loop only. The loop index r (1-based, set by DotPair._recur) picks the head set j = min(r, sets) - 1 ('clamp':
    loops past the last set reuse it) or (r - 1) % sets ('cycle'). MHA only (kv_heads = heads).

    mode 'split': the last `heads` of the block's existing heads become loop-specific. Set 0 is the block's own slice; sets
    1.. are copies of it (so the model starts as DOT and the sets diverge by training). Same compute as DOT; parameters
    + (sets - 1) x 4 d (heads x head_dim) per block.
    mode 'add': every existing head stays shared and each loop gets `heads` extra heads (fresh q/k/v, zero o: starts as
    DOT). Parameters + sets x 4 d (heads x head_dim) per block; attention compute x (H + heads) / H."""

    def __init__(self, base, mode, heads, sets, wrap='clamp', shared=None, init='copy'):
        super().__init__()
        c = base.c
        if c.kv_heads != c.heads or mode not in ('split', 'add', 'partition') or wrap not in ('clamp', 'cycle'):
            raise ValueError('loop heads: MHA, mode split / add / partition, wrap clamp / cycle')
        if mode == 'split' and not 0 < heads < c.heads:
            raise ValueError('split takes some of the existing heads')
        self.base, self.mode, self.h, self.sets, self.wrap = base, mode, int(heads), int(sets), wrap
        self.loop = 1
        if mode == 'partition':  # L151b (user): the block's own heads = `shared` heads used by every loop + `sets` groups
            # of `heads` heads, group j used only by its loops: no new parameters, fewer heads per loop
            self.shared = int(shared or 0)
            if self.shared + self.h * self.sets != c.heads:
                raise ValueError('partition: shared + heads x sets must equal the block heads')
            hd = c.head_dim
            for j in range(self.sets):
                rows = list(range(self.shared * hd)) + list(range((self.shared + j * self.h) * hd, (self.shared + (j + 1) * self.h) * hd))
                self.register_buffer(f'rows{j}', torch.tensor(rows, dtype=torch.long), persistent=False)
            return
        w = self.h * c.head_dim
        self.split_at = (c.heads - self.h) * c.head_dim if mode == 'split' else c.heads * c.head_dim
        n_new = self.sets - 1 if mode == 'split' else self.sets

        def lin(i, o):
            return nn.ModuleList(nn.Linear(i, o, bias=False) for _ in range(n_new))
        self.lq, self.lk, self.lv, self.lo = lin(c.d, w), lin(c.d, w), lin(c.d, w), lin(w, c.d)
        with torch.no_grad():
            s = self.split_at
            for j in range(n_new):
                if mode == 'split' and init == 'fresh':
                    # L230 (user, 13 Dec: "rerun the directions that were not all-in"): each extra loop set's heads drawn
                    # independently, at the scale of the block's own slice (no copies, so the sets differ from step 0)
                    for m, src in ((self.lq[j], base.q_proj.weight[s:]), (self.lk[j], base.k_proj.weight[s:]),
                                   (self.lv[j], base.v_proj.weight[s:]), (self.lo[j], base.o_proj.weight[:, s:])):
                        nn.init.normal_(m.weight, std=float(src.std()))
                elif mode == 'split':  # copies of the block's own loop-head slice
                    self.lq[j].weight.copy_(base.q_proj.weight[s:])
                    self.lk[j].weight.copy_(base.k_proj.weight[s:])
                    self.lv[j].weight.copy_(base.v_proj.weight[s:])
                    self.lo[j].weight.copy_(base.o_proj.weight[:, s:])
                else:
                    for m in (self.lq[j], self.lk[j], self.lv[j]):
                        nn.init.normal_(m.weight, std=.02)
                    nn.init.zeros_(self.lo[j].weight)

    def set_index(self):
        r = max(int(self.loop), 1)
        return min(r, self.sets) - 1 if self.wrap == 'clamp' else (r - 1) % self.sets

    def forward(self, x, pos, segments):
        b = self.base
        j = self.set_index()
        if self.mode == 'partition':
            rows = getattr(self, f'rows{j}')
            q = F.linear(x, b.q_proj.weight.index_select(0, rows))
            k = F.linear(x, b.k_proj.weight.index_select(0, rows))
            v = F.linear(x, b.v_proj.weight.index_select(0, rows))
            return F.linear(_attend_heads(b, x, q, k, v, pos, segments), b.o_proj.weight.index_select(1, rows))
        s = self.split_at
        if self.mode == 'split' and j == 0:
            return b(x, pos, segments)
        if self.mode == 'split':
            i = j - 1
            q = torch.cat([F.linear(x, b.q_proj.weight[:s]), self.lq[i](x)], -1)
            k = torch.cat([F.linear(x, b.k_proj.weight[:s]), self.lk[i](x)], -1)
            v = torch.cat([F.linear(x, b.v_proj.weight[:s]), self.lv[i](x)], -1)
            a = _attend_heads(b, x, q, k, v, pos, segments)
            return F.linear(a[..., :s], b.o_proj.weight[:, :s]) + self.lo[i](a[..., s:])
        q = torch.cat([b.q_proj(x), self.lq[j](x)], -1)
        k = torch.cat([b.k_proj(x), self.lk[j](x)], -1)
        v = torch.cat([b.v_proj(x), self.lv[j](x)], -1)
        a = _attend_heads(b, x, q, k, v, pos, segments)
        return b.o_proj(a[..., :s]) + self.lo[j](a[..., s:])

    def pop_aux(self):
        return []


def loop_row_sets(kind, heads, head_dim, sets, **kw):
    """L154 (user, 5 Dec): per-loop head layouts as row indices into an extended (head x head_dim) row space: the block's
    own H x hd rows first, then new rows. Returns (rows per set: list of LongTensors (heads_j x hd), number of new rows,
    copy sources for the new rows (LongTensor of own rows, or None for a fresh init)).
      window  : set j = own heads j .. j + w - 1 (w = kw['w']); no new rows (overlapping 1-4 / 2-5 / 3-6 for w 4).
      window_new : window + kw['new'] new heads used by every set (fresh: q/k/v random, o zero).
      add     : every own head + kw['n'] new heads per set (set j: new heads j n .. (j + 1) n - 1; fresh).
      dimsplit: every own head; in each head the dims [hd/2 - m, hd/2) and [hd - m, hd) (closed under the rotary
                pairing i <-> i + hd/2; m = kw['m']) are loop-owned: set 0 keeps the block's own, sets >= 1 get new
                rows copied from them (the model starts as DOT)."""
    H, hd = int(heads), int(head_dim)
    own = torch.arange(H * hd).view(H, hd)
    if kind in ('window', 'window_new'):
        w = int(kw['w'])
        if sets + w - 1 > H:
            raise ValueError('window sets run past the last head')
        new = int(kw.get('new', 0)) if kind == 'window_new' else 0
        extra = (H * hd + torch.arange(new * hd)) if new else torch.empty(0, dtype=torch.long)
        rows = [torch.cat([own[j:j + w].flatten(), extra]) for j in range(sets)]
        return rows, new * hd, None
    if kind == 'add':
        n = int(kw['n'])
        rows = [torch.cat([own.flatten(), H * hd + torch.arange(j * n * hd, (j + 1) * n * hd)]) for j in range(sets)]
        return rows, sets * n * hd, None
    if kind == 'dimsplit':
        m = int(kw['m'])
        loop_dims = torch.cat([torch.arange(hd // 2 - m, hd // 2), torch.arange(hd - m, hd)])
        rows, src, base_new = [own.flatten()], [], H * hd
        for j in range(1, sets):
            r = own.clone()
            for h in range(H):
                start = base_new + ((j - 1) * H + h) * loop_dims.numel()
                r[h, loop_dims] = torch.arange(start, start + loop_dims.numel())
                src.append(own[h, loop_dims])
            rows.append(r.flatten())
        return rows, (sets - 1) * H * loop_dims.numel(), torch.cat(src) if src else None
    raise ValueError(f'unknown loop row layout {kind}')


class LoopRowAttention(nn.Module):
    """L154: attention whose loop set j (from the loop index, clamp / cycle) runs the heads given by loop_row_sets: own
    heads, new heads and loop-owned head dims, all through one extended set of q/k/v rows and o columns (MHA only)."""

    def __init__(self, base, kind, sets, wrap='clamp', **kw):
        super().__init__()
        c = base.c
        if c.kv_heads != c.heads or wrap not in ('clamp', 'cycle'):
            raise ValueError('loop rows: MHA, wrap clamp / cycle')
        self.base, self.sets, self.wrap, self.kind = base, int(sets), wrap, kind
        self.loop = 1
        rows, n_new, src = loop_row_sets(kind, c.heads, c.head_dim, self.sets, **kw)
        for j, r in enumerate(rows):
            self.register_buffer(f'rows{j}', r, persistent=False)
        self.n_new = n_new
        if n_new:
            self.nq, self.nk, self.nv = (nn.Linear(c.d, n_new, bias=False) for _ in range(3))
            self.no = nn.Linear(n_new, c.d, bias=False)
            with torch.no_grad():
                if src is not None:  # loop-owned dims start as copies of the block's own (model starts as DOT)
                    self.nq.weight.copy_(base.q_proj.weight[src])
                    self.nk.weight.copy_(base.k_proj.weight[src])
                    self.nv.weight.copy_(base.v_proj.weight[src])
                    self.no.weight.copy_(base.o_proj.weight[:, src])
                else:  # new heads: fresh q / k / v, zero output (model starts as DOT)
                    for m in (self.nq, self.nk, self.nv):
                        nn.init.normal_(m.weight, std=.02)
                    nn.init.zeros_(self.no.weight)

    def set_index(self):
        r = max(int(self.loop), 1)
        return min(r, self.sets) - 1 if self.wrap == 'clamp' else (r - 1) % self.sets

    def forward(self, x, pos, segments):
        b = self.base
        rows = getattr(self, f'rows{self.set_index()}')
        wq, wk, wv, wo = b.q_proj.weight, b.k_proj.weight, b.v_proj.weight, b.o_proj.weight
        if self.n_new:
            wq, wk, wv = torch.cat([wq, self.nq.weight]), torch.cat([wk, self.nk.weight]), torch.cat([wv, self.nv.weight])
            wo = torch.cat([wo, self.no.weight], 1)
        q, k, v = F.linear(x, wq[rows]), F.linear(x, wk[rows]), F.linear(x, wv[rows])
        return F.linear(_attend_heads(b, x, q, k, v, pos, segments), wo[:, rows])

    def pop_aux(self):
        return []


def _loop_phi(r):
    """L159 continuous mode: a bounded, increasing weight of the loop-specific direction, phi(1) = 0, phi(2) = 0.5,
    phi(3) = 0.75, ... -> 1 (defined for any depth, so deeper loops extrapolate smoothly)."""
    return 1. - 0.5 ** (max(int(r), 1) - 1)


class _LoopSlice(nn.Module):
    """L159 (user, 6 Dec: improve the width-wise loop split): rows `idx` of some weight matrices are loop-specific.
    mode 'copy': loop set j >= 1 owns its rows (copies of the block's own; set 0 = the block's own rows) - L154 dimsplit;
    mode 'res' : rows of set j = shared rows + delta_j (zero init; set 0 has no delta), so the shared rows are trained by
                 every loop and only the differences are loop-owned;
    mode 'cont': rows at loop r = shared rows + phi(r) B (one B, zero init; phi as _loop_phi), trained at every loop.
    Subclasses give the matrices (name -> (weight, rows-or-columns axis)) and the forward. The model starts as DOT."""

    def setup(self, mats, idx, sets, mode, wrap):
        if mode not in ('copy', 'res', 'cont') or wrap not in ('clamp', 'cycle'):
            raise ValueError('loop slice: mode copy / res / cont, wrap clamp / cycle')
        self.sets, self.mode, self.wrap, self.loop = int(sets), mode, wrap, 1
        self.register_buffer('idx', idx, persistent=False)
        self.axes = {n: ax for n, (w, ax) in mats.items()}
        self.extra = nn.ModuleDict()
        n_sets = 1 if mode == 'cont' else self.sets - 1
        for n, (w, ax) in mats.items():
            src = w.index_select(ax, idx).detach()
            plist = nn.ParameterList()
            for _ in range(n_sets):
                p = nn.Parameter(src.clone() if mode == 'copy' else torch.zeros_like(src))
                plist.append(p)
            self.extra[n] = plist

    def set_index(self):
        r = max(int(self.loop), 1)
        return min(r, self.sets) - 1 if self.wrap == 'clamp' else (r - 1) % self.sets

    def eff(self, name, w):
        """The weight `w` (named `name`) at the current loop."""
        ax, j = self.axes[name], self.set_index()
        if self.mode == 'cont':
            phi = _loop_phi(self.loop)
            if phi == 0.:
                return w
            rows = w.index_select(ax, self.idx) + phi * self.extra[name][0].to(w.dtype)
        elif j == 0:
            return w
        elif self.mode == 'copy':
            rows = self.extra[name][j - 1].to(w.dtype)
        else:
            rows = w.index_select(ax, self.idx) + self.extra[name][j - 1].to(w.dtype)
        return w.index_copy(ax, self.idx, rows)

    def pop_aux(self):
        return []


def loop_dims(head_dim, m, freq='low'):
    """Per-head dims closed under the rotary pairing i <-> i + hd/2: the m lowest-frequency dims of each half
    ([hd/2 - m, hd/2) and [hd - m, hd)) or the m highest-frequency ones ([0, m) and [hd/2, hd/2 + m))."""
    h2 = head_dim // 2
    if freq == 'low':
        return torch.cat([torch.arange(h2 - m, h2), torch.arange(head_dim - m, head_dim)])
    if freq == 'high':
        return torch.cat([torch.arange(0, m), torch.arange(h2, h2 + m)])
    raise ValueError('freq is low or high')


class LoopSliceAttention(_LoopSlice):
    """L159: loop-specific head dims (2m of every head's head_dim, rotary-pair closed; low or high frequency) on the
    chosen projections (targets among q, k, v, o), in copy / res / cont mode. MHA only."""

    def __init__(self, base, m=16, sets=3, mode='copy', freq='low', targets='qkvo', wrap='clamp', space='head', frac=.125):
        super().__init__()
        c = base.c
        if c.kv_heads != c.heads:
            raise ValueError('loop slice attention: MHA only')
        self.base, self.targets = base, targets
        if space == 'resid':  # L160: loop-owned residual-stream WRITE channels - rows of o_proj for the last frac x d dims
            self.targets = 'o'
            n = int(round(c.d * float(frac)))
            self.setup({'o': (base.o_proj.weight, 0)}, torch.arange(c.d - n, c.d), sets, mode, wrap)
            return
        if space != 'head':
            raise ValueError('space is head or resid')
        d = loop_dims(c.head_dim, int(m), freq)
        idx = torch.cat([h * c.head_dim + d for h in range(c.heads)])
        mats = {}
        for t in targets:
            lin = {'q': base.q_proj, 'k': base.k_proj, 'v': base.v_proj, 'o': base.o_proj}[t]
            mats[t] = (lin.weight, 1 if t == 'o' else 0)
        self.setup(mats, idx, sets, mode, wrap)

    def forward(self, x, pos, segments):
        b = self.base
        w = {t: getattr(b, f'{t}_proj').weight for t in 'qkvo'}
        for t in self.targets:
            w[t] = self.eff(t, w[t])
        q, k, v = F.linear(x, w['q']), F.linear(x, w['k']), F.linear(x, w['v'])
        return F.linear(_attend_heads(b, x, q, k, v, pos, segments), w['o'])


class LoopSliceMLP(_LoopSlice):
    """L159: a loop-specific slice of the SwiGLU hidden neurons (the last frac x ff; gate / up rows and down columns) in
    copy / res / cont mode - the width-wise loop split for the FFN."""

    def __init__(self, base, frac=.25, sets=3, mode='copy', wrap='clamp', space='hidden'):
        super().__init__()
        self.base = base
        self.space = space
        if space == 'resid':  # L160: loop-owned residual-stream WRITE channels - rows of down_proj for the last frac x d dims
            d = base.down_proj.weight.shape[0]
            n = int(round(d * float(frac)))
            self.setup({'d': (base.down_proj.weight, 0)}, torch.arange(d - n, d), sets, mode, wrap)
            return
        if space != 'hidden':
            raise ValueError('space is hidden or resid')
        ff = base.gate_proj.weight.shape[0]
        n = int(round(ff * float(frac)))
        idx = torch.arange(ff - n, ff)
        self.setup({'g': (base.gate_proj.weight, 0), 'u': (base.up_proj.weight, 0), 'd': (base.down_proj.weight, 1)},
                   idx, sets, mode, wrap)

    def forward(self, x):
        b = self.base
        g = F.linear(x, self.eff('g', b.gate_proj.weight) if 'g' in self.axes else b.gate_proj.weight)
        u = F.linear(x, self.eff('u', b.up_proj.weight) if 'u' in self.axes else b.up_proj.weight)
        return F.linear(F.silu(g) * u, self.eff('d', b.down_proj.weight))


class LoopModAttention(nn.Module):
    """L151 (user, 5 Dec: "B2 for q/k/v"): the B2 bank on the attention projections of a core block. q, k, v each get
    + B_* (c * A x) with one shared A (d -> k rank) and its own B_* (zero init: starts as DOT); c = top-`top` adapters of
    the router logits W_r x + E[r] (softmax over those), Switch load balancing. A change of q (or k, or v) alone cannot be
    made by a translator, which moves the shared input of all three."""

    def __init__(self, base, k=16, rank=4, top=2, balance=.01, rmax=33, targets='qkv'):
        super().__init__()
        c = base.c
        self.base, self.k, self.rank, self.top, self.balance, self.targets = base, int(k), int(rank), int(top), float(balance), targets
        self.loop = 1
        self.aux = []
        self.router = nn.Linear(c.d, self.k, bias=False)
        nn.init.normal_(self.router.weight, std=.02)
        self.loop_embed = nn.Parameter(torch.zeros(rmax, self.k))
        self.mod_a = nn.Linear(c.d, self.k * self.rank, bias=False)
        nn.init.normal_(self.mod_a.weight, std=.02)
        self.mod_b = nn.ModuleDict()
        for t in targets:
            out = (c.heads if t == 'q' else c.kv_heads) * c.head_dim
            self.mod_b[t] = nn.Linear(self.k * self.rank, out, bias=False)
            nn.init.zeros_(self.mod_b[t].weight)

    def forward(self, x, pos, segments):
        b = self.base
        with torch.autocast(x.device.type, enabled=False):
            logits = F.rms_norm(x.float(), (x.shape[-1],), eps=1e-6) @ self.router.weight.float().t()
            logits = logits + self.loop_embed[min(int(self.loop), self.loop_embed.shape[0] - 1)].float()
        probs = torch.softmax(logits, -1)
        top_v, top_i = logits.topk(self.top, -1)
        w = torch.zeros_like(logits).scatter(-1, top_i, torch.softmax(top_v, -1))
        if self.balance and self.training and torch.is_grad_enabled():
            chosen = torch.zeros_like(logits).scatter(-1, top_i, 1.).reshape(-1, self.k)
            frac = chosen.mean(0) / self.top
            self.aux.append(self.balance * self.k * (frac.detach() * probs.reshape(-1, self.k).mean(0)).sum())
        u = w.to(x.dtype).repeat_interleave(self.rank, -1) * self.mod_a(x)
        q, k, v = b.q_proj(x), b.k_proj(x), b.v_proj(x)
        if 'q' in self.mod_b:
            q = q + self.mod_b['q'](u)
        if 'k' in self.mod_b:
            k = k + self.mod_b['k'](u)
        if 'v' in self.mod_b:
            v = v + self.mod_b['v'](u)
        return b.o_proj(_attend_heads(b, x, q, k, v, pos, segments))

    def pop_aux(self):
        aux, self.aux = self.aux, []
        return aux


class LoopBank(nn.Module):
    """L152 (user, 5 Dec: "run B1"): one large sparse bank of rank-1 experts (u_i, v_i), shared by every core block and
    every loop, read with product keys (Lample et al. 2019; PEER, He 2024). For a block b at loop r, each of `heads` query
    heads q_h = W_q n(x) + e_pos[b] + e_loop[r] (dq dims; halves rms-normalized) scores the n_keys sub-keys of each half,
    keeps the top `top` of each, combines them (top^2 candidates) and keeps the `top` best experts i of n_keys^2; the output
    is sum_h sum_i softmax(score)_i gelu(u_i . x) v_i. v starts at 0 (the model starts as DOT). The u / v tables are
    named *_embed_* so the MuonAdamW grouping sends them to AdamW (embedding-like sparse rows)."""

    def __init__(self, d, n_keys=256, heads=4, dq=128, top=8, n_pos=4, rmax=33, use_loop=True):
        super().__init__()
        self.use_loop = bool(use_loop)
        self.d, self.n_keys, self.heads, self.dq, self.top = d, int(n_keys), int(heads), int(dq), int(top)
        n = self.n_keys ** 2
        self.query = nn.Linear(d, self.heads * self.dq, bias=False)
        nn.init.normal_(self.query.weight, std=.02)
        self.pos_embed = nn.Parameter(torch.zeros(n_pos, self.heads * self.dq))
        self.loop_embed = nn.Parameter(torch.zeros(rmax, self.heads * self.dq))
        self.sub_keys = nn.Parameter(torch.randn(2, self.heads, self.n_keys, self.dq // 2) / math.sqrt(self.dq // 2))
        self.bank_embed_down = nn.Embedding(n, d)
        self.bank_embed_up = nn.Embedding(n, d)
        nn.init.normal_(self.bank_embed_down.weight, std=1 / math.sqrt(d))
        nn.init.zeros_(self.bank_embed_up.weight)

    def forward(self, x, pos_index, loop):
        h, k, half = self.heads, self.top, self.dq // 2
        shape = x.shape[:-1]
        xf = x.reshape(-1, self.d)
        with torch.autocast(x.device.type, enabled=False):
            q = F.linear(F.rms_norm(xf.float(), (self.d,), eps=1e-6), self.query.weight.float())
            q = q + self.pos_embed[pos_index].float()
            if self.use_loop:
                q = q + self.loop_embed[min(int(loop), self.loop_embed.shape[0] - 1)].float()
            q = q.view(-1, h, 2, half)
            q = F.rms_norm(q, (half,), eps=1e-6)
            s1 = torch.einsum('thd,hkd->thk', q[:, :, 0], self.sub_keys[0].float())
            s2 = torch.einsum('thd,hkd->thk', q[:, :, 1], self.sub_keys[1].float())
            v1, i1 = s1.topk(k, -1)
            v2, i2 = s2.topk(k, -1)
            cand = (v1[..., :, None] + v2[..., None, :]).flatten(-2)  # (T, h, k*k)
            idx = (i1[..., :, None] * self.n_keys + i2[..., None, :]).flatten(-2)
            best, j = cand.topk(k, -1)
            experts = idx.gather(-1, j)  # (T, h, k)
            w = torch.softmax(best, -1)
        u = self.bank_embed_down(experts)  # (T, h, k, d)
        a = F.gelu(torch.einsum('thkd,td->thk', u, xf.to(u.dtype)))
        v = self.bank_embed_up(experts)
        y = torch.einsum('thk,thkd->td', (a * w.to(a.dtype)), v)
        return y.reshape(*shape, self.d).to(x.dtype)


class BankFFN(nn.Module):
    """A core block's FFN plus the shared LoopBank read in parallel: mlp(x) + bank(x, block position, loop)."""

    def __init__(self, mlp, bank, pos_index):
        super().__init__()
        self.mlp, self.pos_index = mlp, int(pos_index)
        object.__setattr__(self, '_bank', bank)  # owned by the model (registered once), not by every block
        self.loop = 1

    def forward(self, x):
        return self.mlp(x) + self._bank(x, self.pos_index, self.loop)

    def pop_aux(self):
        return []


class TMLP(nn.Module):
    """SwiGLU MLP d_in -> f -> d (as dot_pool MLP, with a possibly wider input)."""
    def __init__(self, d_in, d, f):
        super().__init__()
        self.gate_proj = nn.Linear(d_in, f, bias=False)
        self.up_proj = nn.Linear(d_in, f, bias=False)
        self.down_proj = nn.Linear(f, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


PREV_FORMS = ('sprev', 'cat_pre', 'cat_post', 'sres')


class _NoPrelude(nn.Module):
    """L164: stands in for B0 when prelude_layers = 0 - the scaled token embedding goes straight to the loop T."""

    def forward(self, x, pos=None, segments=None):
        return x



class DepthSignal(nn.Module):
    """L96 (user, 30 Nov ablation): a signal c(i) of the recurrence index i (1-based) for the loop translator, zero at
    init so the arm starts as its base arm:
      learn        a learned table (rmax rows; i > rmax uses the last row)
      sincos       fixed sinusoidal features of i (width out) times a learned per-channel scale (zero init)
      sincos_proj  fixed sinusoidal features of i (width 64) through a learned linear map (zero init)
    out = d (added inside T) or 2 d (FiLM gamma, beta after T)."""
    def __init__(self, out, form, rmax=32, width=64):
        super().__init__()
        self.form, self.rmax = form, rmax
        if form == 'learn':
            self.table = nn.Parameter(torch.zeros(rmax, out))
        elif form == 'sincos':
            self.scale = nn.Parameter(torch.zeros(out))
            self.register_buffer('pe', self.sinusoid(rmax * 4, out), persistent=False)
        elif form == 'sincos_proj':
            self.proj = nn.Linear(width, out, bias=False)
            nn.init.zeros_(self.proj.weight)
            self.register_buffer('pe', self.sinusoid(rmax * 4, width), persistent=False)
        elif form == 'rope':  # L114 (user, 1 Dec): RoPE-style rotation by the recurrence index, no parameters
            self.register_buffer('theta', torch.exp(-math.log(10000.) * torch.arange(0, out, 2, dtype=torch.float32) / out),
                                 persistent=False)
        else:
            raise ValueError(f'depth signal form {form}')

    @staticmethod
    def sinusoid(n, width):
        i = torch.arange(1, n + 1, dtype=torch.float32)[:, None]
        f = torch.exp(-math.log(10000.) * torch.arange(0, width, 2, dtype=torch.float32) / width)
        pe = torch.zeros(n, width)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(i * f), torch.cos(i * f)
        return pe

    def forward(self, i):
        if self.form == 'rope':  # (cos, sin) of (i - 1) theta: recurrence 1 is not rotated
            angle = (i - 1) * self.theta
            return torch.stack([torch.cos(angle), torch.sin(angle)])
        if self.form == 'learn':
            return self.table[min(i, self.rmax) - 1]
        pe = self.pe[min(i, len(self.pe)) - 1]
        return self.scale * pe if self.form == 'sincos' else self.proj(pe)


class TMLP2(nn.Module):
    """L32: SwiGLU MLP with two hidden layers d_in -> f -> f -> d (a deeper translator at equal parameters)."""
    def __init__(self, d_in, d, f):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(d_in, f, bias=False), nn.Linear(d_in, f, bias=False)
        self.gate2_proj, self.up2_proj = nn.Linear(f, f, bias=False), nn.Linear(f, f, bias=False)
        self.down_proj = nn.Linear(f, d, bias=False)

    def forward(self, x):
        h = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(F.silu(self.gate2_proj(h)) * self.up2_proj(h))


class TMLPStack(nn.Module):
    """L88 (user): a SwiGLU MLP with several hidden layers of given widths, d_in -> w1 -> ... -> wk -> d (no residuals
    between them, as TMLP2)."""
    def __init__(self, d_in, d, widths):
        super().__init__()
        ins = (d_in, *widths[:-1])
        self.gates = nn.ModuleList(nn.Linear(a, b, bias=False) for a, b in zip(ins, widths))
        self.ups = nn.ModuleList(nn.Linear(a, b, bias=False) for a, b in zip(ins, widths))
        self.down_proj = nn.Linear(widths[-1], d, bias=False)

    def forward(self, x):
        for g, u in zip(self.gates, self.ups):
            x = F.silu(g(x)) * u(x)
        return self.down_proj(x)


class PartialRMSNorm(RMSNorm):
    """L203 (user, 11 Dec: "RMSNorm -> Partial RMSNorm, a different partial at each loop?"): pRMSNorm (Zhang & Sennrich,
    2019) - the RMS is estimated from one block of k = frac * d channels and divides all d channels (same learned gain,
    no new parameter). rot: the block moves with the recurrence index, block (loop - 1) mod (d / k); otherwise (or with
    no index) the first block. The owner sets .loop before each call."""

    def __init__(self, d, frac, rot, offset=0, stride=1):
        super().__init__(d)
        self.k = int(round(d * float(frac)))
        if self.k < 1 or d % self.k:
            raise ValueError('frac must split d into equal blocks')
        self.nb, self.rot, self.loop = d // self.k, bool(rot), None
        # L204: core norms rotating with layer and loop: block ((loop - 1) * stride + offset) mod nb
        self.offset, self.stride = int(offset), int(stride)

    def forward(self, x):
        b = ((int(self.loop) - 1) * self.stride + self.offset) % self.nb if (self.rot and self.loop is not None) else 0
        xs = x[..., b * self.k:(b + 1) * self.k].float()
        return self.weight * (x.float() * torch.rsqrt(xs.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)


class SandT(nn.Module):
    """L208 (user, 11 Dec: "use the order-robust DOT sandwich for the looped model, a different order in each loop"): the
    sandwich translator in the current recipe - one shared T at every boundary inside the core,
    T(h, e, j) = norm_out(h + W n(e) + c_j), c_j a learned code of the receiving core block j (the sandwich's receiver
    ID), W and the codes zero at init (so T = norm_out(h) at init)."""

    def __init__(self, d, n_core, norm=True, own_w=True, code=True):
        super().__init__()
        # L209: norm=False drops norm_out (h + u + c_j); own_w=False reuses the loop T's anchor W n(e) (no W of its own)
        # L214: code=False drops the receiver codes (c_j = 0, no parameter)
        self.norm_out = RMSNorm(d) if norm else None
        if own_w:
            self.norm_e = RMSNorm(d)
            self.W = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.W.weight)
        self.own_w = bool(own_w)
        if code:
            self.code = nn.Parameter(torch.zeros(n_core, d))
        else:
            self.register_buffer('code', torch.zeros(n_core, d), persistent=False)

    def anchor(self, e):
        return self.W(self.norm_e(e))

    def forward(self, h, u, j):  # u = the anchor, computed once per forward
        h = h + u + self.code[j].to(h.dtype)
        return self.norm_out(h) if self.norm_out is not None else h


class _FlatMLPs(nn.Module):
    """k small 3-layer GELU MLPs (inp -> hid -> hid -> out) and an optional table, packed in ONE 1-D parameter: the
    vendored AdamW step is compiled per parameter shape (recompile limit 8), so every MASA helper keeps a single shape.
    First two layers: nn.Linear's default init; last layer: zero (or N(0, last_std))."""

    def __init__(self, k, inp, hid, out, table_shape=None, table_std=0.5, last_std=0.):
        super().__init__()
        self.k, self.inp, self.hid, self.out = k, inp, hid, out
        self.shapes = [(hid, inp), (hid,), (hid, hid), (hid,), (out, hid), (out,)]
        self.table_shape = table_shape
        chunks = []
        for _ in range(k):
            for i, sh in enumerate(self.shapes):
                t = torch.empty(sh)
                if i in (0, 2):
                    nn.init.kaiming_uniform_(t, a=math.sqrt(5))
                elif i in (1, 3):
                    bound = 1 / math.sqrt(sh[0] if i == 1 else hid)
                    nn.init.uniform_(t, -1 / math.sqrt(inp if i == 1 else hid), 1 / math.sqrt(inp if i == 1 else hid))
                elif i == 4:
                    nn.init.normal_(t, std=last_std) if last_std else nn.init.zeros_(t)
                else:
                    nn.init.zeros_(t)
                chunks.append(t.flatten())
        if table_shape is not None:
            chunks.append((torch.randn(table_shape) * table_std).flatten())
        self.flat = nn.Parameter(torch.cat(chunks))
        self.per = sum(math.prod(sh) for sh in self.shapes)

    def table(self):
        n = math.prod(self.table_shape)
        return self.flat[self.k * self.per:self.k * self.per + n].view(self.table_shape)

    def forward(self, i, x):
        off, ws = i * self.per, []
        for sh in self.shapes:
            n = math.prod(sh)
            ws.append(self.flat[off:off + n].view(sh))
            off += n
        h = F.gelu(F.linear(x, ws[0], ws[1]))
        h = F.gelu(F.linear(h, ws[2], ws[3]))
        return F.linear(h, ws[4], ws[5])


class MasaLoop(nn.Module):
    """L219 (user, 12 Dec: MASA applied to the loop - "for Q/K/V/O a set of 6 W shared by every layer and every loop; at
    each loop and layer its own 6 coefficients build the real W"): the atoms are the 6 core blocks' own projection
    matrices (no new matrix); loop group g = min(loop, groups) - 1 has a coefficient matrix C_g (rows: core layer l,
    columns: atom s), C_g = I + delta, delta = 0 at init (the plain DOT exactly). mode:
      direct  delta learned directly (groups x n x n per projection)
      mlp     MASA's stabiliser as we read it: a learned embedding per (loop group, layer) -> one shared 3-layer MLP per
              projection -> delta row (last layer zero init)
      mlp1    the same with ONE shared MLP for all projections (outputs n * len(projs))
      sin     idea B: a fixed sinusoidal embedding of the loop index (any loop, no groups) + a learned layer embedding ->
              one 3-layer MLP per projection
    Named with 'embed' so the vendored Muon grouping sends every parameter here to AdamW (as MASA's coefficients)."""

    def __init__(self, n, projs, groups, mode, emb=16, hid=64):
        super().__init__()
        if mode not in ('direct', 'mlp', 'mlp1', 'sin'):
            raise ValueError(f'masa mode {mode}')
        self.n, self.projs, self.groups, self.mode, self.emb_dim = n, tuple(projs), int(groups), mode, emb
        P = len(self.projs)
        if mode == 'direct':
            self.delta = nn.Parameter(torch.zeros(P, self.groups, n, n))
        elif mode == 'mlp':
            self.nets = _FlatMLPs(P, emb, hid, n, table_shape=(self.groups, n, emb))
        elif mode == 'mlp1':
            self.nets = _FlatMLPs(1, emb, hid, n * P, table_shape=(self.groups, n, emb))
        else:
            self.nets = _FlatMLPs(P, 2 * emb, hid, n, table_shape=(n, emb))

    def coeffs(self, loop):
        """{projection: C (n x n)} for this loop."""
        dev = next(self.parameters()).device
        eye = torch.eye(self.n, device=dev)
        t = max(int(loop or 1), 1)
        if self.mode == 'direct':
            g = min(t, self.groups) - 1
            return {p: eye + self.delta[i, g] for i, p in enumerate(self.projs)}
        if self.mode == 'mlp':
            g = min(t, self.groups) - 1
            tab = self.nets.table()[g]
            return {p: eye + self.nets(i, tab) for i, p in enumerate(self.projs)}
        if self.mode == 'mlp1':
            g = min(t, self.groups) - 1
            out = self.nets(0, self.nets.table()[g]).view(self.n, len(self.projs), self.n)
            return {p: eye + out[:, i] for i, p in enumerate(self.projs)}
        half = self.emb_dim // 2
        freq = torch.exp(-math.log(100.) * torch.arange(half, device=dev) / half)
        phi = torch.cat([torch.sin(t * freq), torch.cos(t * freq)])
        inp = torch.cat([phi.expand(self.n, -1), self.nets.table()], -1)
        return {p: eye + self.nets(i, inp) for i, p in enumerate(self.projs)}


class MasaCore(nn.Module):
    """L219 replication of MASA as published (a check that it works in our recipe): the core blocks' q / k / v (/ o)
    projections replaced by S shared atoms per projection (2-D parameters: Muon, like every matrix here) and per-layer
    coefficients (AdamW, 'embed' in the name). Coefficients either learned directly or from MASA's stabiliser (a learned
    per-layer embedding -> one shared 3-layer MLP per projection). Init: atoms N(0, 0.02); layer l starts on atom
    l mod S (one-hot + N(0, 0.1) noise, or + the MLP's small N(0, 0.02) last layer, so the layers are not tied)."""

    def __init__(self, d_out, d_in, n, S, projs, mlp, emb=16, hid=64):
        super().__init__()
        self.n, self.S, self.projs, self.use_mlp = n, S, tuple(projs), bool(mlp)
        self.atoms = nn.ParameterDict({p: nn.ParameterList(nn.Parameter(torch.randn(d_out, d_in) * 0.02) for _ in range(S))
                                       for p in self.projs})
        base = torch.zeros(n, S)
        base[torch.arange(n), torch.arange(n) % S] = 1.
        self.register_buffer('base', base, persistent=False)
        if mlp:
            self.embed_nets = _FlatMLPs(len(self.projs), emb, hid, S, table_shape=(n, emb), last_std=0.02)
        else:
            self.embed_coef = nn.Parameter(base.clone() + torch.randn(n, S) * 0.1)

    def weights(self):
        """{projection: (n, d_out, d_in)} - every layer's synthesised matrix."""
        out = {}
        for i, p in enumerate(self.projs):
            c = self.base + self.embed_nets(i, self.embed_nets.table()) if self.use_mlp else self.embed_coef
            out[p] = torch.einsum('ls,soi->loi', c, torch.stack(list(self.atoms[p])))
        return out


class ExitLens(nn.Module):
    """L186: the low-rank depth-exit correction of T_out (state and anchor branches); B and dgamma zero-initialised."""

    def __init__(self, d, m):
        super().__init__()
        self.norm_s, self.norm_e = RMSNorm(d), RMSNorm(d)
        self.As, self.Ae = nn.Linear(d, m, bias=False), nn.Linear(d, m, bias=False)
        self.Bs, self.Be = nn.Linear(m, d, bias=False), nn.Linear(m, d, bias=False)
        for lin in (self.As, self.Ae):
            nn.init.normal_(lin.weight, std=.02)
        for lin in (self.Bs, self.Be):
            nn.init.zeros_(lin.weight)
        self.dgamma = nn.Parameter(torch.zeros(d))

    def extra(self, s, e):
        return self.Bs(self.As(self.norm_s(s))) + self.Be(self.Ae(self.norm_e(e)))


class Translator(nn.Module):
    """anchor_gate (L33 idea 1): T(s, e) = norm_out(g * n(s) + (1 - g) * n(e) + MLP(...)), g = sigmoid(per-channel
    logit, init 3 -> 0.95): the translator learns how far to pull the state back toward the anchor each time.
    delta (L33 idea 3): the MLP also sees n(delta), delta = the change the previous module made to the state."""
    def __init__(self, d, f, inject, mlp, hidden=1, anchor_gate=False, delta=False, linear=False, gate=False, conv=0,
                 raw=False, form=None, widths=None, anorm=False, prev_w=1., group_w=1.):
        super().__init__()
        # L62 (user): simpler forms of the linear translator, to see which part of norm_out(s + W [n(s); n(e)]) matters:
        #   nores    norm_out(W [n(s); n(e)])          no residual
        #   rawn     W [n(s); n(e)]                     no residual, no output norm
        #   addn     n(s) + n(e)                        no W at all
        #   normadd  norm_out(s + e)                    no W, no input norms
        self.form = form
        # L63: plus_e = norm_out(s + e + W [n(s); n(e)]); we = norm_out(s + W n(e)) (W: d x d, sees only the anchor)
        # L64: weraw = norm_out(s + W e) (as we, without normalising e)
        # L78 (user): the we anchor may be a SwiGLU MLP of n(e) (t='mlp', t_ff, t_hidden), since it is computed once per
        # forward: norm_out(s + MLP(n(e)))
        # L94 (user, 30 Nov): the injected source is the previous state p = s_prev (the state entering the previous loop
        # boundary; e at the first boundary, where there is none) instead of, or with, e:
        #   sprev     norm_out(s + W n(p))
        #   cat_pre   norm_out(s + W [n(e); n(p)])       (each normalised, then concatenated)
        #   cat_post  norm_out(s + W n([e; p]))          (one norm over the concatenation)
        #   sres      norm_out(s + g (a p + W n(e)))     (user's correction: W sees e; a = prev_w, g = group_w, both 1
        #             by default; L94b: a = 0.5, or g = 0.5)
        # W may be a SwiGLU MLP (t='mlp'); it is recomputed at every boundary (p changes), unlike the cached we anchor
        if form is not None and (form not in ('nores', 'rawn', 'addn', 'normadd', 'plus_e', 'we', 'weraw', *PREV_FORMS)
                                 or not (mlp and inject) or (not linear and form not in ('we', *PREV_FORMS))):
            raise ValueError('form applies to the linear injected translator only (we also to an MLP anchor)')
        # L95 (user, 30 Nov): anorm bounds the we anchor, norm_a(A(n(e))) (RMSNorm, learned gain from 1), so a deep
        # anchor cannot outgrow the state (L88a: the 3-layer anchor reached about 1e10 x the state)
        self.anorm = bool(anorm)
        self.prev_w, self.group_w = float(prev_w), float(group_w)
        if (self.prev_w, self.group_w) != (1., 1.) and form != 'sres':
            raise ValueError('prev_w / group_w weight the sres form only')
        if self.anorm and form != 'we':
            raise ValueError('anorm is defined for the we anchor')
        # L51 analysis: raw = Huginn's adapter form W [s, e] (no input norms, no residual, no output norm)
        self.raw = bool(raw)
        if self.raw and not (linear and inject and not gate and not conv and not anchor_gate and not delta):
            raise ValueError('the raw (adapter-form) translator is the plain linear map of [s, e]')
        self.inject, self.anchor_gate, self.use_delta = inject, bool(anchor_gate), bool(delta)
        # L41: gate = minimal translator norm_out(s + g * n(e)) (per-channel g, zero init; no map of s at all);
        # conv = a causal depthwise token mix of n(s) (kernel `conv`, zero init) added inside the residual
        self.gate, self.conv_k = bool(gate), int(conv)
        if self.gate:
            if not inject or mlp:
                raise ValueError('the gate translator needs the anchor and no MLP')
            self.norm_e = RMSNorm(d)
            self.gate_e = nn.Parameter(torch.zeros(d))
        if self.conv_k:
            if not mlp:
                raise ValueError('the token-mixing conv is defined for the MLP / linear translator')
            self.conv_w = nn.Parameter(torch.zeros(d, 1, self.conv_k))
        if self.anchor_gate and not inject:
            raise ValueError('anchor_gate needs the injected anchor e')
        if mlp:
            self.norm_in = RMSNorm(d)
            if inject:
                self.norm_e = RMSNorm(d)
            if self.use_delta:
                self.norm_d = RMSNorm(d)
            d_in = d * (1 + bool(inject) + self.use_delta)
            # L37 ablation: linear translator norm_out(s + W [n(s), n(e)]), i.e. Huginn's linear concat adapter in T's place
            if form in ('we', 'weraw', 'sprev', 'sres'):
                d_in = d  # the linear map sees only the anchor (we, sres) or the previous state (sprev)
            if form == 'cat_post':
                self.norm_cat = RMSNorm(2 * d)
            if widths:  # L88: an explicit stack of hidden widths (the we anchor only)
                if form != 'we' or linear:
                    raise ValueError('hidden widths are defined for the we MLP anchor')
                self.mlp = TMLPStack(d_in, d, tuple(widths))
            else:
                self.mlp = nn.Linear(d_in, d, bias=False) if linear else (TMLP if hidden == 1 else TMLP2)(d_in, d, f)
            if self.anchor_gate:
                self.gate_logit = nn.Parameter(torch.full((d,), 3.))
        self.norm_out = RMSNorm(d)
        if self.anorm:
            self.norm_a = RMSNorm(d)

    def anchor(self, e):
        """The we / weraw anchor term W n(e) (W e): it depends on e only, so a recurrent model computes it once per
        forward and passes it to every recurrence (speed, user 29 Nov; identical values)."""
        if self.form == 'we':
            a = self.mlp(self.norm_e(e))
            return self.norm_a(a) if self.anorm else a
        return self.mlp(e)

    def forward(self, s, e, code=None, delta=None, anchor=None, prev=None):
        if anchor is not None and self.form not in ('we', 'weraw'):
            raise ValueError('a precomputed anchor exists only for the we / weraw forms')
        if (prev is not None) != (self.form in PREV_FORMS):
            raise ValueError('prev (the previous state) is given exactly to the previous-state forms')
        if self.form in PREV_FORMS:
            if code is not None:
                raise ValueError('the previous-state forms are defined without recipient codes')
            if self.form == 'sprev':
                return self.norm_out(s + self.mlp(self.norm_in(prev)))
            if self.form == 'sres':
                return self.norm_out(s + self.group_w * (self.prev_w * prev + self.mlp(self.norm_e(e))))
            if self.form == 'cat_pre':
                return self.norm_out(s + self.mlp(torch.cat([self.norm_e(e), self.norm_in(prev)], -1)))
            return self.norm_out(s + self.mlp(self.norm_cat(torch.cat([e, prev], -1))))
        if self.form is not None:
            if code is not None:
                raise ValueError('the simplified forms are defined without recipient codes')
            if self.form == 'addn':
                return self.norm_in(s) + self.norm_e(e)
            if self.form == 'normadd':
                return self.norm_out(s + e)
            if self.form in ('we', 'weraw'):
                return self.norm_out(s + (self.anchor(e) if anchor is None else anchor))
            if self.form == 'plus_e':
                return self.norm_out(s + e + self.mlp(torch.cat([self.norm_in(s), self.norm_e(e)], -1)))
            m = self.mlp(torch.cat([self.norm_in(s), self.norm_e(e)], -1))
            return self.norm_out(m) if self.form == 'nores' else m
        if self.raw:
            return self.mlp(torch.cat([s, e], -1))
        if self.gate:
            return self.norm_out(s + self.gate_e.to(s.dtype) * self.norm_e(e))
        if 'mlp' not in self._modules:
            return self.norm_out(s)
        ns = self.norm_in(s)
        u = ns
        if code is not None:  # L32 shared T: the recipient's learned code, added to the normalized state (zero init)
            u = u + code.to(u.dtype)
        parts, ne = [u], None
        if self.inject:
            ne = self.norm_e(e)
            parts.append(ne)
        if self.use_delta:
            parts.append(self.norm_d(delta))
        m = self.mlp(torch.cat(parts, -1) if len(parts) > 1 else u)
        if self.conv_k:  # causal (left-padded) depthwise conv over the sequence; rows are single-document
            x = F.pad(ns.transpose(1, 2), (self.conv_k - 1, 0))
            m = m + F.conv1d(x, self.conv_w.to(x.dtype), groups=x.shape[1]).transpose(1, 2)
        if self.anchor_gate:
            g = torch.sigmoid(self.gate_logit).to(ns.dtype)
            return self.norm_out(g * ns + (1 - g) * ne + m)
        return self.norm_out(s + m)


class DotRecurrent(EmbeddingAnchor):
    sample_steps = HuginnLM.sample_steps  # Huginn's sampler verbatim (uses mean_recurrence / backprop only)

    def __init__(self, config, arm, spec):
        super().__init__(config)  # identical base init (embed, B0..B3, head) for every arm of a seed
        self.arm, self.spec, self.f = arm, spec, spec['dotrec']
        f = self.f
        if f['t'] not in ('mlp', 'norm', 'linear', 'gate', 'adapter'):
            raise ValueError('Unknown translator kind')
        self.mean_recurrence, self.backprop = f['mean_recurrence'], f['backprop']
        # L35 options (pair layout only): coda = B3 kept as an unshared attention block after the head's translator and
        # in place of the DOT head FFN (Huginn's ending: ... -> coda -> norm -> tied head); final_t=False drops T_out
        self.coda, self.final_t = bool(f.get('coda')), f.get('final_t', True)
        if (not self.final_t and f.get('layout') != 'pair') or (self.coda and f.get('layout') not in ('pair', 'cycle3')):
            raise ValueError('final_t is defined for the pair layout; coda for the pair and cycle3 layouts')
        if self.coda and f.get('cycle_coda'):
            raise ValueError('coda (B3 added) and cycle_coda (M3 replaced) are exclusive')
        if not self.coda:
            del self.blocks[3]  # B0 runs once (prelude), B1 and B2 recur; B3 is not part of this model
        else:  # the coda replaces the head FFN: the readout is head_output_norm(coda(T_out(s, e)))
            del self.head_ffn, self.head_input_norm
        mlp = f['t'] in ('mlp', 'linear', 'adapter')  # (the base translators are replaced by every layout)
        self.translators = nn.ModuleList(Translator(config.d, f.get('t_ff', 0), bool(f.get('inject')), mlp)
                                         for _ in range(3))  # recipients: B1, B2, head
        for module in self.translators.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=.02)
        if f.get('scaled_init'):  # L31: GPT-2 style residual-output init std / sqrt(2 L), L = applications at r = mean
            layout = f.get('layout')
            apps = (2 * self.mean_recurrence + 2 if layout == 'cycle3'
                    else f.get('prelude_layers', 1) + f.get('core_layers', 2) * self.mean_recurrence
                    + self.coda * f.get('coda_layers', 1))
            if f.get('full_cycles'):  # L71: r whole M1 M2 M3 passes + the coda
                apps = 3 * self.mean_recurrence + 1
            with torch.no_grad():
                for block in self.blocks:
                    block.self_attn.o_proj.weight.mul_(1 / math.sqrt(2 * apps))
                    block.mlp.down_proj.weight.mul_(1 / math.sqrt(2 * apps))
        self.passes = 3  # set by the loop-screen trainer; unused (the recurrence count lives in self.f)
        self.aux = None
        self.eval_mode = {}
        self.train_steps = None  # (n_no_grad, k_grad) for the current training step
        # L77 (user): optim='huginn' trains DOT with Huginn's own recipe: ELLISAdam (update clipping, atan2 without eps,
        # decoupled weight decay 4e-5 on weight matrices) and the trapezoid schedule (6.8% warmup and cooldown). The
        # trainer uses a model's optimizer / lr when it has them; every other DOT arm keeps AdamW and our schedule.
        if f.get('optim') == 'huginn':
            self.optimizer, self.lr = self._huginn_optimizer, self._huginn_lr
        elif f.get('optim') == 'muon':  # L140 (user, 4 Dec): DOT with Parcae's MuonAdamW; our schedule is kept
            self.optimizer = self._muon_optimizer
            if f.get('sched') == 'parcae':  # L179: Parcae's schedule too (no warm-up, constant, 50% linear cool-down to 0)
                self.lr = self._parcae_lr
            elif f.get('sched') == 'warm_cool50':  # L185: separate the two changes - our 128-step warm-up + Parcae's 50%
                # cool-down; L207: f['warmup'] sets the warm-up length (128 by default)
                wu = int(f.get('warmup', 128))
                self.lr = self._warm_cool50_lr if wu == 128 else (
                    lambda step, total, peak: DotRecurrent._warm_cool50_lr(step, total, peak, warmup=wu))
            elif f.get('sched') is not None:
                raise ValueError('sched is parcae, warm_cool50 or unset')
        elif f.get('optim') is not None:
            raise ValueError('optim is huginn, muon or unset')

    def _muon_optimizer(self, peak):
        """The vendored Parcae MuonAdamW with the authors' grouping (2-D matrices -> Muon; embeddings, norms, vectors ->
        AdamW) and their settings (AdamW betas 0.8 / 0.95, eps 1e-10, no AdamW decay; Muon momentum warmed 0.85 -> 0.95
        over 300 steps, Muon weight decay 0.2 (768 / d)^2 decayed linearly to 0), as ParcaeOfficialLM.optimizer. Both
        groups get the same scheduled LR (ours: warm-up, constant, linear decay), as Parcae gives both its peak."""
        import sys
        from .parcae_official_lm import OPTIM, ROOT, compute_scaled_muon_wd
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from recpre_optim.muon_adamw import MuonAdamW, get_muon_param_groups
        # L225 (13 Dec): the vendored adamw_step / muon_step are torch.compiled once per parameter shape, and dynamo stops
        # at 8 shapes (fullgraph: a hard error). Arms with a few more distinct shapes (the t_sgate tensors at d1536) hit
        # it; raise the per-function limit. Compilation only - no numerical change.
        import torch._dynamo
        for _k in ('recompile_limit', 'cache_size_limit'):
            if hasattr(torch._dynamo.config, _k):
                setattr(torch._dynamo.config, _k, max(int(getattr(torch._dynamo.config, _k)), 64))
        o, total = OPTIM, max(int(self.spec['steps']), 1)
        wd = compute_scaled_muon_wd(o['muon_wd'], self.embed.weight.shape[1])
        # Code review F1 (12 Dec): 2-D *tables* of learned vectors (sand.code, we_codes, pair_codes, ...) are not linear
        # maps, but the vendored grouping sends every 2-D tensor whose name lacks an exempt word to Muon. Route a 2-D
        # parameter that is not a module '.weight' (and not a MASA atom) to AdamW by tagging its name; the state dict is
        # unchanged (only the names handed to the grouping are). Runs launched before 12 Dec 08:40 had these in Muon.
        # MoE-T review M1 (std2): the sparse MoE routers are classifier heads; train them with AdamW, no weight decay (the
        # common MoE + Muon practice; Muon's orthogonalised steps destabilise routing), as the embeddings
        cs = getattr(self, 'smoe_cfg', None)
        router_adamw = bool(cs is not None and cs.get('std2'))
        sand_router = getattr(self, 'sand_moe', None) is not None  # L239: the sandwich MoE router, as M1
        block_routers = {id(m.router.weight) for _, m in getattr(self, '_block_moes', ())}  # L243: as M1
        named = [((n + '.embed_table') if p.ndim == 2 and ((not n.endswith('.weight') and '.atoms.' not in n)
                                                          or (router_adamw and n.startswith('smoe.') and '.router.' in n)
                                                          or (sand_router and n.startswith('sand_moe.router.'))
                                                          or id(p) in block_routers)
                  else n, p) for n, p in self.named_parameters()]
        groups = get_muon_param_groups(named, adamw_lr=peak, adamw_betas=o['betas'],
                                       adamw_eps=o['eps'], adamw_wd=o['weight_decay'], muon_lr=peak,
                                       muon_momentum=o['muon_momentum'], muon_wd=wd, muon_ns_steps=o['muon_ns_steps'])

        class Scheduled(muon_skip_none(MuonAdamW)):
            t = 0

            @torch.no_grad()
            def step(self):
                frac = min(self.t / o['momentum_warmup_steps'], 1.)
                for g in self.param_groups:
                    if g['kind'] == 'muon':
                        g['weight_decay'] = max(0., wd * (1 - self.t / total))
                        g['momentum'] = o['momentum_warmup_start'] + frac * (o['muon_momentum'] - o['momentum_warmup_start'])
                super().step()
                self.t += 1

        return Scheduled(groups)

    def _huginn_optimizer(self, peak):
        from .full_methods import ELLISAdam, _no_decay
        decay = [p for n, p in self.named_parameters() if not _no_decay(n, p)]
        rest = [p for n, p in self.named_parameters() if _no_decay(n, p)]
        return ELLISAdam([dict(params=decay, weight_decay=self.f.get('weight_decay', 4e-5)),
                          dict(params=rest, weight_decay=0.)], lr=peak, betas=(.9, .95))

    @staticmethod
    def _parcae_lr(step, total, peak):
        cool = total // 2  # as ParcaeOfficialLM.lr (parcae-small yaml: trapezoid, warm-up 0, cool-down 50%)
        if step >= total - cool:
            return max(peak * (total - step) / cool, 0.)
        return peak

    @staticmethod
    def _warm_cool50_lr(step, total, peak, warmup=128):
        if step < warmup:  # as lr_at's warm-up (our default schedule)
            return peak * (step + 1) / warmup
        return DotRecurrent._parcae_lr(step, total, peak)

    @staticmethod
    def _huginn_lr(step, total, peak):
        w = c = round(.068 * total)  # as HuginnLM.lr (GH get_lr 'trapezoid', nebel yaml)
        if step < w:
            return peak * step / w
        if step > total - c:
            return max(peak * (total - step) / c, 0.)
        return peak

    def _checkpoint(self, k):
        """Whether the k gradient recurrences are checkpointed (full backprop). no_ckpt keeps their activations
        instead (identical values and gradients). The environment variable DOT_NO_CKPT_MAX caps the depth kept without
        checkpointing, for GPUs with less memory (local 40 GB A100s): a step with k > cap checkpoints. The spec, and so
        the result, is the same on every machine."""
        if not self.f.get('no_ckpt'):
            return True
        import os
        cap = int(os.environ.get('DOT_NO_CKPT_MAX', '0'))
        return bool(cap) and k > cap

    def _depth(self, i):
        """L96: () for every arm without a depth signal (unchanged calls), else (c(i),) for recurrence i (1-based)."""
        ds = getattr(self, 'depth_signal', None)
        return () if ds is None else (ds(i),)

    def _anchors(self, e):
        """W n(e) of every translator, computed once per forward when T is the we / weraw form: e is the same in every
        recurrence, so each recurrence would recompute the same product (identical values; gradients reach W and e
        through the one shared product). no_anchor_cache keeps the per-recurrence recomputation (tests)."""
        if self.f.get('t_form') not in ('we', 'weraw') or self.f.get('no_anchor_cache'):
            return None
        cs = getattr(self, 'smoe_cfg', None)
        if cs is None or not cs.get('std2'):
            return tuple(t.anchor(e) for t in self.translators)
        # MoE-T review M2 / M3 (std2): a translator whose W is replaced by the MoE computes no dead W n(e); with route
        # 'e' the MoE output depends on e only, so it is computed once per forward here (gradient and the one aux loss
        # included, as W n(e)); with route 's' it runs per recurrence in _tx (a[i] = W n(e) only if W is shared)
        out = []
        for i, t in enumerate(self.translators):
            if i not in self.smoe_idx:
                out.append(t.anchor(e))
                continue
            w = t.anchor(e) if cs['shared'] else None
            if cs['route'] == 'e':
                ne = t.norm_e(e)
                u = self.smoe[self.smoe_idx[i]](ne, ne)
                out.append(u if w is None else w + u.to(w.dtype))
            else:
                out.append(w)
        return tuple(out)

    def _recur(self, s, e, pos, segments, a=None):
        s = self.blocks[1](self.translators[0](s, e, anchor=None if a is None else a[0]), pos, segments)
        return self.blocks[2](self.translators[1](s, e, anchor=None if a is None else a[1]), pos, segments)

    def hidden(self, x, path=None, *, skip=None, segments=None, **kwargs):
        if skip is not None:
            raise ValueError('skip is not defined for the recurrent DOT')
        fuse = bool(getattr(self, '_fuse_r1', False)) and self.training and torch.is_grad_enabled()
        if fuse:  # L258e: the caller passes cat([x, x]); the prelude and loops run once on x, the readout on both states
            x = x[:x.shape[0] // 2]
        pos = torch.arange(x.shape[1], device=x.device).expand_as(x)
        e = self.blocks[0](self.embed(x) * math.sqrt(self.c.d), pos, segments)
        for block in getattr(self, 'prelude_extra', ()):  # L98: a 2-layer prelude (Huginn's (2, 4, 2))
            e = block(e, pos, segments)
        if getattr(self, 'pre_mlp', None) is not None:  # L84 analysis: extra e-side capacity, once per forward
            e = e + self.pre_mlp(self.pre_norm(e))
        # L285 (24 Dec, Codex / Gemini / Claude discussion): on a one-loop training step, p1_iso 's1' runs the loop without
        # gradient (the prelude learns from that step only through e entering T_out); 'pre' also detaches e (the prelude and
        # the input side of the tied embedding learn nothing from that step; T_out, coda, final norm and head still learn)
        iso1 = getattr(self, '_iso1', None) if (self.training and torch.is_grad_enabled()) else None
        if iso1 == 'pre':
            e = e.detach()
        s = torch.zeros_like(e) if self.f.get('s0') == 'zero' else e  # L52 analysis: zero initial state (Huginn-like)
        s0s = None if (self.training and torch.is_grad_enabled()) else self.eval_mode.get('s0_scale')
        if s0s is not None:  # 19 Dec (docs/DOT_RESEARCH_IDEAS_20261219.md section 1): evaluation-only initial-state scale
            s = e * float(s0s)
        if self.f.get('c1') is not None and self.training and torch.is_grad_enabled():
            self._c1_e = e.detach()  # C1: the prelude output, for the token groups (no gradient through the grouping)
        a = self._anchors(e)
        if getattr(self, 'anc_cfg', None) is not None:  # L251: prelude key / value anchors, once per forward
            self._anc_set(e)
        if self.training and torch.is_grad_enabled():
            n, k = self.train_steps if self.train_steps is not None else self.sample_steps(0)
        else:
            n, k = self.eval_mode.get('steps', self.mean_recurrence), 0
        for mod in getattr(self, '_pta', ()):  # R34: a fresh trace per forward; the last pass writes none
            mod.reset(int(n) + int(k))
        if self.f.get('apr') is not None:
            self._apr_u, self._apr_t = None, 0  # D1: the register's previous T_in output (normalised); the pass index
        if self.f.get('async') is not None or self.f.get('grr') is not None:
            self._p12_t = 0  # R13 P1 / P2: the pass counter of this forward
        if self.eval_mode and not (self.training and torch.is_grad_enabled()):
            self._check_eval_keys()
        cac = self.f.get('cac')
        if cac is not None:
            # D2 / CAC-DOT (council R09, Gemini): the loop anchor of passes >= 2 is scaled by tau, T_in = norm(s + tau W n(e)).
            # Training: tau ~ U[tmin, 1] once per forward (all its passes >= 2), so the core sees a range of anchor strengths;
            # evaluation: tau = 1 up to the training cap rmax, max(tmin, sqrt(rmax / R)) beyond it (eval_mode cac_tau fixes it)
            tmin = float(cac.get('tmin', .35))
            if self.training and torch.is_grad_enabled():
                if getattr(self, '_cac_gen', None) is None:
                    self._cac_gen = torch.Generator().manual_seed(int(cac.get('seed', 20261226)))
                fx = cac.get('fixed')  # ablation (R14): a fixed training tau instead of the random one
                self._cac_tau = float(fx) if fx is not None else tmin + (1. - tmin) * float(torch.rand((), generator=self._cac_gen))
            else:
                R, fixed = int(n) + int(k), self.eval_mode.get('cac_tau')
                self._cac_tau = (float(fixed) if fixed is not None else
                                 max(tmin, math.sqrt(float(cac['rmax']) / R)) if R > int(cac['rmax']) else 1.)
        if getattr(self, 'bud_in', None) is not None:
            # L269 (ELR-style budget conditioning; 22 Dec, the goal: low loops good AND the deep gain kept): every pass
            # and the readout know the forward's total depth R through learned offsets (zero-init) on the T_in / T_out
            # anchors, one per bucket ceil(log2 R) in 0..6 (1, 2, 3-4, 5-8, 9-16, 17-32, 33+)
            if a is None:
                raise ValueError('budget_cond needs the we anchor cache')
            bi = min(int(math.ceil(math.log2(max(n + k, 1)))), self.bud_in.shape[0] - 1)
            it = len(self.translators) - 1
            a = list(a)
            a[0] = a[0] + self.bud_in[bi].to(a[0].dtype)
            a[it] = a[it] + self.bud_out[bi].to(a[it].dtype)
            a = tuple(a)
        dt = x.device.type
        # as HuginnLM.hidden: no autocast weight cache in the no-grad recurrences (it would cut later gradients)
        amp = (torch.autocast(dt, dtype=torch.get_autocast_dtype(dt), cache_enabled=False)
               if torch.is_autocast_enabled(dt) else nullcontext())
        lk = ((lambda i: dict(loop=i)) if (getattr(self, 'loop_mods', None) or getattr(self, 'loop_layers', None)
                                            or self.f.get('t_first') or self.f.get('highway') is not None
                                            or self.f.get('multires') or self.f.get('prms') is not None
                                            or self.f.get('cprms') is not None or self.f.get('core_norm')
                                            or self.f.get('core_order_alt') or self.f.get('core_rev_alt')
                                            or self.f.get('sand') or self.f.get('loop_blocks') or self.f.get('layerdrop')
                                            or self.f.get('udrop') or self.f.get('ffn_later') or self.f.get('qkv_bank')
                                            or self.f.get('masa_loop') or self.eval_mode.get('loop_blocks')
                                            or self.f.get('tout_every') or self.f.get('t_roles') or self.f.get('bo')
                                            or self.f.get('bai') or self.f.get('cac') is not None)
              else (lambda i: {}))  # L145 / L155 / L164: loop index
        fbk, fb = bool(self.f.get('feedback')), None
        traj = [] if getattr(self, 'traj_wq', None) is not None else None  # L226: every recurrence's state
        # L262d (22 Dec: the full trajectory OOMed at Huginn depth's long tail; user: "the last loop attends to the hidden
        # states of the first few loops"): traj_keep = k keeps only s_1..s_k and the final state, with their loop indices
        tk, traj_t = self.f.get('traj_keep'), []
        # L257 (docs/DOT_DIRECT_SHORTCUTS_20261220.md, variant A; user, 20 Dec: train deep like Huginn while the early
        # passes stay good): at total depth R >= min_depth, the outputs of selected (pass, core block) applications are
        # kept with their own graph and alpha * their mean is added to the detached state entering pass R (training and
        # evaluation alike), so the final loss reaches those early block uses directly. R < min_depth: ordinary DOT
        sc, R = self.f.get('shortcut'), n + k
        sc_on = bool(sc) and R >= int(sc['min_depth'])
        # L262 (user, 21 Dec: "at r = 32 it may help - no backward into the early passes, or backward only through the
        # added branch"): tap_grad False keeps the taps fully detached; keep_s keeps the state's own graph at the merge
        # (needed with a multi-pass backprop window, where the L257 detach would cut it to one pass)
        self._taps = []
        self._tap_grad = self.training and torch.is_grad_enabled() and (not sc or bool(sc.get('tap_grad', True)))

        def _merge(s_):
            if not sc_on:
                return s_
            if len(self._taps) != len(sc['taps']) or any(t >= int(sc['min_depth']) for t, _ in sc['taps']):
                raise RuntimeError('shortcut: every tap must come from a pass before the final one (plain core only)')
            tap = torch.stack(self._taps).mean(0)
            self._taps = []  # the merged state's graph keeps them; free the list
            return (s_ if sc.get('keep_s') else s_.detach()) + float(sc['alpha']) * tap.to(s_.dtype)

        # L262b (user, 21 Dec: "pass the low loops' output into T_out or into the last loop's input?"): tout_tap adds
        # alpha x the loop-1 state to the state T_out reads, at every exit depth >= min_depth (training and evaluation),
        # so T_out and the coda see a one-loop state in every deep step; with grad, loop 1 keeps its own graph (the
        # gradient reaches it only through this added branch), the main path is unchanged
        # L262c (user, 21 Dec: "or add it before T_in at every loop - weighted"): s1_every adds g x the loop-1 state to the
        # state entering every later loop (before its T_in), g a learned scalar (zero-init: the start equals DOT); the
        # loop-1 state keeps its own graph as for tout_tap
        tt, se, self._tt = self.f.get('tout_tap'), bool(self.f.get('s1_every')), None
        if tt and not self._late_on(tt.get('from')):  # L277: sct only in the last part of training (and after it)
            tt = None
        cap = tt is not None or se or getattr(self, 's1_gate_g', None) is not None  # L270 s1_gate reads s_1 too
        tt_grad = cap and bool((tt or {}).get('grad', True)) and self.training and torch.is_grad_enabled()
        if cap and (fuse or sc or traj is not None or fbk or self.f.get('full_backprop') or getattr(self, '_pack_rows', None)
                    or getattr(self, 'tout_lens', None) is not None or not self.final_t):
            raise ValueError('tout_tap / s1_every support the plain recipe with T_out only')
        g1 = self.s1_every_g if se else None
        if fuse:
            # L258e (user, 21 Dec: run once and reuse it - a one-loop branch from the same forward): loop 1 runs once with
            # gradient; its state is read out (the one-loop prediction) and the deep path continues from it - attached when
            # loop 1 lies inside the backprop window (n == 0), else detached as in the ordinary truncated forward. One readout
            # on both states stacked on the batch axis. Values and gradients equal two separate forwards (tests/test_dot_l258e).
            if (traj is not None or fbk or sc or self.f.get('full_backprop') or lk(1) or self._depth(1) or segments is not None
                    or self.f.get('s0') == 'zero' or getattr(self, 'tin_coda_g', None) is not None or getattr(self, 'anc_cfg', None) is not None or n + k < 2 or k < 1):
                raise ValueError('aux_r1_fused supports the plain recipe at depth >= 2 only')
            s1 = self._recur(s, e, pos, segments, a)
            sR = s1 if n == 0 else s1.detach()
            with torch.no_grad(), amp:
                for i in range(max(n - 1, 0)):
                    sR = self._recur(sR, e, pos, segments, a)
            for j in range(k - 1 if n == 0 else k):
                sR = self._recur(sR, e, pos, segments, a)
            a2 = None if a is None else tuple(None if t is None else torch.cat([t, t], 0) for t in a)
            self._exit_r = int(n + k)
            self._r1_rows = s1.shape[0]  # L267: the first half exits at depth 1
            # L269 r1_iso: the one-loop loss reaches only the readout (its state and e detached): the core and the
            # prelude learn from the deep exit alone, as in plain deep training
            iso = bool(self.f.get('r1_iso'))
            s1r, e1 = (s1.detach(), e.detach()) if iso else (s1, e)
            if iso and a2 is not None:
                a2 = tuple(None if t is None else torch.cat([t[:s1.shape[0]].detach(), t[s1.shape[0]:]], 0) for t in a2)
            try:
                return self._out(torch.cat([s1r, sR], 0), torch.cat([e1, e], 0), torch.cat([pos, pos], 0), segments, a2)
            finally:
                self._r1_rows = None
        pk = getattr(self, '_pack_rows', None)
        if pk and self.training and torch.is_grad_enabled():
            # L259 (docs/DOT_TRAINING_AT_TWO_DEPTHS_20261220.md, idea 1): rows [:pk] train at depth 1 and rows [pk:] at
            # depth n + k in one forward. Group B alone runs its first n passes without gradient and its next k - 1 with
            # gradient; the final pass (T_in, core) and the readout run once on all rows (A enters it with s = e).
            if (traj is not None or fbk or sc or self.f.get('full_backprop') or lk(1) or self._depth(1) or segments is not None
                    or self.f.get('s0') == 'zero' or getattr(self, 'tin_coda_g', None) is not None or getattr(self, 'anc_cfg', None) is not None or k < 1):
                raise ValueError('pack_r1 supports the plain recipe only')
            eB, pB, sB = e[pk:], pos[pk:], s[pk:]
            aB = None if a is None else tuple(None if t is None else t[pk:] for t in a)
            with torch.no_grad(), amp:
                for i in range(n):
                    sB = self._recur(sB, eB, pB, segments, aB)
            for j in range(k - 1):
                sB = self._recur(sB, eB, pB, segments, aB)
            s = self._recur(torch.cat([s[:pk], sB], 0), e, pos, segments, a)
            self._exit_r = int(n + k)
            return self._out(s, e, pos, segments, a)
        ex = None if (self.training and torch.is_grad_enabled()) else self.eval_mode.get('extrap')
        prev_s = None
        # SCM, signed critical momentum (25 Dec; Codex / Gemini / Claude council): pass t maps x_(t-1) to s_t = F(x_(t-1)).
        # From t = start (3) on, per token: the secant gain along the last step lam = <u, v> / |u|^2 (u = x_(t-1) - x_(t-2),
        # v = s_t - s_(t-1)), clipped to +-clip, its fit c = cos^2(u, v), and the critically damped momentum
        # mu = g c lam / (1 + sqrt(1 - lam))^2 (Nesterov-like for lam > 0, averaging for lam < 0, none at lam = 0) give the next
        # input x_t = s_t + mu (s_t - s_(t-1)); T_out reads s_R. lam, c carry no gradient; |u|^2 and |v|^2 get the floor
        # eps_rel |s_t|^2 (Gemini: steps below ~1% of the state are rounding noise, mu -> 0 there). g = tanh(theta), theta a
        # zero-init scalar (the start equals DOT). eval_mode: scm_g fixes g (0 = off; also on a plain checkpoint), scm_mu
        # fixes mu, scm_noconf drops c, scm_rule 'abs' / 'aitken' (ablations), scm_record keeps (t, lam, c) in self._scm_rec
        cev = getattr(self, '_cqp_eval', None)
        if cev is not None and self.f.get('cqp') is not None:  # G7: evaluation overrides, cleared in training; R for mu_R
            cev.clear()
            cev['R'] = int(n + k)
            if not (self.training and torch.is_grad_enabled()):
                cev['R'] = int(self.eval_mode.get('cqp_budget', n + k))  # RV01 F2: L_{8 | mu_32} control
                cev.update(off=bool(self.eval_mode.get('cqp_off')), freeze=self.eval_mode.get('cqp_freeze'),
                           mu=self.eval_mode.get('cqp_mu'), dir=bool(self.eval_mode.get('cqp_dir')),
                           scale=bool(self.eval_mode.get('cqp_scale')))
        hev = getattr(self, '_helix_eval', None)
        if hev is not None and self.f.get('helix') is not None:  # G2: evaluation overrides, cleared in training
            hev.clear()
            if not (self.training and torch.is_grad_enabled()):
                hev.update(R=int(self.eval_mode.get('helix_budget', n + k)),  # RV01 F2: helix_budget (L_{8 | A_32})
                           mode=self.eval_mode.get('helix_mode'), freeze=self.eval_mode.get('helix_freeze'),
                           off=bool(self.eval_mode.get('helix_off')))
        rot_w = getattr(self, 'loop_rot_w', None)
        rot_ang = None
        if rot_w is not None:
            if sc_on or cap or fbk or traj is not None or ex is not None or fuse or pk or self.f.get('scm') is not None:
                raise ValueError('loop_rot: plain core loop only')
            om = getattr(self, 'loop_rot_omega', None)
            rot_ang = rot_w.float() * om if om is not None else rot_w.float()
            ev_r = {} if (self.training and torch.is_grad_enabled()) else self.eval_mode
            # evaluation only: None (absolute), ('pi', R_ref) or ('yarn', R_ref, alpha, beta); rot_budget sets the depth the
            # scaling is computed for (default: this forward's depth) - Codex's control L_{8 | A_32} runs 8 passes with A_32
            mode = ev_r.get('rot_scale')
            R_static = None
            st_ = (self.f.get('loop_rot') or {}).get('static')  # 26 Dec: a fixed (YaRN fine-tune style) angle scaling,
            if mode is None and st_ is not None and not ev_r.get('rot_nostatic'):  # in training and evaluation alike
                mode, R_static = tuple(st_[:-1]), float(st_[-1])
            dy_ = (self.f.get('loop_rot') or {}).get('dynamic')  # Gemini (R08): dynamic scaling in training and
            if mode is None and dy_ is not None and not ev_r.get('rot_nostatic'):  # evaluation, s = max(1, R / R_ref)
                mode = tuple(dy_)
            if mode is not None:
                R_ref = float(mode[1])
                R_now = float(R_static if R_static is not None else ev_r.get('rot_budget', n + k))
                s_fac = max(1.0, R_now / R_ref)
                if mode[0] == 'pi':  # position interpolation: every angle compressed into the trained range
                    rot_ang = rot_ang / s_fac
                elif mode[0] == 'yarn':  # NTK-by-parts: planes that turn fewer than alpha (beta) full turns over R_ref
                    turns = rot_ang.detach().abs() * R_ref / (2 * math.pi)  # are interpolated (kept)
                    a_, b_ = float(mode[2]), float(mode[3])
                    ramp = ((turns - a_) / max(b_ - a_, 1e-6)).clamp(0, 1)  # 0: interpolate, 1: keep
                    rot_ang = rot_ang * (ramp + (1 - ramp) / s_fac)
                else:
                    raise ValueError(f'rot_scale {mode!r}')
            z = getattr(self, 'loop_rot_z', None)
            dec = (torch.sigmoid(z.float()).repeat_interleave(rot_ang.shape[0] // z.shape[0]) if z is not None
                   else torch.ones_like(rot_ang))  # per-group decay, broadcast over the group's contiguous planes
            # Evaluation-only depth extrapolation of the trained rotation (council, 25 Dec), R > R_ref only:
            #   rot_cle = (R_ref, a, b): Gemini's G1 - per plane gamma_i = ramp_i + (1 - ramp_i) R_ref / R (NTK-by-parts:
            #     planes turning fewer than a turns over R_ref passes are interpolated, more than b kept); the angle becomes
            #     gamma theta, the decay c^gamma, and the core input a retraction
            #     norm((1 - gamma) u_prev + gamma (A_gamma s + a_in)) with the same gamma on both coordinates of a plane
            #   rot_iso = (R_ref, a, b, beta): the YaRN angles with one isotropic retraction step (R_ref / R)^beta (control)
            #   rot_aff = R_ref: Codex's A - the fractional power of the affine map P(s) = A s + a_in, h = (R_ref - 1) /
            #     (R - 1): P_h(s) = A^h s + (1 - z^h) / (1 - z) a_in per plane (z = c e^{i theta}; the limit h at z -> 1)
            cle, iso, aff = ev_r.get('rot_cle'), ev_r.get('rot_iso'), ev_r.get('rot_aff')
            if sum(v is not None for v in (cle, iso, aff, mode)) > 1:
                raise ValueError('one rotation extrapolation scheme at a time')
            rot_eta, rot_aff_b = None, None
            R_now = float(ev_r.get('rot_budget', n + k))
            if cle is not None or iso is not None:
                cfg_ = cle if cle is not None else iso
                R_ref = float(cfg_[0])
                if R_now > R_ref:
                    turns = rot_ang.detach().abs() * R_ref / (2 * math.pi)
                    ramp = ((turns - float(cfg_[1])) / max(float(cfg_[2]) - float(cfg_[1]), 1e-6)).clamp(0, 1)
                    gam = ramp + (1 - ramp) * (R_ref / R_now)
                    rot_ang = rot_ang * gam
                    if cle is not None:
                        dec = dec ** gam
                        rot_eta = gam.repeat_interleave(2)
                    else:
                        rot_eta = torch.full((2 * rot_ang.shape[0],), (R_ref / R_now) ** float(iso[3]), device=rot_ang.device)
            if aff is not None and R_now > float(aff):
                h = (float(aff) - 1) / (R_now - 1)
                zr, zi = dec * torch.cos(rot_ang), dec * torch.sin(rot_ang)  # z = c e^{i theta}
                dh = dec ** h
                zhr, zhi = dh * torch.cos(h * rot_ang), dh * torch.sin(h * rot_ang)  # z^h
                nr, ni = 1 - zhr, -zhi  # 1 - z^h
                dr, di = 1 - zr, -zi  # 1 - z
                den = dr * dr + di * di
                small = den < 1e-10
                br = torch.where(small, torch.full_like(den, h), (nr * dr + ni * di) / den.clamp_min(1e-30))
                bi = torch.where(small, torch.zeros_like(den), (ni * dr - nr * di) / den.clamp_min(1e-30))
                rot_aff_b = (br - 1, bi)  # the anchor gains (beta_h - 1) a_in on top of the a_in T_in adds itself
                rot_ang, dec = h * rot_ang, dh
            rot_c, rot_s = torch.cos(rot_ang) * dec, torch.sin(rot_ang) * dec
        rot_pass = {'t': 0}

        def rotate(x):
            if rot_ang is None:
                return x
            rot_pass['t'] += 1
            if rot_pass['t'] < getattr(self, 'loop_rot_from', 1):
                return x
            xf = x.float()
            x0, x1 = xf[..., 0::2], xf[..., 1::2]
            out = torch.stack([x0 * rot_c - x1 * rot_s, x0 * rot_s + x1 * rot_c], -1).flatten(-2)
            if rot_aff_b is not None:  # Codex's A: + (beta_h - 1) a_in, a complex gain per plane
                a0f = (self.translators[0].anchor(e) if a is None else a[0]).float()
                b0, b1 = a0f[..., 0::2], a0f[..., 1::2]
                out = out + torch.stack([b0 * rot_aff_b[0] - b1 * rot_aff_b[1], b0 * rot_aff_b[1] + b1 * rot_aff_b[0]],
                                        -1).flatten(-2)
            return out.to(x.dtype)

        # Depth-extrapolation council (25 Dec), evaluation-only probes on a trained plain fit (no parameters, no training):
        #   dyarn = (gamma, R0, rank): Gemini's Depth-YaRN retraction - from pass 2 on, the core input is
        #     T_in(eta s + (1 - eta)(u_prev - a_in)) = norm_out(u_prev + eta (s - u_prev + a_in)), with u_prev the previous
        #     T_in output and eta_k = (1 - r_k) + r_k / max(1, (R / R0)^gamma) (r_k = 0 on the fastest half of the channels
        #     by rank in [0, 1], a linear ramp to 1 on the slowest half); R <= R0 is unchanged
        #   rdc = (alpha, K): Gemini's re-centred anchor - after every K passes the T_in anchor becomes
        #     mlp((1 - alpha) n_e(e) + alpha n_e(T_out(s, e))); the head's anchor is kept
        #   state_rec = set of passes: keep those passes' states (float, CPU) in self._state_rec
        ev_x = {} if (self.training and torch.is_grad_enabled()) else self.eval_mode
        dyarn, rdc, srec = ev_x.get('dyarn'), ev_x.get('rdc'), ev_x.get('state_rec')
        self._state_rec = {} if srec else None
        eta_dx = rot_eta if rot_w is not None else None  # G1 / iso retraction of the rotation fits (from pass 2)
        if dyarn is not None or rdc is not None:
            if rot_w is not None or self.f.get('scm') is not None or sc_on or cap or fbk or ex is not None or fuse or pk:
                raise ValueError('dyarn / rdc: plain loop only')
            if k:
                raise ValueError('dyarn / rdc are evaluation-only (no gradient passes)')
        if dyarn is not None:
            gam, R0, rank = float(dyarn[0]), float(dyarn[1]), dyarn[2].to(e.device).float()
            sfac = max(1.0, (float(n + k) / R0) ** gam)
            ramp = ((rank - 0.5) / 0.5).clamp(0, 1)
            eta_dx = (1 - ramp) + ramp / sfac
            if sfac == 1.0:
                eta_dx = None
        dx_prev = {'u': None}

        def dx_pre(s_in, i_pass):  # before pass i_pass (1-based): returns the state handed to _recur
            if eta_dx is None:
                return s_in
            a0 = self.translators[0].anchor(e) if a is None else a[0]
            if i_pass >= 2 and dx_prev['u'] is not None:
                s_in = (eta_dx * s_in.float() + (1 - eta_dx) * (dx_prev['u'].float() - a0.float())).to(s_in.dtype)
            dx_prev['u'] = self._tx(0, s_in, e, a)
            return s_in

        clpc = self.f.get('clpc')
        clpc_q = {'q': None}
        if clpc is not None:
            if (rot_w is not None or sc_on or cap or fbk or traj is not None or ex is not None or fuse or pk
                    or self.f.get('scm') is not None or not isinstance(getattr(self.translators[0], 'mlp', None), nn.Linear)):
                raise ValueError('clpc: plain loop with the linear we injection only')
            eta_R = min(1.0, float(clpc.get('eta_ref', 8)) / float(n + k))
            ne_c = self.translators[0].norm_e(e).float()
            # evaluation-only ablations (Codex, 25 Dec): 'zero_pred' (prediction 0, the integrated anchor kept),
            # 'perm_pred' (another row's prediction), 'g0' (gate off); clpc_cos: keep the mean cosine of the prediction
            # with n_e(e_i) per pass in self._clpc_cos
            ev_c = {} if (self.training and torch.is_grad_enabled()) else self.eval_mode
            c_abl = ev_c.get('clpc_ablate')
            self._clpc_cos = [] if ev_c.get('clpc_cos') else None

        def clpc_a(s_in, t_pass):  # the anchor tuple handed to pass t_pass
            if clpc is None:
                return a
            if t_pass >= 2:
                # Gemini (25 Dec): the main path uses the predictor without gradient (sg(A), sg(B)); A, B learn only from
                # their own prediction loss 1 - cos(B A sg(s_{i-1}), sg(n_e(e_i))) at the last pass of a training step,
                # so the body (prelude, core, T_in, T_out, coda, head) learns from the NLL alone
                pred = F.rms_norm((s_in[:, :-1].float() @ self.clpc_A.detach().float()) @ self.clpc_B.detach().float(),
                                  (self.c.d,))
                if (self.training and torch.is_grad_enabled() and t_pass == n + k
                        and float(clpc.get('pred_loss', 1.)) > 0):
                    pa = (s_in[:, :-1].detach().float() @ self.clpc_A.float()) @ self.clpc_B.float()
                    cosv = F.cosine_similarity(pa, ne_c[:, 1:].detach(), dim=-1)
                    if segments is not None:
                        keep = (segments[:, 1:] == segments[:, :-1]).float()
                        cosv = (cosv * keep).sum() / keep.sum().clamp_min(1.)
                    else:
                        cosv = cosv.mean()
                    self._clpc_aux = float(clpc.get('pred_loss', 1.)) * (1 - cosv)
                if self._clpc_cos is not None:
                    self._clpc_cos.append((t_pass, float(F.cosine_similarity(pred, ne_c[:, 1:], dim=-1).mean())))
                if c_abl == 'zero_pred':
                    pred = torch.zeros_like(pred)
                elif c_abl == 'perm_pred':
                    pred = torch.roll(pred, 1, 0)
                elif c_abl not in (None, 'g0'):
                    raise ValueError(f'clpc_ablate {c_abl!r}')
                eps = torch.cat([torch.zeros_like(ne_c[:, :1]), ne_c[:, 1:] - pred], 1)
                if segments is not None:  # no error across a document boundary (Gemini)
                    eps = eps * torch.cat([torch.zeros_like(segments[:, :1]),
                                           (segments[:, 1:] == segments[:, :-1]).to(segments.dtype)], 1)[..., None].float()
                # Gemini (25 Dec): an EMA, q <- (1 - eta_R) q + eta_R eps, bounded at any depth; eta_R = 1 at R <= eta_ref
                # (q = the current error), smaller steps beyond (accum 'sum': the first form, q <- q + eta_R eps)
                if clpc.get('accum', 'ema') == 'sum':
                    clpc_q['q'] = eta_R * eps if clpc_q['q'] is None else clpc_q['q'] + eta_R * eps
                else:
                    clpc_q['q'] = eta_R * eps if clpc_q['q'] is None else (1 - eta_R) * clpc_q['q'] + eta_R * eps
            if clpc_q['q'] is None or c_abl == 'g0':
                return a
            a0 = self.translators[0].anchor(e) if a is None else a[0]
            inj = self.translators[0].mlp((self.clpc_g.float() * clpc_q['q']).to(a0.dtype))
            return (a0 + inj, *(a[1:] if a is not None else (None,)))

        flt = self.f.get('flt') if getattr(self, 'flt_theta', None) is not None else None
        iad = self.f.get('iadot') if getattr(self, 'ia_g', None) is not None else None
        if (flt is not None or iad is not None) and (rot_w is not None or clpc is not None or sc_on or cap or fbk
                                                      or traj is not None or ex is not None or fuse or pk
                                                      or self.f.get('scm') is not None):
            raise ValueError('flt / iadot: plain loop only')
        ev_f = {} if (self.training and torch.is_grad_enabled()) else self.eval_mode
        # FLT (council-agreed form, 25 Dec): H = p + i q; before pass t >= 2, H <- z (H + sin(omega) d), z = r e^{i omega},
        # d = s_{t-1} - e (Gemini: active from pass 2); T_in reads s + g * Im(H). Writing before the turn gives the newest
        # input a gradient path (Codex); the sin(omega) write keeps the amplitude bounded under frequency scaling (Gemini).
        # Evaluation: flt_mode ('pi', R_ref) | ('yarn', R_ref, a, b) (gamma ramp on the turns over R_ref passes: omega gamma,
        # r^gamma) | ('yarnamp', R_ref, a, b) (yarn with Codex's constant-input amplitude kept, Im(z / (1 - z)));
        # flt_off (g = 0); flt_freeze f (H fixed after pass f); flt_hold f (keep writing d_f after pass f)
        flt_st = {'p': None, 'q': None, 'd_hold': None}
        if flt is not None:
            om_f = self.flt_omega.float()
            r_f = torch.exp(-om_f / math.pi)
            amp_f = torch.ones_like(om_f)
            fm, R_f = ev_f.get('flt_mode'), float(ev_f.get('flt_budget', n + k))
            if fm is None and flt.get('dynamic') is not None and not ev_f.get('flt_nodynamic'):
                fm = tuple(flt['dynamic'])  # R08: the scaling in training too (a YaRN-style fine-tune), s = max(1, R / R_ref)
            if fm is not None and R_f > float(fm[1]):
                R_ref = float(fm[1])
                if fm[0] == 'pi':
                    gam = torch.full_like(om_f, R_ref / R_f)
                elif fm[0] in ('yarn', 'yarnamp'):
                    turns = om_f * R_ref / (2 * math.pi)
                    ramp = ((turns - float(fm[2])) / max(float(fm[3]) - float(fm[2]), 1e-6)).clamp(0, 1)
                    gam = ramp + (1 - ramp) * (R_ref / R_f)
                else:
                    raise ValueError(f'flt_mode {fm!r}')
                om_n, r_n = om_f * gam, r_f ** gam
                if fm[0] == 'yarnamp':  # keep the response to a constant input: Im(z / (1 - z)) sin(omega) per channel
                    def resp(o, r):
                        zr, zi = r * torch.cos(o), r * torch.sin(o)
                        den = (1 - zr) ** 2 + zi ** 2
                        return torch.sin(o) * zi / den.clamp_min(1e-12)
                    amp_f = resp(om_f, r_f) / resp(om_n, r_n).clamp_min(1e-12)
                om_f, r_f = om_n, r_n
            c_f, s_f, w_f = r_f * torch.cos(om_f), r_f * torch.sin(om_f), torch.sin(om_f) * amp_f
            g_f = torch.tanh(self.flt_theta.float())

        def flt_pre(s_in, t_pass):  # the state handed to pass t_pass (T_in reads s + g Im(H))
            if flt is None or t_pass < 2:
                return s_in
            if flt_st['p'] is None:
                flt_st['p'] = torch.zeros_like(s_in, dtype=torch.float32)
                flt_st['q'] = torch.zeros_like(s_in, dtype=torch.float32)
            fz, hd = ev_f.get('flt_freeze'), ev_f.get('flt_hold')
            if fz is None or t_pass <= int(fz):
                d_ = s_in.float() - e.float()
                if hd is not None:
                    if t_pass <= int(hd):
                        flt_st['d_hold'] = d_
                    else:
                        d_ = flt_st['d_hold']
                up = flt_st['p'] + w_f * d_
                p_, q_ = c_f * up - s_f * flt_st['q'], s_f * up + c_f * flt_st['q']
                flt_st['p'], flt_st['q'] = p_, q_
            if ev_f.get('flt_off'):
                return s_in
            return (s_in.float() + g_f * flt_st['q']).to(s_in.dtype)

        self._lat_st = None
        if getattr(self, 'lat_g', None) is not None:
            if (rot_w is not None or clpc is not None or flt is not None or iad is not None or sc_on or cap or fbk
                    or traj is not None or ex is not None or fuse or pk or self.f.get('scm') is not None or self.sand is not None
                    or self.t_mid is not None or (self.f.get('full_backprop') and self.training)):
                raise ValueError('lateral: plain loop only')
            self._lat_st = dict(t=0, dbar=[None] * (2 + len(self.core_extra)),
                                eta=min(1.0, 8.0 / float(ev_f.get('lat_budget', n + k))),  # RV01 F2: lat_budget
                                off=bool(ev_f.get('lat_off')), freeze=ev_f.get('lat_freeze'))
        rer = self.f.get('rer') if getattr(self, 'rer_Wq', None) is not None else None
        rer_st = {'r': None, 'm': None, 'q1': None, 'r1': None}
        if rer is not None:
            if (rot_w is not None or clpc is not None or flt is not None or iad is not None or sc_on or cap or fbk
                    or traj is not None or ex is not None or fuse or pk or self.f.get('scm') is not None):
                raise ValueError('rer: plain loop only')
            ne_r = F.rms_norm(e.float(), (self.c.d,))
            kr = F.normalize(ne_r @ self.rer_Wk.float(), dim=-1)
            vr_all = ne_r @ self.rer_Wv.float()
            vr = torch.cat([vr_all[:, 1:], torch.zeros_like(vr_all[:, :1])], 1)  # v_j = n(e_{j+1}) Wv
            T_ = e.shape[1]
            mask_r = torch.ones(T_, T_, dtype=torch.bool, device=e.device).tril(-1)  # j < i
            if segments is not None:
                mask_r = mask_r[None] & (segments[:, :, None] == segments[:, None, :])
            else:
                mask_r = mask_r[None]
            sq_r = math.sqrt(float(kr.shape[-1]))

        def rer_anchor(s_in, t_pass, a_t):
            if rer is None or t_pass < 2:
                return a_t
            qn = F.normalize(F.rms_norm(s_in.float(), (self.c.d,)) @ self.rer_Wq.float(), dim=-1)
            if rer_st['r'] is None:
                rer_st['r'], rer_st['r1'], rer_st['q1'] = qn, qn, qn
                rer_st['m'] = torch.zeros_like(vr)
            fz = ev_f.get('rer_freeze')
            if not ev_f.get('rer_off') and (fz is None or t_pass <= int(fz)):
                q_use = rer_st['q1'] if ev_f.get('rer_q1') else qn
                r_use = rer_st['r1'] if ev_f.get('rer_r1') else rer_st['r']
                bb = torch.relu(torch.einsum('bir,bjr->bij', r_use, kr))
                lg = sq_r * torch.einsum('bir,bjr->bij', q_use, kr) + torch.log(bb + 1e-6)
                lg = lg.masked_fill(~mask_r, float('-inf'))
                at = torch.nan_to_num(torch.softmax(lg, -1), nan=0.)  # rows without a valid prefix: no update
                cb = at * bb
                rer_st['r'] = rer_st['r'] - torch.einsum('bij,bjr->bir', cb, kr)
                rer_st['m'] = rer_st['m'] + torch.einsum('bij,bjr->bir', cb * bb, vr)
                if ev_f.get('rer_rec') is not None:  # evaluation: per-token residual energy E_t and evidence B_t
                    ev_f['rer_rec'].append((t_pass, rer_st['r'].pow(2).sum(-1).detach().cpu(), (cb * bb).sum(-1).detach().cpu()))
            if ev_f.get('rer_off'):
                return a_t
            a0 = self.translators[0].anchor(e) if a_t is None else a_t[0]
            return ((a0.float() + rer_st['m'] @ self.rer_Wo.float()).to(a0.dtype), *(a_t[1:] if a_t is not None else (None,)))

        ia_st = {'p': None, 's_in': None, 'a': None}
        if iad is not None:
            eta_ia = 1.0 if ev_f.get('ia_eta1') else min(1.0, float(iad.get('eta_ref', 8)) / float(ev_f.get('ia_budget', n + k)))
            kap = torch.sigmoid(self.ia_zeta.float())

        def ia_anchor(s_in, t_pass, a_t):  # the anchor tuple for pass t_pass under IA-DOT
            if iad is None:
                return a_t
            a0 = self.translators[0].anchor(e) if a_t is None else a_t[0]
            if t_pass >= 2 and ia_st['s_in'] is not None and not ev_f.get('ia_off'):
                u_prev = self.translators[0](ia_st['s_in'], e, anchor=ia_st['a']).float()
                dl = F.rms_norm(s_in.float(), (self.c.d,)) - F.rms_norm(u_prev, (self.c.d,))
                fz = ev_f.get('ia_freeze')
                ia_st['n'] = ia_st.get('n', 0) + 1
                if ev_f.get('ia_memless'):  # Codex's control: the same response to a constant d, without the history
                    ia_st['p'] = (1 - (1 - kap * eta_ia) ** ia_st['n']) / kap * dl
                elif fz is None or t_pass <= int(fz):
                    ia_st['p'] = eta_ia * dl if ia_st['p'] is None else (1 - kap * eta_ia) * ia_st['p'] + eta_ia * dl
            a_new = a0 if ia_st['p'] is None else (a0.float() + self.ia_g.float() * ia_st['p']).to(a0.dtype)
            ia_st['s_in'], ia_st['a'] = s_in, a_new
            return (a_new, *(a_t[1:] if a_t is not None else (None,)))

        scm_cfg = self.f.get('scm')
        ev = {} if (self.training and torch.is_grad_enabled()) else self.eval_mode
        scm = None
        if scm_cfg is not None or ev.get('scm_g') is not None:
            if (sc_on or cap or fbk or traj is not None or ex is not None or fuse or pk
                    or getattr(self, 'elr_wb', None) is not None):
                raise ValueError('scm: plain core loop only')
            sp = dict(start=3, clip=.75, conf=True, eps_rel=1e-4, **(scm_cfg or {}))
            g_scm = float(ev['scm_g']) if ev.get('scm_g') is not None else torch.tanh(self.scm_theta.float())
            mu_fix, conf = ev.get('scm_mu'), sp['conf'] and not ev.get('scm_noconf')
            rule = ev.get('scm_rule', 'critical')
            if rule not in ('critical', 'abs', 'aitken'):
                raise ValueError(f'scm_rule {rule}')
            rec = [] if ev.get('scm_record') else None
            self._scm_rec = rec
            hist, R_scm = {'t': 0, 'x': None, 's': None}, n + k

            def scm(x_in, s_out):
                hist['t'] += 1
                t, x_p, s_p = hist['t'], hist['x'], hist['s']
                hist['x'], hist['s'] = x_in, s_out
                if t < sp['start'] or x_p is None or (t == R_scm and rec is None):
                    return s_out
                with torch.no_grad():
                    u, v, so = x_in.float() - x_p.float(), s_out.float() - s_p.float(), s_out.float()
                    ref = sp['eps_rel'] * so.pow(2).sum(-1, keepdim=True) + 1e-12
                    uv = (u * v).sum(-1, keepdim=True)
                    uu = u.pow(2).sum(-1, keepdim=True) + ref
                    lam = (uv / uu).clamp(-sp['clip'], sp['clip'])
                    c = uv.pow(2) / (uu * (v.pow(2).sum(-1, keepdim=True) + ref)) if conf else torch.ones_like(lam)
                    if rule == 'aitken':  # ablation (eval): per-token Aitken / Irons-Tuck step, mu = c lam / (1 - lam)
                        base = c * lam / (1 - lam)
                    else:
                        base = c * lam / (1 + torch.sqrt(1 - lam)).pow(2)
                        if rule == 'abs':  # ablation (Codex): the same size without the sign
                            base = base.abs()
                    if rec is not None:
                        rec.append((t, lam.squeeze(-1).cpu(), c.squeeze(-1).cpu()))
                if t == R_scm:  # the final state is read out as it is
                    return s_out
                mu = torch.full_like(base, float(mu_fix)) if mu_fix is not None else g_scm * base
                return s_out + (mu * (s_out.float() - s_p.float())).to(s_out.dtype)
        # G5 / SN-BP2 (Gemini, 25 Dec; council-agreed, gated on a gradient check): in training with n >= 1 no-grad passes and
        # k >= 2 gradient passes, the first gradient pass's output is bridged, s <- sg(s) + alpha (s - sg(s)) (forward
        # unchanged), alpha = (1 - lam^(n+1)) / (1 - lam) per token, lam = clip(cos^2(u, v) <u, v> / (|u|^2 + ref), 0, 0.65),
        # u = s_n - s_(n-1), v = s_(n+1) - s_n: a finite Neumann sum for the truncated passes along the secant direction
        snb = (self.f.get('snbp') is not None and self.training and torch.is_grad_enabled() and n >= 1 and k >= 2)
        if snb and (rot_w is not None or clpc is not None or flt is not None or iad is not None or rer is not None or sc_on or cap or fbk
                    or traj is not None or fuse or pk or self.f.get('scm') is not None or iso1):
            raise ValueError('snbp: plain loop only')
        sn_st = {'prev': None, 'cur': None}
        with torch.no_grad(), amp:
            for i in range(n):
                if snb and i == n - 1:
                    sn_st['prev'] = s
                if ex is not None:  # L276: evaluation-only - keep the state entering the last pass
                    prev_s = s
                if sc_on and i + 1 == R:  # evaluation: the final pass is the last no-grad pass
                    with torch.enable_grad() if self._tap_grad else nullcontext():
                        s = _merge(s)
                self._tap_at = ({b - 1 for t, b in sc['taps'] if t == i + 1} or None) if sc_on else None
                if g1 is not None and i >= 1:  # L262c (no gradient here: these loops lie before the window)
                    s = s + g1.to(s.dtype) * self._tt.to(s.dtype)
                s = rotate(s)
                s = dx_pre(s, i + 1)
                if rdc is not None and i >= 1 and i % int(rdc[1]) == 0:  # re-centre the loop anchor on T_out(s)
                    tr0, al = self.translators[0], float(rdc[0])
                    tout = self._tx(1, s, e, a)
                    a0n = tr0.mlp((1 - al) * tr0.norm_e(e) + al * tr0.norm_e(tout))
                    a0n = tr0.norm_a(a0n) if getattr(tr0, 'anorm', False) else a0n
                    a = (a0n, *a[1:])
                s = flt_pre(s, i + 1)
                x_in = s
                a_use = ia_anchor(s, i + 1, rer_anchor(s, i + 1, clpc_a(s, i + 1)))
                if cap and i == 0 and tt_grad:  # L262b: loop 1 keeps its own graph for the T_out tap
                    with torch.enable_grad():
                        y = self._recur(s, e, pos, segments, a, *self._depth(1), **lk(1))
                    self._tt, s = y, y.detach()
                else:
                    s = self._recur(s, e, pos, segments, a_use, *self._depth(i + 1), **lk(i + 1),
                                    **({'fb': fb} if fbk else {}))
                    if cap and i == 0:
                        self._tt = s
                if scm is not None:
                    s = scm(x_in, s)
                if srec and i + 1 in srec:
                    self._state_rec[i + 1] = s.float().cpu()
                self._tap_at = None
                if traj is not None and (tk is None or i + 1 <= tk or i + 1 == n + k):
                    traj.append(s)
                    traj_t.append(i + 1)
                if fbk and i + 1 < n + k:  # L187: the draft readout of this recurrence (no gradient)
                    fb = self._out(s, e, pos, segments, a)
        # full_backprop (A') keeps every recurrence on the gradient path (up to 20 in Huginn's sequence): checkpoint
        # each recurrence so activations fit (same values and gradients, one extra forward per recurrence)
        ckpt = self.f.get('full_backprop') and self.training and torch.is_grad_enabled() and self._checkpoint(k)
        if iso1:
            if (n + k != 1 or sc_on or cap or fbk or traj is not None or fuse or lk(1) or self._depth(1)
                    or self.f.get('s0') == 'zero' or getattr(self, 'tin_coda_g', None) is not None
                    or getattr(self, 'anc_cfg', None) is not None):
                raise ValueError('p1_iso supports one-loop steps of the plain recipe only')
            a_ng = None if a is None else tuple(None if t is None else t.detach() for t in a)
            with torch.no_grad(), amp:
                s = self._recur(s.detach(), e.detach(), pos, segments, a_ng)
        if snb:
            sn_st['cur'] = s
        for j in range(0 if iso1 else k):
            if snb and j == 1:  # bridge the first gradient pass's output before the second gradient pass
                with torch.no_grad():
                    sp, sc_, sn_ = sn_st['prev'].float(), sn_st['cur'].float(), s.detach().float()
                    u_, v_ = sc_ - sp, sn_ - sc_
                    uv, uu, vv = (u_ * v_).sum(-1, keepdim=True), (u_ * u_).sum(-1, keepdim=True), (v_ * v_).sum(-1, keepdim=True)
                    ref = 1e-4 * (sc_ * sc_).sum(-1, keepdim=True) + 1e-12
                    lam = ((uv * uv) / (uu * vv + ref * ref) * uv / (uu + ref)).clamp(0., 0.65)
                    alpha = (1 - lam ** (n + 1)) / (1 - lam)
                    self._snbp_alpha = float(alpha.mean())
                s = s.detach() + (alpha * (s.float() - s.detach().float())).to(s.dtype)
            if sc_on and n + j + 1 == R:  # L257: training - merge the kept outputs into the input of the final pass
                s = _merge(s)
            dsig = self._depth(n + j + 1)  # L96: the depth signal is an explicit argument (checkpoint recomputes)
            if g1 is not None and n + j >= 1:  # L262c: + g x the loop-1 state before every later loop
                s = s + g1.to(s.dtype) * self._tt.to(s.dtype)
            # L262: a tapped pass may lie inside the backprop window (R <= window); its taps are then collected here
            self._tap_at = ({b - 1 for t, b in sc['taps'] if t == n + j + 1} or None) if sc_on else None
            if self._tap_at and ckpt:
                raise ValueError('shortcut taps inside checkpointed passes are not supported')
            s = rotate(s)
            s = flt_pre(s, n + j + 1)
            x_in = s
            a_use = ia_anchor(s, n + j + 1, rer_anchor(s, n + j + 1, clpc_a(s, n + j + 1)))
            s = (checkpoint(self._recur, s, e, pos, segments, a_use, *dsig, use_reentrant=False, **lk(n + j + 1)) if ckpt
                 else self._recur(s, e, pos, segments, a_use, *dsig, **lk(n + j + 1), **({'fb': fb} if fbk else {})))
            if scm is not None:
                s = scm(x_in, s)
            self._tap_at = None
            if cap and n + j == 0:  # L262b: loop 1 inside the backprop window - its state, graph shared
                self._tt = s
            if traj is not None and (tk is None or n + j + 1 <= tk or j + 1 == k):
                traj.append(s)
                traj_t.append(n + j + 1)
            if fbk and j + 1 < k:
                with torch.no_grad():
                    fb = self._out(s, e, pos, segments, a)
        if ex is not None and prev_s is not None and k == 0 and n >= 2:
            # L276 (idea 4, user 23 Dec: "try 4 too"): evaluation-only linear extrapolation of the last step,
            # s_R + lam (s_R - s_(R-1)); no training, no parameters; R = 1 is unchanged
            s = (s.float() + float(ex) * (s.float() - prev_s.float())).to(s.dtype)
        self._exit_r = int(n + k)  # L186: the exit depth (the lens reads it; _out is never checkpointed)
        self._traj_states = traj
        self._traj_t = traj_t
        try:
            return self._out(s, e, pos, segments, a)
        finally:
            self._traj_states = None

    _EVAL_OWNERS = (('rot_', lambda m: getattr(m, 'loop_rot_w', None) is not None),
                    ('flt_', lambda m: getattr(m, 'flt_theta', None) is not None),
                    ('helix_', lambda m: m.f.get('helix') is not None),
                    ('cqp_', lambda m: m.f.get('cqp') is not None),
                    ('ia_', lambda m: getattr(m, 'ia_g', None) is not None),
                    ('lat_', lambda m: getattr(m, 'lat_g', None) is not None),
                    ('rer_', lambda m: getattr(m, 'rer_Wq', None) is not None),
                    ('clpc_', lambda m: m.f.get('clpc') is not None),
                    ('cac_', lambda m: m.f.get('cac') is not None),
                    ('apr_', lambda m: m.f.get('apr') is not None))

    def _check_eval_keys(self):
        """RV01 F2 (Gemini review, 26 Dec): an evaluation override of a mechanism the model does not have (e.g. 'pi8' =
        rot_scale on an FLT or Helix fit) used to run the plain model silently under the override's file tag."""
        bad = [k for k in self.eval_mode for pre, has in self._EVAL_OWNERS if k.startswith(pre) and not has(self)]
        if bad:
            raise ValueError(f'eval_mode keys for a mechanism this model does not have: {bad}')

    def _recur_p12(self, s, e, pos, segments, a=None, **kw):
        """P1 / P2 (R13): see __init__. The pass counter _p12_t is reset by hidden (via _apr-style reset below)."""
        self._p12_t = getattr(self, '_p12_t', 0) + 1

        def hat(x):
            xf = x.float()
            return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)
        where = (self.f.get('async') or {}).get('sphere', 'all')  # Codex R14: 'first' (pass 1 only) / 'later' (passes >= 2)
        apply = where == 'all' or (where == 'first' and self._p12_t == 1) or (where == 'later' and self._p12_t >= 2)
        sh = hat(s) if (apply or self.f.get('grr') is not None) else s
        grr = self.f.get('grr')
        if grr is not None:
            T = self.translators[0]
            u = T(sh, e, anchor=(T.anchor(e) if a is None else a[0]))
            core = self._recur_plain(sh, e, pos, segments, a, **kw)
            gate = torch.sigmoid(u.float() @ self.grr_w.float() + self.grr_b.float())[..., None]
            out = (gate * sh.float() + (core.float() - u.float())).to(core.dtype)
        elif (self.f.get('async') or {}).get('ras') and self._p12_t >= 2:
            # R20 RAS-DOT (Gemini; Codex review): u_t = T_in(rms(s_{t-1})) is the core's read, the state accumulates the
            # innovation s_t = s_{t-1} + (Core(u_t) - u_t); pass 1 as the sphere T_in (s_1 = Core(u_1))
            T = self.translators[0]
            u = T(sh, e, anchor=(T.anchor(e) if a is None else a[0]))
            core = self._recur_plain(sh, e, pos, segments, a, **kw)
            out = (s.float() + (core.float() - u.float())).to(core.dtype)
        else:
            out = self._recur_plain(sh, e, pos, segments, a, **kw)
        asy = self.f.get('async')
        if asy is not None and self.training and self._p12_t >= 2 and float(asy.get('p', .4)) > 0:
            shp = (out.shape[0], 1) if asy.get('row') else out.shape[:-1]  # Codex R13 control: one mask per row and pass
            # seeded on the CPU by (training step, pass) so CPU and GPU draw the same mask (the pool's parity check)
            self._p12_draw = getattr(self, '_p12_draw', 0) + 1
            step = int(getattr(self, '_step_now', self._p12_draw))
            g = torch.Generator().manual_seed(314159 + 1000 * step + self._p12_t)
            keep = (torch.rand(shp, generator=g) < float(asy['p'])).to(out.device, out.dtype)[..., None]
            out = keep * s.to(out.dtype) + (1 - keep) * out
        return out

    def _apr_split(self, d):
        q = int(round(d * float(self.f['apr'].get('frac', .25))))
        return d - q, q

    def _apr_tin(self, s, e, a):
        """D1 / APR-DOT (council R09; Gemini's design, Codex's clean form): the last q = d / 4 channels are a register
        with no anchor and their own RMS normalisation - pass 1 reads the prelude's own register channels, a later pass
        (1 - alpha) * (its previous T_in register) + alpha * (the core's register output), both normalised (alpha 0.5,
        fixed: no parameters). The first p = 3d / 4 channels are the usual T_in, norm(s + W n(e)), with their own norm.
        T_out masks the register (in _out). The W rows of the register are unused."""
        T = self.translators[0]
        p, q = self._apr_split(s.shape[-1])
        u = T.anchor(e) if a is None else a[0]

        def hat(x):
            x = x.float()
            return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        read = hat(s[..., :p].float() + u[..., :p].float())
        prev = getattr(self, '_apr_u', None)
        self._apr_t = getattr(self, '_apr_t', 0) + 1
        fz = None if (self.training and torch.is_grad_enabled()) else self.eval_mode.get('apr_freeze')
        if prev is None or prev.shape != s[..., p:].shape:
            reg = hat(e[..., p:])
        elif fz is not None and self._apr_t > int(fz):  # evaluation control: the register stops updating after pass fz
            reg = prev
        else:
            al = float(self.f['apr'].get('alpha', .5))
            reg = hat((1 - al) * prev + al * hat(s[..., p:]))
        self._apr_u = reg
        return (torch.cat([read, reg], -1) * T.norm_out.weight.float()).to(s.dtype)

    def _out(self, s, e, pos, segments, a=None):
        if self.f.get('apr') is not None:  # D1: T_out reads only the anchored channels (the register is masked)
            p, _ = self._apr_split(s.shape[-1])
            s = torch.cat([s[..., :p], torch.zeros_like(s[..., p:])], -1)
        if segments is not None and self.f.get('t_conv'):
            raise NotImplementedError('the token-mixing translator assumes single-document rows (segments=None)')
        lens, r = getattr(self, 'tout_lens', None), getattr(self, '_exit_r', 1)
        tt = getattr(self, '_tt', None)
        s1v = tt
        if tt is not None:  # L262b: + alpha x the loop-1 state, at exit depth >= min_depth
            self._tt = None
            if self.f.get('tout_tap') and r >= int(self.f['tout_tap'].get('min_depth', 2)):
                s = s + float(self.f['tout_tap']['alpha']) * tt.to(s.dtype)
        tit = self.f.get('tin_tap')
        if tit and r >= int(tit.get('min_depth', 2)):  # L270: + alpha x the final pass's T_in output, inside T_out
            tin_ = getattr(self, '_tin_last', None)
            if tin_ is None or tin_.shape != s.shape:
                raise RuntimeError('tin_tap: no T_in output of this forward')
            s = s + float(tit['alpha']) * tin_.to(s.dtype)
        traj = getattr(self, '_traj_states', None)
        if traj:  # L226: trajectory readout at T_out
            h = self._traj_mix(traj, e, a, getattr(self, '_traj_t', None) if self.f.get('traj_keep') else None)
            if not self.coda:
                return h
            h = self.blocks[3](h, pos, segments)
            for block in getattr(self, 'coda_extra', ()):
                h = block(h, pos, segments)
            return h
        if lens is not None and r > 1:  # L186: the exit lens (phi(1) = 0: r = 1 takes the plain T_out, 0 extra FLOPs)
            i = len(self.translators) - 1
            phi = 1. - 1. / r
            base = self.translators[i].anchor(e) if a is None else a[i]
            h = self.translators[i](s, e, anchor=base + phi * lens.extra(s, e).to(base.dtype))
            h = h * (1 + phi * lens.dgamma).to(h.dtype)
        else:
            h = self._tx(1, s, e, a) if self.final_t else s  # the head's translator (L35: optionally none)
            t1 = getattr(self, 'tout_r1', None)
            if t1 is not None:  # L267: exits at depth 1 read out through their own T_out
                rows = getattr(self, '_r1_rows', None)
                if rows:
                    h = torch.cat([t1(s[:rows], e[:rows]).to(h.dtype), h[rows:]], 0)
                elif r == 1:
                    h = t1(s, e).to(h.dtype)
            if getattr(self, 'tout_lambda', None) is not None:  # L243: the scalar exit skip s + lambda * e
                h = h + self.tout_lambda.to(h.dtype) * e.to(h.dtype)
            if getattr(self, 'bo_alpha', None) is not None and self.f['bo'].get('where') != 'tin':  # L249: Chen et al.'s
                h = _bo_norm(h) + self.bo_alpha.to(h.dtype) * e.to(h.dtype)                     # Norm(s) + alpha e at the exit
            if self.f.get('bai'):  # L250c: Bai et al.'s cross-stage residual - the raw prelude output added before the coda
                h = h + e.to(h.dtype)
            alt = self.f.get('tout_alt')  # L250f (the user's doc, 'most informative next test'): T_in kept, exit forms
            if alt == 's1':  # Bai's exact s + e (lambda fixed at 1)
                h = h + e.to(h.dtype)
            elif alt == 'norm0':  # RMSNorm(s + RMSNorm(e)), both norms parameter-free
                h = _bo_norm(h + _bo_norm(e).to(h.dtype))
            elif alt == 'normc':  # the same with learned per-channel scales: RMSNorm_out(s + RMSNorm_e(e)) = T_out with W = I
                h = self.tout_alt_out(h + self.tout_alt_e(e).to(h.dtype))
            g_ = getattr(self, 'tin_coda_g', None)
            if g_ is not None:  # L262: + g * (the final pass's T_in output)
                tin, self._tin_last = self._tin_last, None
                if tin is None or tin.shape != h.shape:
                    raise RuntimeError('tin_coda: no T_in output of this forward')
                if r >= int(self.f.get('tin_coda_min_depth', 1)) and self._late_on(self.f.get('tin_coda_from')):
                    # L270: optionally off below a depth; L277: optionally only late in training, scaled
                    h = h + float(self.f.get('tin_coda_scale', 1.)) * g_.to(h.dtype) * tin.to(h.dtype)
            g1 = getattr(self, 's1_gate_g', None)
            if g1 is not None:  # L270: + g1 * (the loop-1 state) after T_out, at every depth (tinc's form for s_1)
                if s1v is None or s1v.shape != h.shape:
                    raise RuntimeError('s1_gate: no loop-1 state of this forward')
                h = h + g1.to(h.dtype) * s1v.to(h.dtype)
        if not self.coda:
            return h
        h = self.blocks[3](h, pos, segments)
        for block in getattr(self, 'coda_extra', ()):  # L98: a 2-layer coda
            h = block(h, pos, segments)
        return h

    def _late_on(self, frac):
        """L277: a readout branch switched on only from training progress `frac` (the trainer sets train_progress =
        step / total before every step); a model loaded after training (no train_progress) has it on."""
        return not frac or float(getattr(self, 'train_progress', 1.)) >= float(frac)

    def _traj_mix(self, states, e, a=None, ts=None):
        """L226: depth attention of every token and head group over (a_1, s_1, ..., s_r), normalised by T_out's norm."""
        i = len(self.translators) - 1
        u = self.translators[i].anchor(e) if a is None else a[i]
        G, dg = self.traj_wq.shape[0], self.traj_wq.shape[1]
        B, T, d = u.shape
        R = len(states)
        V = torch.stack([u, *states], 2).float().view(B, T, R + 1, G, dg)
        k = V * torch.rsqrt(V.pow(2).mean(-1, keepdim=True) + 1e-6)
        ne = self.translators[i].norm_e(e).float().view(B, T, G, dg)
        q = self.traj_q0.float() + torch.einsum('btgc,gdc->btgd', torch.cat([ne, k[:, :, -1]], -1), self.traj_wq.float())
        logits = torch.einsum('btgd,btrgd->btrg', q, k) / math.sqrt(dg)
        delta, gamma = self.traj_bias.float()
        t = torch.arange(1, R + 1, device=u.device, dtype=torch.float32)
        Rd = R
        if ts is not None:  # L262d: a subset of the loops - their own indices, the exit depth as the reference
            t = torch.tensor(ts, device=u.device, dtype=torch.float32)
            Rd = float(ts[-1])
        prior = gamma.unsqueeze(0) * ((t - Rd) / Rd).unsqueeze(-1)  # (R, G), <= 0, 0 at t = r
        anchor_bias = delta + torch.logsumexp(prior, 0)  # (G,): the anchor's prior weight stays 1/2 at every r
        bias = torch.cat([anchor_bias.unsqueeze(0), prior], 0)  # (R + 1, G)
        w = torch.softmax(logits + bias, dim=2)
        h = (w.unsqueeze(-1) * V).sum(2).reshape(B, T, d)
        return self.translators[i].norm_out(h.to(u.dtype))

    def _tx(self, j, s, e, a=None):
        """Translator for recipient j (0: the core, 1: the head / coda). L56: one shared T plus a recipient code."""
        codes = getattr(self, 'pair_codes', None)
        if codes is not None:
            return self.translators[0](s, e, codes[j])
        we_codes = getattr(self, 'we_codes', None)
        if we_codes is not None:  # L121: one shared we translator, the recipient code added to its injection
            u = self.translators[0].anchor(e) if a is None else a[0]
            return self.translators[0](s, e, anchor=u + we_codes[j].to(u.dtype))
        i = 0 if j == 0 else len(self.translators) - 1  # a may carry mid-translator anchors after the base ones
        if j == 0 and getattr(self, 'tdecay_alog', None) is not None:  # Parcae-style combination (ablation)
            u = self.translators[0].anchor(e) if a is None else a[0]
            dt = F.softplus(self.tdecay_dtb.float())
            decay = torch.exp(-dt * torch.exp(self.tdecay_alog.float()))
            return (s.float() * decay + dt * u.float()).to(s.dtype)
        smoe = getattr(self, 'smoe', None)
        if smoe is not None and i in self.smoe_idx:  # L231 / L232: standard sparse MoE (in place of W, or W shared)
            if self.smoe_cfg.get('std2') and self.smoe_route == 'e' and a is not None:  # review M3: cached once
                return self.translators[i](s, e, anchor=a[i].to(s.dtype))
            ne = self.translators[i].norm_e(e)
            if self.smoe_route == 'e':
                z = ne
            elif self.smoe_cfg['router_norm']:  # the router reads the normalised state (as Mixtral's post-norm input)
                z = F.rms_norm(s.float(), (s.shape[-1],), eps=1e-6)
            else:  # L231 as launched (stopped): the raw state
                z = s
            u = smoe[self.smoe_idx[i]](ne, z)
            if self.smoe_cfg['shared']:  # DeepSeekMoE: the translator's W is the always-on shared expert
                w = self.translators[i].anchor(e) if a is None or a[i] is None else a[i]
                u = w + u.to(w.dtype)
            return self.translators[i](s, e, anchor=u.to(s.dtype))
        if getattr(self, 'tmoe', None) is not None:  # L228: mixture of low-rank experts on the injection
            u = self.translators[i].anchor(e) if a is None else a[i]
            dA, pi = self._tmoe_terms(i, e) if a is None else a[self._tmoe_pos + i]
            if pi is None:  # route 's': the token's current state chooses the experts
                sf = s.float()
                ns = sf * torch.rsqrt(sf.pow(2).mean(-1, keepdim=True) + 1e-6)
                pi = torch.softmax(torch.einsum('btd,kd->btk', ns, self.tmoe_R[i].float()), -1)
            if self.tmoe.get('init') == 'split':  # parameter-neutral: the experts replace W
                mix = (pi.unsqueeze(-1) * dA).sum(2)
                return self.translators[i](s, e, anchor=mix.to(u.dtype))
            if self.tmoe.get('init') == 'random':  # standard MoE: expert 1 = W (u), experts 2..K = dA
                mix = pi[..., :1] * u.float() + (pi[..., 1:].unsqueeze(-1) * dA).sum(2)
                return self.translators[i](s, e, anchor=mix.to(u.dtype))
            extra = (pi.unsqueeze(-1) * dA).sum(2)
            return self.translators[i](s, e, anchor=u + extra.to(u.dtype))
        if getattr(self, 'tmoe_after', None) is not None:  # L229: an MoE after the plain T, routed by T's output
            h = self.translators[i](s, e, anchor=None if a is None else a[i])
            hf = h.float()
            z = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6)
            pi = torch.softmax(torch.einsum('btd,kd->btk', z, self.tmoa_R[i].float()), -1)
            low = torch.einsum('btd,krd->btkr', hf, self.tmoa_A[i].float())
            out = torch.einsum('btkr,kdr->btkd', low, self.tmoa_B[i].float())
            return (hf + (pi.unsqueeze(-1) * out).sum(2)).to(h.dtype)
        mode = getattr(self, 'sgate_mode', None)
        if mode == 'lowrank_out' and i == 0:  # L225: the loop T stays plain
            mode = None
        if mode is not None:  # L122: per-token injection strength g(s)
            u = self.translators[i].anchor(e) if a is None else a[i]
            sf = (e if mode == 'lowrank_e' else s).float()  # L225 control: the gate reads the anchor input e
            ns = sf * torch.rsqrt(sf.pow(2).mean(-1, keepdim=True) + 1e-6)
            if mode == 'scalar':
                g = 2 * torch.sigmoid(ns @ self.sgate_w[i].float() + self.sgate_b[i].float()).unsqueeze(-1)
            elif mode == 'cos':
                cos = F.cosine_similarity(sf, u.float(), dim=-1, eps=1e-6)
                alpha, beta = self.sgate_ab[i].float()
                g = 2 * torch.sigmoid(alpha * (1 - cos) + beta).unsqueeze(-1)
            else:
                g = 2 * torch.sigmoid((ns @ self.sgate_A[i].float().t()) @ self.sgate_B[i].float().t())
            return self.translators[i](s, e, anchor=g.to(u.dtype) * u)
        return self.translators[i](s, e, anchor=None if a is None else a[i])

    def readout_hidden(self, h):
        return self.head_output_norm(h) if self.coda else super().readout_hidden(h)

    def _distill_loss(self, x, path, r, j, teacher=None):
        """L97 (user, 30 Nov: make more recurrences useful): self-distillation across depths. One forward at depth r
        with a tap after recurrence j < r; loss = CE(p_r) + lambda KL(stopgrad(p_r) || p_j), the coda and head applied
        at both depths, chunked and checkpointed as token_losses. Full backprop only (every recurrence on the path).
        L102 (user, 30 Nov: train normally, then a short KL phase): teacher = (readout hidden of the scored tokens,
        output weight) of a frozen model; the KL target is then the teacher's prediction and j may equal r."""
        # code review round 2 F15 (13 Dec): this path starts from s = e, passes no per-loop flags and applies no exit
        # lens - refuse the configurations it would silently get wrong (none of L97-L104 used them)
        bad = [k for k in ('loop_mod', 'loop_mod_attn', 'loop_bank', 'loop_heads', 'loop_layers', 'loop_rows',
                           'loop_slice_attn', 'loop_slice_mlp', 'exit_lens', 'masa_loop', 'qkv_bank', 'loop_blocks',
                           'layerdrop', 'udrop', 'sand', 'pta') if self.f.get(k)]
        if self.f.get('s0') == 'zero' or bad:
            raise ValueError(f'self-distillation is not implemented with s0=zero / per-loop options {bad}')
        segments = None
        pos = torch.arange(x.shape[1], device=x.device).expand_as(x)
        e = self.blocks[0](self.embed(x) * math.sqrt(self.c.d), pos, segments)
        for block in getattr(self, 'prelude_extra', ()):  # L98: a 2-layer prelude (Huginn's (2, 4, 2))
            e = block(e, pos, segments)
        if getattr(self, 'pre_mlp', None) is not None:
            e = e + self.pre_mlp(self.pre_norm(e))
        s, a = e, self._anchors(e)
        ckpt = self._checkpoint(r)
        s_j = None
        for i in range(1, r + 1):
            dsig = self._depth(i)
            s = (checkpoint(self._recur, s, e, pos, segments, a, *dsig, use_reentrant=False) if ckpt
                 else self._recur(s, e, pos, segments, a, *dsig))
            if i == j:
                s_j = s
        pre = self.c.prefix
        h_r = self.readout_hidden(self._out(s, e, pos, segments, a))[:, pre - 1:-1].reshape(-1, self.c.d)
        h_j = self.readout_hidden(self._out(s_j, e, pos, segments, a))[:, pre - 1:-1].reshape(-1, self.c.d)
        y = x[:, pre:].reshape(-1)

        th, tw = teacher if teacher is not None else (None, None)
        if th is not None and th.shape != h_r.shape:
            raise ValueError(f'teacher hidden {tuple(th.shape)} != student {tuple(h_r.shape)}')

        def ce_kl(ar, aj, weight, target, tch=None):
            lr, lj = F.linear(ar, weight).float(), F.linear(aj, weight).float()
            ce = F.cross_entropy(lr, target, reduction='none')
            tr = F.log_softmax(lr.detach() if tch is None else F.linear(tch, tw).float(), -1)
            kl = (tr.exp() * (tr - F.log_softmax(lj, -1))).sum(-1)
            return ce, kl

        ces, kls = [], []
        for start in range(0, len(y), 1024):
            c, k = checkpoint(ce_kl, h_r[start:start + 1024], h_j[start:start + 1024], self.embed.weight,
                              y[start:start + 1024], None if th is None else th[start:start + 1024],
                              use_reentrant=False)
            ces.append(c)
            kls.append(k)
        self.last_distill = dict(r=r, j=j)
        return torch.cat(ces).mean() + float(self.f['distill']) * torch.cat(kls).mean()

    def _aux_mods(self):
        """Modules holding auxiliary router losses: L145 loop routers, L231 sparse MoE-T, L239 the sandwich MoE."""
        sand = getattr(self, 'sand_moe', None)
        return (*getattr(self, 'loop_mods', ()), *(getattr(self, 'smoe', None) or ()), *(() if sand is None else (sand,)),
                *(m for _, m in getattr(self, '_block_moes', ())))

    def _c1_weights(self, d):
        cfg = self.f['c1']
        if bool((self.c1_cnt < float(cfg.get('warm', 50))).any()):
            return torch.ones(4, device=self.c1_M.device)
        M, pi = self.c1_M, self.c1_pi / self.c1_pi.sum()
        Md = M.mean(1, keepdim=True)  # q_g = 1/4
        Mg = (pi[:, None] * M).sum(0, keepdim=True)
        Mall = (pi[:, None] * Md).sum()
        D = M - Md - Mg + Mall
        lam = min(float(cfg.get('lam_max', 5.)), float(cfg.get('spread', .5)) / (float(D.abs().max()) + 1e-8))
        return 1 + lam * D[d]

    def _c1_loss(self, x, tl):
        cfg = self.f['c1']
        p = self.c.prefix
        R = int(self._last_r)
        d = 0 if R <= 1 else 1 if R == 2 else 2 if R <= 4 else 3
        with torch.no_grad():
            e_ = self._c1_e[:, p - 1:-1].float()
            emb = self.embed.weight[x[:, p - 1:-1]].float()
            c = 1 - F.cosine_similarity(e_, emb, dim=-1)  # [B, T - p], aligned with tl (position i predicts x_{i+1})
            qs = torch.quantile(c.flatten(), torch.tensor([.25, .5, .75], device=c.device))
            g = torch.bucketize(c, qs)
            w_row = self._c1_weights(d)
        loss = (w_row[g].to(tl.dtype) * tl).mean()
        with torch.no_grad():  # update the table after the weights were taken
            tlf = tl.float()
            gm = torch.stack([tlf[g == j].mean() if bool((g == j).any()) else tlf.mean() for j in range(4)]) - tlf.mean()
            dec = float(cfg.get('decay', .99))
            if float(self.c1_cnt[d]) == 0:
                self.c1_M[d] = gm
            else:
                self.c1_M[d] = dec * self.c1_M[d] + (1 - dec) * gm
            self.c1_cnt[d] += 1
            oh = torch.zeros(4, device=self.c1_pi.device)
            oh[d] = 1
            self.c1_pi.mul_(.999).add_(.001 * oh)
            self._c1_last = w_row.detach().cpu()
        return loss

    def train_loss(self, x, path, step, total):
        # L275 (user, 23 Dec): the one-loop tilt only in the last part of training (inside the LR cool-down)
        self._p1_block = bool(self.f.get('depth_p1')) and (
            step < float(self.f.get('depth_p1_from', 0.)) * int(total)
            or step >= float(self.f.get('depth_p1_until', 1.)) * int(total))  # L282: optionally only early in training
        try:
            n, k = self.sample_steps(step)
        finally:
            blocked, self._p1_block = self._p1_block, False
        p1 = None if blocked else self.f.get('depth_p1')
        if p1:  # L158 (2a): with probability p1 (seeded by the step) the step trains at r = 1 (one loop, with gradient)
            g = torch.Generator().manual_seed(271828 + int(step))
            if float(torch.rand(1, generator=g)) < float(p1):
                n, k = 0, 1
        mix = self.f.get('depth_mix')
        if mix and (p1 or self.f.get('fixed_r') or self.f.get('full_backprop')):
            raise ValueError('depth_mix replaces the depth sampler: no depth_p1 / fixed_r / full_backprop with it')
        if mix:  # 19 Dec (DOT_RESEARCH_IDEAS section 2): a discrete depth mixture [(prob, depth), ...] seeded by the step,
            g = torch.Generator().manual_seed(161803 + int(step))  # gradient through the last min(backprop, depth) passes
            u, acc, r_ = float(torch.rand(1, generator=g)), 0., None
            for prob, depth in mix:
                acc += float(prob)
                if u < acc:
                    r_ = int(depth)
                    break
            r_ = int(mix[-1][1]) if r_ is None else r_
            k = min(int(self.backprop), r_)
            n = r_ - k
        self._mode_override = self._order_override = None
        self._step_now = int(step)
        sw = self.f.get('sand_warm')
        if sw and step < float(sw) * int(total):  # L208: the order-robust phase - r = 1, a random core order per step
            n, k = 0, 1
            self._order_override = torch.randperm(2 + len(self.core_extra),
                                                  generator=torch.Generator().manual_seed(314159 + int(step))).tolist()
        if self.f.get('cur'):  # L207: a training curriculum - phases (fraction of the steps, force r = 1, core arrangement)
            t, acc = step / max(int(total), 1), 0.
            for frac, r1, mode in self.f['cur']:
                acc += float(frac)
                if t < acc:
                    if r1:
                        n, k = 0, 1
                    self._mode_override = mode
                    break
        if self.f.get('distill'):  # L97: a tap at a uniform j in [1, r - 1] (seeded by the step); r = 1 is plain
            r = int(n + k)
            if not self.f.get('full_backprop'):
                raise ValueError('self-distillation is defined with full backprop')
            if r >= 2:
                import numpy as np
                j = int(np.random.default_rng((20261130, step)).integers(1, r))
                return self._distill_loss(x, path, r, j)
        # full_backprop (descriptive arm A'): the same depth sequence, gradients through every recurrence. Without it
        # and without injection, a step with n > 0 detaches the state from the prelude (B0 gets no gradient then).
        self.train_steps = (0, n + k) if self.f.get('full_backprop') else (n, k)
        if self.f.get('fixed_r'):  # L25 diagnostic (as Huginn's f22 'fixed_r'): r = mean_recurrence, full backprop
            self.train_steps = (0, self.mean_recurrence)
        self._last_r = int((self.train_steps or (n, k))[0] + (self.train_steps or (n, k))[1])  # L243 log_pgrad
        # L281 (idea A, 24 Dec): a one-loop step does not train the loop map (the shared core blocks and T_in), so only the
        # deep steps shape the recurrence; the prelude, T_out, coda and head still learn from it (the gradient still
        # flows through the frozen core to the prelude). requires_grad is off only while this step's graph is built.
        frozen = []
        iso = self.f.get('p1_iso')
        if iso and self.f.get('p1_freeze_loop'):
            raise ValueError('p1_iso and p1_freeze_loop are alternatives (p1_iso already runs the loop without gradient)')
        if iso not in (None, 's1', 'pre'):
            raise ValueError(f'p1_iso must be s1 or pre, not {iso!r}')
        self._iso1 = iso if (iso and self._last_r == 1 and self.training and torch.is_grad_enabled()) else None
        if self.f.get('p1_freeze_loop') and self._last_r == 1 and self.training and torch.is_grad_enabled():
            for mod in (self.blocks[1], self.blocks[2], *self.core_extra, self.translators[0]):
                for prm in mod.parameters():
                    if prm.requires_grad:
                        prm.requires_grad_(False)
                        frozen.append(prm)
        try:
            pj = self.f.get('p1_project')
            if pj and self._last_r == 1 and self.training and torch.is_grad_enabled():
                if self.f.get('p1_freeze_loop'):
                    raise ValueError('p1_project and p1_freeze_loop are alternatives')
                return self._projected_r1_loss(x, path, tuple(int(r) for r in pj))
            fw = self.f.get('aux_r1_fused')
            if fw and sum(self.train_steps) > 1 and not self.f.get('full_backprop'):
                # L258e: the one-loop loss from the same forward on every row: (1 - w) L(sampled depth) + w L(1)
                self._fuse_r1 = True
                try:
                    tl = self.token_losses(torch.cat([x, x], 0), path)
                finally:
                    self._fuse_r1 = False
                b_ = x.shape[0]
                loss = (1 - float(fw)) * tl[b_:].mean() + float(fw) * tl[:b_].mean()
                for m in self._aux_mods():
                    for t in m.pop_aux():
                        loss = loss + t
                return loss
            pr = self.f.get('pack_r1')
            if pr and self.f.get('depth_aux_r1'):
                raise ValueError('pack_r1 and depth_aux_r1 are alternatives')
            if pr and sum(self.train_steps) > 1:
                # L259: half the weight on depth 1 for the first fraction of the rows, half on the sampled depth for the rest
                n_a = max(1, int(round(x.shape[0] * float(pr))))
                self._pack_rows = n_a
                try:
                    tl = self.token_losses(x, path)
                finally:
                    self._pack_rows = None
                # pack_w 'rows' (21 Dec diagnosis): every row weighs the same (the 0.5 / 0.5 split lets the noisy gradient of
                # the few one-loop rows dominate under clipping and Muon); default: half the weight on each group
                loss = tl.mean() if self.f.get('pack_w') == 'rows' else .5 * tl[:n_a].mean() + .5 * tl[n_a:].mean()
            elif self.f.get('c1') is not None:
                self._clpc_aux = None
                tl = self.token_losses(x, path)
                loss = self._c1_loss(x, tl)
            else:
                self._clpc_aux = None
                loss = self.token_losses(x, path).mean()
            # L145: router load balancing (gradient recurrences only); L231: the sparse MoE-T routers too
            for m in self._aux_mods():
                for t in m.pop_aux():
                    loss = loss + t
            if self._clpc_aux is not None:  # G3: the predictor's own loss (only A, B receive its gradient)
                loss = loss + self._clpc_aux
                self._clpc_aux = None
            w1 = self.f.get('depth_aux_r1')
            if w1 and (self.train_steps[0] + self.train_steps[1]) > 1:
                # L158 (2b): deep supervision at r = 1 - a second forward through one loop (with gradient) and the coda;
                # loss = (1 - w) L(sampled depth) + w L(r = 1). No teacher (not distillation).
                # L258b (user, 20 Dec: train deep while the low loops stay good, cheaply): depth_aux_rows < 1 runs the
                # r = 1 pass on the first fraction of the rows only (about a quarter of the extra cost at 0.25)
                fr = float(self.f.get('depth_aux_rows', 1.))
                xs = x if fr >= 1 else x[:max(1, int(round(x.shape[0] * fr)))]
                self.train_steps = (0, 1)
                loss = (1 - float(w1)) * loss + float(w1) * self.token_losses(xs, path).mean()
                for m in self._aux_mods():
                    for t in m.pop_aux():
                        loss = loss + t
            return loss
        finally:
            for prm in frozen:
                prm.requires_grad_(True)
            self._iso1 = None
            self.train_steps = None
            self._mode_override = self._order_override = None

    def _projected_r1_loss(self, x, path, depths):
        """L283 (24 Dec; user: a principled, novel method for the anytime goal): the depth-orthogonal one-loop update.
        On a one-loop step the gradient g_1 is replaced, tensor by tensor, by its part orthogonal to the gradients of
        the same batch's losses at the protected depths (default 8 and 32, each with the run's backprop window):
        P g_1 = g_1 - sum_j <g_1, q_j> q_j, q_j an orthonormal basis of span{g_8, g_32} within the tensor. To first order
        the update then leaves L_8 and L_32 (so the 8 -> 32 gain) unchanged on the batch, under any per-tensor step size,
        and still lowers L_1 by eta |P g_1|^2. The returned loss has the value of L_1 and the gradient P g_1."""
        params = [q for q in self.parameters() if q.requires_grad]
        bp = int(self.f.get('backprop', 8))
        G = []
        for R in depths:
            self.train_steps = (max(0, R - bp), min(R, bp))
            lr_ = self.token_losses(x, path).mean()
            for m in self._aux_mods():
                m.pop_aux()
            G.append([None if g is None else g.detach().float()
                      for g in torch.autograd.grad(lr_, params, allow_unused=True)])
            del lr_
        self.train_steps = (0, 1)
        l1 = self.token_losses(x, path).mean()
        for m in self._aux_mods():
            m.pop_aux()
        g1 = torch.autograd.grad(l1, params, allow_unused=True)
        sur = l1.new_zeros((), dtype=torch.float32)
        tot = rem = l1.new_zeros((), dtype=torch.float32)
        for i, q in enumerate(params):
            if g1[i] is None:
                continue
            # float64 Gram-Schmidt, twice (g_8 and g_32 are often nearly parallel: a float32 single pass leaves a
            # 1e-3 relative residual); a direction already inside the span (residual < 1e-6 of its norm) is dropped
            v = g1[i].detach().double()
            n0 = (v * v).sum()
            basis = []
            for Gk in G:
                if Gk[i] is None:
                    continue
                u = Gk[i].double()
                n_u = u.norm()
                for _ in range(2):
                    for b in basis:
                        u = u - (u * b).sum() * b
                nu = u.norm()
                if float(nu) > 1e-6 * float(n_u) and float(nu) > 0.:
                    basis.append(u / nu)
            for _ in range(2):
                for b in basis:
                    v = v - (v * b).sum() * b
            tot, rem = tot + n0.float(), rem + (n0 - (v * v).sum()).float()
            sur = sur + (q.float() * v.float()).sum()
            del basis, v
        self._proj_frac = float(rem / tot.clamp_min(1e-30))  # share of |g_1|^2 removed (logged by tests / probes)
        return sur - sur.detach() + l1.detach().float()

    def eval_variants(self):
        r = sorted({1, 2, 3, 4, 6, 8, 16, 32, 2 * self.mean_recurrence} - {self.mean_recurrence})
        return [(f'r{v}', dict(steps=v)) for v in r]


class DotCycle(DotRecurrent):
    """L27: the full DOT trained at Huginn's sampled depth. No prelude: the three middles cycle M1 M2 M3 M1 ... as in
    DOT d8, with a translator before every application (one per recipient, shared over the cycle) that also sees the
    scaled embedding e (the embedding anchor). r recurrences map to Huginn's own application count 2 r + 2 (prelude +
    2 r + coda), so r = 3 is DOT d8's 8 applications; Huginn's sampler and eval_variants are reused unchanged."""

    def __init__(self, config, arm, spec):
        super().__init__(config, arm, spec)  # keeps B0..B2 (B3 removed), the head and the sampler
        f = self.f
        # recipients: M1 = B0, M2 = B1, M3 = B2, head. shared_t (L32, the original DOT T): one translator for every
        # recipient, told the recipient by a learned code (zero init) added to its normalized input
        self.shared_t = bool(f.get('shared_t'))
        # L36 (user): cycle_coda drops M3 and its translator from the cycle; B2 (M3's block, same init) runs once as an
        # unshared coda after the head's translator: [T1 M1 T2 M2] cycle for 2 r + 1 applications -> T_out -> coda ->
        # DOT head FFN (2 r + 2 attention applications as before, no added parameters)
        self.cycle_coda = bool(f.get('cycle_coda'))
        # L71 (user): full_cycles makes every depth end the same way. Each recurrence is one whole pass T1 M1 T2 M2 T3 M3,
        # then T_out -> coda, i.e. 3 r + 1 attention applications. (Without it, the 2 r + 1 cycle applications end on
        # M3, M2 or M1 depending on r.)
        self.full_cycles = bool(f.get('full_cycles'))
        if self.full_cycles and (self.cycle_coda or not self.coda):
            raise ValueError('full_cycles needs the added coda and all three middles')
        self.middles = 2 if self.cycle_coda else 3
        self.head_index = self.middles
        self.translators = nn.ModuleList(Translator(config.d, f['t_ff'], bool(f.get('inject')),
                                                    f['t'] in ('mlp', 'linear'), f.get('t_hidden', 1),
                                                    linear=f['t'] == 'linear',  # L42: linear T in the cycle
                                                    form=f.get('t_form'))  # L68: simpler T forms in the full DOT
                                         for _ in range(1 if self.shared_t else 4))
        if self.shared_t:
            self.recipient_codes = nn.Parameter(torch.zeros(self.middles + 1, config.d))
        for module in self.translators.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=.02)
        if self.cycle_coda and not self.shared_t:  # built and dropped: T(M1), T(M2), T(head) keep the base arm's init
            del self.translators[2]
        if f.get('sandwich_blocks'):  # L29 diagnostic only: Huginn's 4-norm sandwich in the three middles
            from efficient_llm.dot_pool.model import enable_sandwich
            for block in self.blocks:
                enable_sandwich(block, config.d)

    def _t(self, j, s, e, a=None):
        if self.shared_t:
            return self.translators[0](s, e, self.recipient_codes[j])
        return self.translators[j](s, e, anchor=None if a is None else a[j])

    def _app(self, i, s, e, pos, segments, a=None):
        j = i % self.middles
        return self.blocks[j](self._t(j, s, e, a), pos, segments)

    def hidden(self, x, path=None, *, skip=None, segments=None, **kwargs):
        if skip is not None:
            raise ValueError('skip is not defined for the cycling DOT')
        pos = torch.arange(x.shape[1], device=x.device).expand_as(x)
        e = self.embed(x) * math.sqrt(self.c.d)
        s = e
        a = None if self.shared_t else self._anchors(e)
        if self.training and torch.is_grad_enabled():
            n, k = self.train_steps if self.train_steps is not None else self.sample_steps(0)
        else:
            n, k = self.eval_mode.get('steps', self.mean_recurrence), 0
        total, frozen = 2 * (n + k) + 2 - (self.cycle_coda or self.coda), 2 * n  # cycle applications; the first 2 n
        # run without gradient (truncation); with a coda the last of Huginn's 2 r + 2 applications is the coda
        if self.full_cycles:
            total, frozen = 3 * (n + k), 3 * n
        if not (self.training and torch.is_grad_enabled()):
            frozen = total
        dt = x.device.type
        amp = (torch.autocast(dt, dtype=torch.get_autocast_dtype(dt), cache_enabled=False)
               if torch.is_autocast_enabled(dt) else nullcontext())
        with torch.no_grad(), amp:
            for i in range(frozen):
                s = self._app(i, s, e, pos, segments, a)
        ckpt = self.f.get('full_backprop') and self.training and torch.is_grad_enabled() and self._checkpoint(k)
        for i in range(frozen, total):
            s = (checkpoint(self._app, i, s, e, pos, segments, a, use_reentrant=False) if ckpt
                 else self._app(i, s, e, pos, segments, a))
        h = self._t(self.head_index, s, e, a)
        if self.cycle_coda:
            return self.blocks[2](h, pos, segments)
        # L40: coda added after the full three-middle cycle (B3 kept, in place of the head FFN, as in the pair layout)
        return self.blocks[3](h, pos, segments) if self.coda else h


class DotPair(DotRecurrent):
    """L30 (user idea): one translator per 2-layer block instead of one per layer, i.e. Huginn's layout with T in place
    of the linear adapter: e = B0(sqrt(d) embed); r times s = B2(B1(T(s, e))); h = T_out(s, e) -> DOT head FFN.
    The two core layers run as an ordinary pre-norm pair; T re-standardizes the state once per recurrence."""

    def __init__(self, config, arm, spec):
        super().__init__(config, arm, spec)  # B0 prelude, B1-B2 core, Huginn's sampler and eval variants
        f = self.f
        if f.get('t_out_ff') and (f.get('t') != 'linear' or f.get('t_form') != 'we' or not f.get('final_t', True)):
            raise ValueError('t_out_ff: a linear we loop T and a dense SwiGLU T_out')
        if f.get('t_in_ff') and (f.get('t') != 'linear' or f.get('t_form') != 'we' or f.get('t_out_ff')):
            raise ValueError('t_in_ff: a linear we T_out and a dense SwiGLU loop T')

        def _translator(i):
            # L244 (user, 16 Dec: "MoE only at T_out"): t_out_ff = w makes T_out a dense SwiGLU FFN of width w (the
            # FFN-T control for a T_out-only MoE) while the loop T keeps f['t']
            # L247 (user, 16 Dec: "T_out runs once, so MoE belongs at T_in"): t_in_ff = w is the dense control at T_in
            kind, ff = ('mlp', int(f['t_out_ff'])) if (i == 1 and f.get('t_out_ff')) else \
                ('mlp', int(f['t_in_ff'])) if (i == 0 and f.get('t_in_ff')) else (f['t'], f['t_ff'])
            return Translator(config.d, ff, bool(f.get('inject')), kind in ('mlp', 'linear', 'adapter'),
                              f.get('t_hidden', 1), anchor_gate=f.get('anchor_gate'), delta=f.get('delta'),
                              linear=kind in ('linear', 'adapter'), gate=kind == 'gate', conv=f.get('t_conv', 0),
                              raw=kind == 'adapter', form=f.get('t_form'), widths=f.get('t_widths'),
                              anorm=bool(f.get('t_anorm')), prev_w=f.get('t_prev_w', 1.), group_w=f.get('t_group_w', 1.))
        self.translators = nn.ModuleList(_translator(i) for i in range(2))  # recipients: the core pair, the head
        for module in self.translators.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=.02)
        if not self.final_t:  # L35: no head translator (built and dropped, so T0's init equals the base arm's)
            del self.translators[1]
        # L56: one translator shared by both recipients (core pair, coda), told the recipient by a learned code (zero init)
        # added to its normalized input; T0 keeps the base arm's init
        self.pair_codes = None
        if f.get('pair_shared_t'):
            if not self.final_t or f.get('t_mid') or f.get('delta'):
                raise ValueError('pair_shared_t needs both recipients and no extra translators')
            del self.translators[1]
            self.pair_codes = nn.Parameter(torch.zeros(2, config.d))
        # L121 (user, 2 Dec: one translator only?): the we form with ONE translator for both recipients (the loop and the
        # coda): T_j(s, e) = norm_out(s + W n(e) + c_j), W / norms shared, c_j a learned recipient code (zero init). The
        # second translator is built and dropped, so every other tensor keeps the base arm's init.
        self.we_codes = None
        if f.get('pair_shared_we'):
            if f.get('t_form') != 'we' or not self.final_t or f.get('t_mid') or f.get('delta') or f.get('pair_shared_t'):
                raise ValueError('pair_shared_we is the we form with both recipients and no extra translators')
            del self.translators[1]
            self.we_codes = nn.Parameter(torch.zeros(2, config.d))
        # L53 analysis: Huginn's 4-norm sandwich in every block of the pair layout (prelude, core pair, coda); the new
        # norms start at 1 and are added after the base init, so every other tensor keeps the base arm's init
        if f.get('sandwich_blocks'):
            from efficient_llm.dot_pool.model import enable_sandwich
            for block in self.blocks:
                enable_sandwich(block, config.d)
        # L46: a translator between B1 and B2 as well (T at every layer of the core pair); built after the base
        # translators so every other tensor keeps the base arm's init
        self.t_mid = (Translator(config.d, f['t_ff'], bool(f.get('inject')), f['t'] in ('mlp', 'linear'),
                                 f.get('t_hidden', 1), linear=f['t'] == 'linear', form=f.get('t_form'))
                      if f.get('t_mid') else None)
        # L79: the core layer(s) it precedes (L46: 1, between B1 and B2); several positions build one translator each
        # (t_mid_more, built after t_mid so the single-position arms keep their tensors and init)
        mid_at = f.get('t_mid_at', 1)
        self.t_mid_at = tuple(mid_at) if isinstance(mid_at, (list, tuple)) else (mid_at,)
        self.t_mid_more = nn.ModuleList(
            Translator(config.d, f['t_ff'], bool(f.get('inject')), f['t'] in ('mlp', 'linear'), f.get('t_hidden', 1),
                       linear=f['t'] == 'linear', form=f.get('t_form'))
            for _ in self.t_mid_at[1:]) if self.t_mid is not None else nn.ModuleList()
        for module in self.t_mid_more.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=.02)
        if self.t_mid is not None:
            for module in self.t_mid.modules():
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, std=.02)
            if f.get('delta'):
                raise ValueError('t_mid is not combined with the delta translator')
        self.use_delta = bool(f.get('delta'))
        # L79 (user): a core of core_layers layers, as Huginn's real recurrent block (4 layers): B1, B2 and the extra
        # blocks, built last (every base tensor keeps its init; same std 0.02 init and scaled init as the base blocks).
        # T runs at the loop boundary only (and before core layer t_mid_at with t_mid).
        n_core = f.get('core_layers', 2)
        self.core_extra = nn.ModuleList()
        if n_core > 2:
            if self.use_delta:
                raise ValueError('core_layers > 2 is not combined with the delta translator')
            from efficient_llm.dot_pool.model import Block, Config as BlockConfig
            bc = BlockConfig(d=config.d, heads=config.heads, kv_heads=config.kv_heads, head_dim=config.head_dim,
                             ff=config.ff)
            self.core_extra = nn.ModuleList(Block(bc, True) for _ in range(n_core - 2))
            for module in self.core_extra.modules():
                if isinstance(module, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(module.weight, std=.02)
            if f.get('scaled_init'):
                apps = f.get('prelude_layers', 1) + n_core * self.mean_recurrence + self.coda * f.get('coda_layers', 1)
                with torch.no_grad():
                    for block in self.core_extra:
                        block.self_attn.o_proj.weight.mul_(1 / math.sqrt(2 * apps))
                        block.mlp.down_proj.weight.mul_(1 / math.sqrt(2 * apps))
        # L84 analysis (control for L80's MLP anchor): a SwiGLU MLP on the prelude output, e = e + MLP(n(e)), computed
        # once per forward like the anchor; the translators stay linear we. Built last: every other tensor keeps its init
        self.pre_mlp = None
        if f.get('pre_mlp'):
            if self.use_delta:
                raise ValueError('pre_mlp is not combined with the delta translator')
            self.pre_norm = RMSNorm(config.d)
            self.pre_mlp = TMLP(config.d, config.d, f['pre_mlp'])
            for module in self.pre_mlp.modules():
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, std=.02)
        if self.t_mid is not None and (len(set(self.t_mid_at)) != len(self.t_mid_at)
                                       or not all(1 <= i < n_core for i in self.t_mid_at)):
            raise ValueError('t_mid_at must name distinct core layers after the first')
        # L98 (user, 30 Nov): Huginn's real (2, 4, 2) layout: prelude_layers / coda_layers blocks (B0 / B3 plus extras),
        # built after every base tensor (same std 0.02 init and scaled init as the core extras)
        n_pre, n_coda = f.get('prelude_layers', 1), f.get('coda_layers', 1)
        self.prelude_extra, self.coda_extra = nn.ModuleList(), nn.ModuleList()
        if n_pre > 1 or n_coda > 1:
            if self.use_delta or f.get('t_form') in PREV_FORMS or not self.coda or f.get('layout') != 'pair':
                raise ValueError('extra prelude / coda layers are defined for the base pair layout with a coda')
            from efficient_llm.dot_pool.model import Block, Config as BlockConfig
            bc = BlockConfig(d=config.d, heads=config.heads, kv_heads=config.kv_heads, head_dim=config.head_dim,
                             ff=config.ff)
            self.prelude_extra = nn.ModuleList(Block(bc, True) for _ in range(n_pre - 1))
            self.coda_extra = nn.ModuleList(Block(bc, True) for _ in range(n_coda - 1))
            for module in (*self.prelude_extra.modules(), *self.coda_extra.modules()):
                if isinstance(module, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(module.weight, std=.02)
            if f.get('scaled_init'):
                apps = n_pre + n_core * self.mean_recurrence + n_coda
                with torch.no_grad():
                    for block in (*self.prelude_extra, *self.coda_extra):
                        block.self_attn.o_proj.weight.mul_(1 / math.sqrt(2 * apps))
                        block.mlp.down_proj.weight.mul_(1 / math.sqrt(2 * apps))
        # L164 (user, 7 Dec: try without the prelude): prelude_layers = 0 removes B0 - e is the scaled token embedding,
        # the core gets the prelude's layers (core_layers), T and T_out are unchanged; t_first = 'skip' (the user's
        # question: drop the T before the first core layer too?) feeds s0 = e to the core at recurrence 1 without T
        if n_pre < 0 or (n_pre == 0 and (f.get('value_residual') or self.use_delta or f.get('t_form') in PREV_FORMS
                                         or not self.coda or f.get('layout') != 'pair')):
            raise ValueError('prelude_layers 0 is defined for the base pair layout with a coda')
        if n_pre == 0:
            self.blocks[0] = _NoPrelude()
        if f.get('t_first') not in (None, 'skip'):
            raise ValueError("t_first is 'skip' or unset")
        # L167 (user, 7 Dec: "make the prelude smaller: fewer / narrower attention heads, a smaller FFN, or all"): the one
        # prelude block B0 rebuilt with prelude_cfg = dict(heads, head_dim, ff) (MHA; std 0.02 init and the scaled init
        # of the other blocks); the core, coda, T and T_out are unchanged
        pc = f.get('prelude_cfg')
        if pc is not None:
            if n_pre != 1 or 'norm_2' in self.blocks[1]._modules or f.get('value_residual') or set(pc) - {'heads', 'head_dim', 'ff'}:
                raise ValueError('prelude_cfg (heads, head_dim, ff) is defined for one plain prelude block')
            from efficient_llm.dot_pool.model import Block, Config as BlockConfig
            ph = int(pc.get('heads', config.heads))
            pbc = BlockConfig(d=config.d, heads=ph, kv_heads=ph, head_dim=int(pc.get('head_dim', config.head_dim)),
                              ff=int(pc.get('ff', config.ff)))
            pblk = Block(pbc, True)
            for module in pblk.modules():
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, std=.02)
            if f.get('scaled_init'):
                apps = n_pre + n_core * self.mean_recurrence + n_coda
                with torch.no_grad():
                    pblk.self_attn.o_proj.weight.mul_(1 / math.sqrt(2 * apps))
                    pblk.mlp.down_proj.weight.mul_(1 / math.sqrt(2 * apps))
            self.blocks[0] = pblk
        # L96: the depth signal, built last (every other tensor keeps the base arm's init; zero init)
        self.depth_signal = None
        if f.get('t_depth'):
            if f.get('t_form') != 'we' or self.t_mid is not None or self.use_delta or f.get('t_depth_pos') not in ('add', 'film', 'rot'):
                raise ValueError('the depth signal is defined for the we pair layout, added in T or as FiLM after T')
            if (f['t_depth'] == 'rope') != (f['t_depth_pos'] == 'rot'):
                raise ValueError('the rope signal is a rotation (t_depth_pos rot), and only it')
            self.depth_signal = DepthSignal(config.d * (2 if f['t_depth_pos'] == 'film' else 1), f['t_depth'])
        if f.get('t_proj') and (f.get('t_form') != 'we' or self.t_mid is not None or self.use_delta):
            raise ValueError('the projection injection is defined for the we loop translator')
        if f.get('t_form') in PREV_FORMS and (not self.coda or not self.final_t or self.t_mid is not None or n_core != 2
                                              or self.use_delta or self.pre_mlp is not None or self.pair_codes is not None
                                              or f.get('s0') or f.get('layout') != 'pair'):
            raise ValueError('the previous-state translators are defined for the base pair layout (coda, final T)')
        # L109 (user, 1 Dec): a value residual at DOT's readout (after Value Residual Learning, ACL 2025). In the last
        # coda attention block only, V_used = V_coda + alpha * V_prelude, V_prelude the value tensor already computed by
        # the first prelude attention block (B0); alpha one learned scalar per KV head, zero init, so the model starts
        # as the base DOT. The coda's own causal attention weights are reused (no extra attention pass). Built last.
        self.v_alpha = None
        if f.get('value_residual'):
            if not self.coda or self.use_delta or f.get('t_form') in PREV_FORMS:
                raise ValueError('the value residual is defined for the pair layout with a coda')
            self.v_alpha = nn.Parameter(torch.zeros(config.kv_heads))
            self._v_prelude = None
            last = self.coda_extra[-1] if len(self.coda_extra) else self.blocks[3]
            head_dim = config.head_dim

            def capture(module, inputs, out):
                self._v_prelude = out

            def add(module, inputs, out):
                v0 = self._v_prelude
                if v0 is None or v0.shape != out.shape:
                    raise RuntimeError('value residual: no prelude value tensor for this forward')
                return out + v0 * self.v_alpha.repeat_interleave(head_dim).to(out.dtype)
            self.blocks[0].self_attn.v_proj.register_forward_hook(capture)
            last.self_attn.v_proj.register_forward_hook(add)
        # L122 (user, 2 Dec): a state-dependent injection strength. Each token adds g(s) * W n(e) instead of the same
        # W n(e): T_j(s, e) = norm_out(s + g_j(s) W_j n(e)), g_j(s) = 2 sigmoid(w_j . rms(s) + b_j), one scalar per token
        # per translator (loop T, T_out); w_j, b_j zero init so g = 1 and the model starts exactly as the base arm.
        # Built last (zeros, no RNG), so every other tensor keeps the base arm's init.
        # Variants (t_sgate): True / 'scalar' (V1) as above; 'cos' (V3): g = 2 sigmoid(alpha (1 - cos(s, u)) + beta), two
        # scalars per translator (geometry: a state already aligned with its injection gets less, a drifted one more);
        # 'lowrank' (V5): a per-channel gate g = 2 sigmoid(B A rms(s)) in R^d, A (64 x d) N(0, 0.02), B (d x 64) zero init.
        # L226 (user, 13 Dec: idea 2 of docs/DOT_NOVEL_ARCHITECTURE_IDEAS_20261212.md, with the init fix of its review):
        # trajectory readout at T_out. Sources V_0 = a_1 = W_1 n(e) (T_out's anchor) and V_t = s_t, t = 1..r (every
        # recurrence's state; the no-grad ones detached). Per head group g (G = heads, d_g = d / G): keys k_t = rms(V_t,g),
        # query q_g = q0_g + W_g [n_e(e)_g; rms(s_r)_g], logits <q, k_t> / sqrt(d_g) + bias_t with bias_0 = delta_g,
        # bias_t = gamma_g (t - r) / r for the states and delta_g + logsumexp_t(bias_t) for the anchor (revised 13 Dec, see
        # below); h = norm_out(sum_t w_t V_t). Read-out only: the core loop is untouched (stationarity kept). Built last.
        # L228 (user, 13 Dec: "MoE-T, try both the e- and the s-routed version"): a mixture of low-rank experts on the plain
        # DOT translator, T_j(s, e) = norm_out(s + W_j n_j(e) + sum_k pi_jk dW_jk n_j(e)), dW_jk = B_jk A_jk (rank 64,
        # B zero init: base-identical at init), K experts per translator (loop T, T_out). The expert terms depend on e
        # only, so they are computed once per forward; the router pi = softmax(R_j z): z = n_j(e) ('e': once per forward,
        # token-dependent) or z = rms(s) ('s': at every recurrence, state-dependent). Experts / routers are 3-D tensors
        # (AdamW). Low rank keeps the cost ~1% (full d x d experts would add ~8% compute per forward at r = 1).
        # L229 (user, 13 Dec: "keep T as it is, but put an MoE after T, routed by T's output, which carries both e and s"):
        # h = T_j(s, e); h' = h + sum_k pi_k(h) B_k A_k h, pi = softmax(R_j rms(h)) - a per-token, per-recurrence choice
        # (as an MoE layer's router reads that layer's hidden state). Low-rank experts (rank r), standard random init
        # (A, B ~ N(0, 0.02)), 3-D tensors (AdamW); computed at every application (~2% per loop at r = 128, K = 4).
        self.tmoe_after = None
        if f.get('t_moe_after'):
            ca = {**dict(k=4, rank=128), **f['t_moe_after']}
            if f.get('t_form') != 'we' or f.get('layout') != 'pair' or any(
                    f.get(k) for k in ('t_moe', 't_sgate', 't_decay', 'traj_out', 'tout_lens', 'pair_shared_we', 'sand',
                                       'feedback', 'depth_signal', 't_depth', 'we_codes', 'pair_codes')):
                raise ValueError('t_moe_after is defined on the plain we pair translators')
            nt, K, rk = len(self.translators), int(ca['k']), int(ca['rank'])
            self.tmoe_after = ca
            self.tmoa_A = nn.Parameter(torch.randn(nt, K, rk, config.d) * .02)
            self.tmoa_B = nn.Parameter(torch.randn(nt, K, config.d, rk) * .02)
            self.tmoa_R = nn.Parameter(torch.randn(nt, K, config.d) * .02)
        self.tmoe = None
        self.smoe, self.smoe_route, self.smoe_cfg, self.smoe_idx = None, None, None, {}
        if f.get('t_smoe'):  # L231 / L232: the standard sparse MoE (SparseTMoE) on each translator's injection
            cs = {**dict(e=8, top=2, route='s', balance=.01, zloss=1e-3, kind='linear', hidden=None, rank=None,
                         shared=False, router_norm=True, where='both', dispatch='loop', std2=False, renorm=True),
                  **f['t_smoe']}
            if f.get('t_form') != 'we' or f.get('layout') != 'pair' or f.get('t_moe') or f.get('t_moe_after') or any(
                    f.get(k) for k in ('t_sgate', 't_decay', 'traj_out', 'tout_lens', 'pair_shared_we', 't_proj', 'sand',
                                       'feedback', 'depth_signal', 't_depth', 'we_codes', 'pair_codes', 'anorm')):
                raise ValueError('t_smoe is defined on the plain we pair translators')
            if cs['route'] not in ('s', 'e'):
                raise ValueError('t_smoe route is s or e')
            self.smoe_route, self.smoe_cfg = cs['route'], cs
            # where (L233, user 14 Dec: "MoE at T input seems unnecessary - too early"): 'both' T's, or only T_out (the
            # last translator; the loop T keeps its plain W) or only the loop T
            last = len(self.translators) - 1
            sel = {'both': range(len(self.translators)), 'out': [last], 'in': [0]}[cs['where']]
            self.smoe_idx = {i: k for k, i in enumerate(sel)}
            self.smoe = nn.ModuleList(SparseTMoE(config.d, cs['e'], cs['top'], cs['balance'], cs['zloss'], cs['kind'],
                                                 cs['hidden'], cs['rank']) for _ in sel)
            for m in self.smoe:
                m.dispatch = cs['dispatch']
                m.lb_norm = bool(cs['std2'])
                m.renorm = bool(cs['renorm'])
            if cs['std2'] and not cs['shared']:  # review M2: the replaced W is removed (honest parameter count)
                for i in self.smoe_idx:
                    del self.translators[i].mlp
        if f.get('t_moe'):
            cfg = {**dict(k=4, rank=64, route='s'), **f['t_moe']}
            if f.get('t_form') != 'we' or f.get('layout') != 'pair' or any(
                    f.get(k) for k in ('t_sgate', 't_decay', 'traj_out', 'tout_lens', 'pair_shared_we', 't_proj', 'sand',
                                       'feedback', 'depth_signal', 't_depth', 'we_codes', 'pair_codes')):
                raise ValueError('t_moe is defined on the plain we pair translators')
            if cfg['route'] not in ('s', 'e'):
                raise ValueError('t_moe route is s or e')
            nt, K = len(self.translators), int(cfg['k'])
            self.tmoe = cfg
            if cfg.get('init') == 'split':
                # parameter-neutral split (user, 13 Dec: "split T into experts so no parameters are added"): W is replaced
                # by K low-rank experts of rank d / (2K) (K = 4: rank 96), so sum_k 2 r d = d^2 = W's size; standard
                # random init (A ~ N(0, 0.02), B ~ N(0, 1 / r): each expert's output has W n(e)'s scale);
                # T_j = norm_out(s + sum_k pi_k B_k A_k n_j(e)). W itself is left unused (no gradient; not counted).
                rk = int(cfg.get('mult', 1)) * config.d // (2 * K)  # mult 2 (user): twice W's parameters, K experts
                cfg['rank'] = rk
                self.tmoe_A = nn.Parameter(torch.randn(nt, K, rk, config.d) * .02)
                self.tmoe_B = nn.Parameter(torch.randn(nt, K, config.d, rk) / math.sqrt(rk))
            elif cfg.get('init') == 'random':
                # standard MoE from scratch (user, 13 Dec: "standard MoE does not start as no-MoE - try MoE from the
                # start"): expert 1 is the translator's own W, experts 2..K new d x d maps drawn like W (N(0, 0.02));
                # T_j = norm_out(s + sum_k pi_k W_k n_j(e)) - no shared term, not base-identical at init
                if cfg['rank'] is not None:
                    raise ValueError("t_moe init 'random' is defined for full d x d experts")
                self.tmoe_W = nn.ModuleList(nn.ModuleList(nn.Linear(config.d, config.d, bias=False) for _ in range(K - 1))
                                            for _ in range(nt))
                for row in self.tmoe_W:
                    for lin in row:
                        nn.init.normal_(lin.weight, std=0.02)
            elif cfg['rank'] is None:
                # full d x d experts (user, 13 Dec: "try both low-rank and d x d experts"): one zero-init Linear per
                # (translator, expert), the same shape as W, so they join W's Muon group (no new compiled shapes);
                # ~+5% compute per forward at r = 1 (equal time: read with the measured train-seconds correction)
                self.tmoe_W = nn.ModuleList(nn.ModuleList(nn.Linear(config.d, config.d, bias=False) for _ in range(K))
                                            for _ in range(nt))
                for row in self.tmoe_W:
                    for lin in row:
                        nn.init.zeros_(lin.weight)
            else:
                rk = int(cfg['rank'])
                self.tmoe_A = nn.Parameter(torch.randn(nt, K, rk, config.d) * .02)
                self.tmoe_B = nn.Parameter(torch.zeros(nt, K, config.d, rk))
            self.tmoe_R = nn.Parameter(torch.randn(nt, K, config.d) * .02)
        self.traj_wq = None
        if f.get('traj_out'):
            if f.get('t_form') != 'we' or not self.final_t or not self.coda or any(
                    f.get(k) for k in ('tout_lens', 'feedback', 'highway', 't_sgate', 'multires', 't_decay', 'sand')):
                raise ValueError('traj_out is defined on the plain we pair (T_out + coda) without other exit options')
            G = config.heads
            dg = config.d // G
            self.traj_wq = nn.Parameter(torch.zeros(G, dg, 2 * dg))
            self.traj_q0 = nn.Parameter(torch.zeros(G, dg))
            # L230 'uniform' (user, 13 Dec: all-in): beta = 0 and + ln r on the anchor's logit (w_0 = 1/2, the states share
            # the other half equally): every recurrence's state is read from step 0 (not base-identical at r >= 2)
            self.traj_uniform = f['traj_out'] == 'uniform'
            # L226 revised (13 Dec, ideas doc section 7.3 - the beta = -8 init starved the middle states of gradient and,
            # once opened, diluted the anchor to 1 / (r + 1)): a recency prior p_t = gamma (t - r) / r <= 0 on the states,
            # and the anchor's logit + logsumexp_t p_t, so the anchor's prior weight is 1/2 at every r. gamma = 2.5: at
            # r = 1 w = (1/2, 1/2) = the base T_out exactly; at r = 2 (1/2, 0.11, 0.39). 'uniform': gamma = 0 (states equal).
            self.traj_bias = nn.Parameter(torch.tensor([[0.] * G, [0. if self.traj_uniform else 2.5] * G]))  # delta, gamma
        self.sgate_w = self.sgate_b = self.sgate_ab = self.sgate_A = self.sgate_B = None
        self.sgate_mode = None
        if f.get('t_sgate'):
            if f.get('t_form') != 'we' or f.get('t_proj') or f.get('t_depth') or f.get('pair_shared_we') or self.t_mid is not None:
                raise ValueError('t_sgate is defined for the plain we translators')
            mode = 'scalar' if f['t_sgate'] is True else f['t_sgate']
            nt = len(self.translators)
            if mode == 'scalar':
                self.sgate_w = nn.Parameter(torch.zeros(nt, config.d))
                self.sgate_b = nn.Parameter(torch.zeros(nt))
            elif mode == 'cos':
                self.sgate_ab = nn.Parameter(torch.zeros(nt, 2))
            elif mode in ('lowrank', 'lowrank_e', 'lowrank_out'):
                # L225 controls (13 Dec): 'lowrank_e' computes the gate from n(e) instead of n(s) (token-dependent, not
                # state-dependent: separates "adaptive injection" from "a small extra nonlinearity"); 'lowrank_out' gates
                # T_out only (the loop T stays plain). Same parameters and init as 'lowrank'.
                self.sgate_A = nn.Parameter(torch.randn(nt, 64, config.d) * .02)
                self.sgate_B = nn.Parameter(torch.zeros(nt, config.d, 64))
            else:
                raise ValueError(f't_sgate {mode}')
            self.sgate_mode = mode
        # Ablation (user, 3 Dec: side-by-side with Parcae): the loop translator keeps its injection W n(e) but combines
        # it with the state as Parcae does, u = decay * s + dt * W n(e), decay = exp(-softplus(dt_b) * exp(A_log))
        # per channel (Parcae's DiagonalInjection; A_log = 0 and decay sqrt(1/5) at init, as in its init.py), instead of
        # renormalising the sum. T_out is unchanged. Built last (no RNG), so every other tensor keeps the base arm's init.
        self.tdecay_alog = self.tdecay_dtb = None
        if f.get('t_decay'):
            if f.get('t_form') != 'we' or f.get('t_sgate') or f.get('t_proj') or f.get('t_depth') or \
                    f.get('pair_shared_we') or self.t_mid is not None or f.get('layout') != 'pair':
                raise ValueError('t_decay is defined for the plain we translators of the pair layout')
            dt0 = -math.log(math.sqrt(1 / 5))
            self.tdecay_alog = nn.Parameter(torch.zeros(config.d))
            self.tdecay_dtb = nn.Parameter(torch.full((config.d,), dt0 + math.log(-math.expm1(-dt0))))
        # L141 (user, 4 Dec: "and ReLU^2?"): Parcae's FFN form, relu(W_fc x)^2 -> W_proj, at width mlp_ff (Parcae: 4d =
        # 3072 at d768; same parameters as our SwiGLU 2048), in every block of the model. Built last (fresh normal 0.02
        # init, the base arm's scaled init on the output map), so every other tensor keeps the base arm's init.
        if f.get('mlp') == 'relu2':
            self._swap_relu2(int(f['mlp_ff']), config.d)
        elif f.get('mlp') is not None:
            raise ValueError('mlp is relu2 or unset')
        # L145 (user, 5 Dec, direction B): the core FFNs' weights change per token and per loop (LoopModMLP). Built last,
        # so every other tensor keeps the base arm's init; the model starts as DOT.
        self.loop_mods = []
        lm = f.get('loop_mod')
        if lm is not None:
            if f.get('mlp') is not None or f.get('t_form') in PREV_FORMS or f.get('delta') or f.get('full_backprop'):
                raise ValueError('loop_mod is defined for the SwiGLU core of the plain pair layout (truncated backprop)')
            for i, block in enumerate((self.blocks[1], self.blocks[2], *self.core_extra)):
                block.mlp = LoopModMLP(block.mlp, config.d, config.ff, seed=i, **lm)
                self.loop_mods.append(block.mlp)
        # R34 PTA-DOT (council R34): a per-neuron adaptive threshold on the core FFN gates across passes (PTAMLP)
        self._pta = []
        pt = f.get('pta')
        if pt is not None:
            if (lm is not None or f.get('mlp') is not None or f.get('t_form') in PREV_FORMS or f.get('delta')
                    or f.get('full_backprop')):
                raise ValueError('pta is defined for the SwiGLU core of the plain pair layout without checkpointing')
            for block in (self.blocks[1], self.blocks[2], *self.core_extra):
                block.mlp = PTAMLP(block.mlp, config.ff, **pt)
                self.loop_mods.append(block.mlp)
                self._pta.append(block.mlp)
        # L152 (user, 5 Dec: B1): one large product-key bank shared by the core blocks and loops, read beside each core FFN
        self.loop_bank = None
        if f.get('loop_bank') is not None:
            if f.get('t_form') in PREV_FORMS or f.get('delta') or f.get('full_backprop'):
                raise ValueError('loop_bank is defined for the plain pair layout (truncated backprop)')
            core = (self.blocks[1], self.blocks[2], *self.core_extra)
            kb = dict(f['loop_bank'])
            at = tuple(kb.pop('positions', range(len(core))))  # which core blocks read the bank (default: all)
            self.loop_bank = LoopBank(config.d, n_pos=len(core), **kb)
            for i, block in enumerate(core):
                if i in at:
                    block.mlp = BankFFN(block.mlp, self.loop_bank, i)
                    self.loop_mods.append(block.mlp)
        # L151 (user, 5 Dec): loop-specific attention heads (loop_heads) / the B2 bank on q, k, v (loop_mod_attn) in the core
        # blocks; built last (the base tensors keep their init), the recurrence index reaches them like loop_mod
        # L159: width-wise loop slices of the core FFNs (loop_slice_mlp), before the attention wrappers
        if f.get('loop_slice_mlp') is not None:
            sm = dict(f['loop_slice_mlp'])
            core = (self.blocks[1], self.blocks[2], *self.core_extra)
            at = tuple(sm.pop('positions', range(len(core))))
            for i, block in enumerate(core):
                if i in at:
                    block.mlp = LoopSliceMLP(block.mlp, **sm)
                    self.loop_mods.append(block.mlp)
        for key in ('loop_heads', 'loop_mod_attn', 'loop_rows', 'loop_slice_attn'):
            spec_a = f.get(key)
            if spec_a is None:
                continue
            # full backprop is allowed for the modules without auxiliary losses (L156): the loop index is set inside
            # _recur, so a checkpoint recompute sees the same loop; the B2 bank's balance term would be re-appended there
            if f.get('t_form') in PREV_FORMS or f.get('delta') or (f.get('full_backprop') and key == 'loop_mod_attn'):
                raise ValueError(f'{key} is defined for the plain pair layout (loop_mod_attn: truncated backprop)')
            spec_a = dict(spec_a)
            core = (self.blocks[1], self.blocks[2], *self.core_extra)
            at = tuple(spec_a.pop('positions', range(len(core))))  # L154: which core blocks (default: all four)
            cls = {'loop_heads': LoopHeadAttention, 'loop_mod_attn': LoopModAttention, 'loop_rows': LoopRowAttention,
                   'loop_slice_attn': LoopSliceAttention}[key]
            for i, block in enumerate(core):
                if i in at:
                    block.self_attn = cls(block.self_attn, **spec_a)
                    self.loop_mods.append(block.self_attn)
        # G7 / CQP-Attn (25 Dec): every core block's attention gets the conjugate query pursuit (built last; beta zero-init)
        self._cqp_eval = {}
        if f.get('cqp') is not None:
            if f.get('t_form') in PREV_FORMS or f.get('delta') or f.get('full_backprop') or f.get('helix') is not None:
                raise ValueError('cqp is defined for the plain pair layout (truncated backprop), without helix')
            for block in (self.blocks[1], self.blocks[2], *self.core_extra):
                if type(block.self_attn).__name__ != 'Attention':
                    raise ValueError('cqp wraps the plain core attention only')
                block.self_attn = CQPAttention(block.self_attn, self._cqp_eval)
                self.loop_mods.append(block.self_attn)
        # G2 / Helical-RoPE (25 Dec): every core block's attention gets a depth phase on the query RoPE (built last: the base
        # tensors keep their init; delta zero-init)
        self._helix_eval = {}
        if f.get('helix') is not None:
            if f.get('t_form') in PREV_FORMS or f.get('delta') or f.get('full_backprop'):
                raise ValueError('helix is defined for the plain pair layout (truncated backprop)')
            for block in (self.blocks[1], self.blocks[2], *self.core_extra):
                if type(block.self_attn).__name__ != 'Attention':
                    raise ValueError('helix wraps the plain core attention only')
                block.self_attn = HelixAttention(block.self_attn, self._helix_eval)
                self.loop_mods.append(block.self_attn)
        # L155 (user, 5 Dec: "the same as the shared / loop-owned heads, for layers"): loop-owned core LAYERS. The loop set
        # j (clamp / cycle over `sets`) runs its own list of core blocks:
        #   split    : the blocks at positions `own` get a copy per extra set (set 0 = the block itself; starts as DOT)
        #   add      : every core block, then one new block for the set (zero output projections: starts as DOT)
        #   window   : a pool = the core blocks + fresh blocks; set j runs pool[j : j + w] (overlapping windows)
        #   partition: the `shared` core blocks plus core block own[j] (no new blocks; fewer blocks per loop)
        self.loop_layers = None
        ll = f.get('loop_layers')
        if ll is not None:
            if self.t_mid is not None or f.get('t_form') in PREV_FORMS or f.get('delta'):
                raise ValueError('loop_layers is defined for the plain pair layout without mid translators')
            import copy
            from efficient_llm.dot_pool.model import Block, Config as BlockConfig
            core = [self.blocks[1], self.blocks[2], *self.core_extra]
            kind, sets = ll['kind'], int(ll['sets'])
            bc = BlockConfig(d=config.d, heads=config.heads, kv_heads=config.kv_heads, head_dim=config.head_dim, ff=config.ff)
            apps = f.get('prelude_layers', 1) + len(core) * self.mean_recurrence + self.coda * f.get('coda_layers', 1)

            def fresh(zero_out=False):
                blk = Block(bc, True)
                for module in blk.modules():
                    if isinstance(module, nn.Linear):
                        nn.init.normal_(module.weight, std=.02)
                with torch.no_grad():
                    for w in (blk.self_attn.o_proj.weight, blk.mlp.down_proj.weight):
                        w.zero_() if zero_out else (w.mul_(1 / math.sqrt(2 * apps)) if f.get('scaled_init') else None)
                return blk
            self.loop_layer_new = nn.ModuleList()
            layer_sets = []
            if kind == 'split':
                own = tuple(ll['own'])
                layer_sets.append(list(core))
                for j in range(1, sets):
                    blocks = list(core)
                    for p_ in own:
                        # L230: 'fresh' draws each extra set's block independently (as a new block of the base init)
                        self.loop_layer_new.append(fresh() if ll.get('init') == 'fresh' else copy.deepcopy(core[p_]))
                        blocks[p_] = self.loop_layer_new[-1]
                    layer_sets.append(blocks)
            elif kind == 'add':
                for j in range(sets):
                    self.loop_layer_new.append(fresh(zero_out=True))
                    layer_sets.append(list(core) + [self.loop_layer_new[-1]])
            elif kind == 'window':
                w = int(ll['w'])
                for _ in range(max(sets + w - 1 - len(core), 0)):
                    self.loop_layer_new.append(fresh())
                pool = list(core) + list(self.loop_layer_new)
                layer_sets = [pool[j:j + w] for j in range(sets)]
            elif kind == 'partition':
                shared, own = tuple(ll['shared']), tuple(ll['own'])
                if len(own) != sets:
                    raise ValueError('partition: one own block per set')
                layer_sets = [[core[i] for i in sorted(shared + (own[j],))] for j in range(sets)]
            else:
                raise ValueError(f'unknown loop_layers kind {kind}')
            self.loop_layers = dict(sets=sets, wrap=ll.get('wrap', 'clamp'))
            object.__setattr__(self, '_layer_sets', layer_sets)  # references to registered blocks (no re-registration)
        # L186 (docs/DOT_HIGHWAY_AND_EXIT_LENS_20261209.md; user, 9 Dec: "try these ideas"): built last, so every other
        # tensor keeps the base arm's init. Highway: from recurrence 2 on, the core's net update is added to an outer
        # stream, u_t = u_(t-1) + alpha_t (C(T(u_(t-1), e)) - T(u_(t-1), e)), alpha_t = 2^-(t-2) sigmoid(beta) ('scalar')
        # or 2^-(t-2) sigmoid(w . T(u, e) + b) ('tokgate'), zero init (alpha_2 = 0.5); recurrence 1 is unchanged.
        # Exit lens: T_out(u_r, e, r) = (1 + phi dgamma) * norm_out(u_r + a_1 + phi (B_s A_s n_s(u_r) + B_e A_e n_e(e))),
        # phi = 1 - 1/r (0 at r = 1: skipped), rank m, B and dgamma zero init (exact base model at every r at init)
        hw = f.get('highway')
        if hw is not None:
            if hw not in ('scalar', 'tokgate'):
                raise ValueError('highway is scalar or tokgate')
            if f.get('full_backprop') or f.get('t_form') != 'we':
                raise ValueError('highway is defined on the we translator with truncated backprop')
            self.hw_beta = nn.Parameter(torch.zeros(1))
            if hw == 'tokgate':
                self.hw_w = nn.Parameter(torch.zeros(config.d))
        if f.get('tout_lens'):
            if not self.final_t or not self.coda:
                raise ValueError('tout_lens needs T_out and a coda')
            self.tout_lens = ExitLens(config.d, int(f['tout_lens']))
        if f.get('init') == 'scaledzero':
            # L192 (L190: value embeddings do not explain why DOT-in-Parcae pulls ahead of our DOT with scale): Parcae's
            # released init (scaled-zero, Le Scao et al.) on our blocks - embedding and every block matrix N(0, 2 / (5 d)),
            # the residual outputs (attention o_proj, MLP down_proj) zero; the translators keep their init. Re-drawn last
            with torch.no_grad():
                std = math.sqrt(2 / (5 * config.d))
                nn.init.normal_(self.embed.weight, std=std)
                for block in [*self.blocks, *getattr(self, 'core_extra', ())]:
                    for name, mod in block.named_modules():
                        if isinstance(mod, nn.Linear):
                            if name.endswith(('o_proj', 'down_proj')):
                                nn.init.zeros_(mod.weight)
                            else:
                                nn.init.normal_(mod.weight, std=std)
        elif f.get('init') is not None:
            raise ValueError('init is scaledzero or unset')
        if f.get('feedback'):
            # L187 (user, 9 Dec: "an idea strong enough for A*"): prediction feedback - from recurrence 2 on, the loop T
            # also reads the model's own draft readout of the previous recurrence, y_(t-1) = coda(T_out(s_(t-1), e))
            # (stop-gradient, as diffusion self-conditioning): T(s, e, y) = norm_out(s + W n(e) + V n(y)), V zero init
            # (the base model at every depth at init); r = 1 has no draft (unchanged)
            if f.get('tout_lens') or f.get('highway') is not None or f.get('full_backprop') or not self.coda:
                raise ValueError('feedback is defined alone, with truncated backprop and a coda')
            self.fb_norm = RMSNorm(config.d)
            self.fb_V = nn.Linear(config.d, config.d, bias=False)
            nn.init.zeros_(self.fb_V.weight)
        if f.get('prms') is not None:  # L203: the loop T's output norm as a partial RMSNorm (gain kept: ones at init)
            if f.get('layout') != 'pair' or f.get('t_form') != 'we' or f.get('t_decay'):
                raise ValueError('prms is defined for the loop T of the pair layout (we form)')
            t0 = self.translators[0]
            pn = PartialRMSNorm(config.d, f['prms'], f.get('prms_rot'))
            pn.weight.data.copy_(t0.norm_out.weight.data)
            t0.norm_out = pn
        self.sand = None
        if f.get('sand'):  # L208: the shared sandwich T between the core blocks (built last: the base tensors keep their init)
            if f.get('layout') != 'pair' or getattr(self, 'loop_layers', None) or self.t_mid is not None \
                    or f.get('sand_order', 'fixed') not in ('fixed', 'rev', 'rand', 'cyc', 'pairswap', 'randtrain'):
                raise ValueError('sand is defined on the shared core of the pair layout; sand_order fixed / rev / rand / '
                                 'cyc / pairswap / randtrain')
            if f.get('sand_share') and f.get('t_form') != 'we':
                raise ValueError('sand_share reuses the we loop T anchor')
            if (f.get('sand_share') or f.get('sand_share_norm')) and f.get('sand_anchor') is False:
                raise ValueError('sand_anchor=False has no anchor to share')
            # L240 (user, 14 Dec: "a T only every 2 blocks"): sand_every k puts the sandwich T before core blocks k+1,
            # 2k+1, ... of the canonical order (k = 2 on (1, 6, 1): before blocks 3 and 5; the loop T stays before block 1)
            if int(f.get('sand_every', 1)) < 1 or (int(f.get('sand_every', 1)) > 1 and (
                    f.get('sand_order', 'fixed') != 'fixed' or f.get('sand_pos'))):
                raise ValueError('sand_every k >= 1; k > 1 on the fixed-order shared sandwich T only')
            self.sand = SandT(config.d, 2 + len(self.core_extra), norm=f.get('sand_norm', True),
                              own_w=not (f.get('sand_share') or f.get('sand_anchor') is False), code=f.get('sand_code', True))
            # L215 (user, 12 Dec: "a different T for each block within a loop?"): one sandwich T per position (unshared,
            # no receiver code needed - the position is the identity); an ablation of the shared T, fixed order only
            self.sand_pos = None
            if f.get('sand_pos'):
                if f.get('sand_order', 'fixed') != 'fixed' or f.get('sand_share') or f.get('sand_anchor') is False:
                    raise ValueError('sand_pos is the fixed-order ablation with its own anchors')
                self.sand = SandT(config.d, 1, norm=False, own_w=False, code=False)  # the shared T is not used
                self.sand_pos = nn.ModuleList(SandT(config.d, 1, norm=f.get('sand_norm', True), code=False)
                                              for _ in range(1 + len(self.core_extra)))
            if f.get('sand_share_norm'):  # L214: one translator everywhere - the sandwich T reuses the loop T's output norm
                if not f.get('sand_share') or self.sand.norm_out is None:
                    raise ValueError('sand_share_norm shares the loop T itself (needs sand_share and a norm)')
                self.sand.norm_out = self.translators[0].norm_out
            if f.get('sand_prms') is not None:  # L212: a partial RMSNorm whose block moves with the loop
                pn = PartialRMSNorm(config.d, f['sand_prms'], True)
                pn.weight.data.copy_(self.sand.norm_out.weight.data)
                self.sand.norm_out = pn
        # L239 (user, 14 Dec: "try MoE for the DOT sandwich"): the standard sparse MoE (SparseTMoE, as the L234 std2 MoE-T)
        # in place of the sandwich T's linear W: E linear d x d experts (the replaced layer is linear), top-k with
        # renormalised gates (Mixtral), fp32 router on AdamW without weight decay, load balance (f_e over the top-k
        # assignments) 0.01 + router z-loss 1e-3 per application, dropless dispatch, experts N(0, 0.02) on Muon. Route 's':
        # the router reads the normalised state entering each boundary (the experts may differ per block); route 'e':
        # it reads n(e), so the one mixture is computed once per forward and added at every boundary
        self.sand_moe, self.sand_moe_cfg = None, None
        if f.get('sand_smoe'):
            cs = {**dict(e=8, top=2, route='s', balance=.01, zloss=1e-3, renorm=True, dispatch='sorted'), **f['sand_smoe']}
            if self.sand is None or getattr(self, 'sand_pos', None) is not None or not self.sand.own_w \
                    or f.get('sand_prms') is not None or cs['route'] not in ('s', 'e'):
                raise ValueError('sand_smoe replaces the shared sandwich T\'s own W (route s or e)')
            self.sand_moe = SparseTMoE(config.d, cs['e'], cs['top'], cs['balance'], cs['zloss'], 'linear')
            self.sand_moe.dispatch, self.sand_moe.lb_norm, self.sand_moe.renorm = cs['dispatch'], True, bool(cs['renorm'])
            self.sand_moe_cfg = cs
            del self.sand.W  # the replaced W is removed (honest parameter count); norm_e stays as the experts' input norm
        # L243 (docs/DOT_TRANSLATORS_AND_CAPACITY_20261215.md, user 15 Dec): translator mechanism and capacity placement
        #   tin_off / final_t=False: the translator is an identity (the incoming state passes unchanged);
        #   tout_skip (with final_t=False): the coda input is s + lambda * e, a learned scalar (L201's exit skip control);
        #   detach_in / detach_out: the translator's anchor reads stop_gradient(e) (before its input norm; its own
        #   weights still learn); log_pgrad: the fit logs the prelude gradient norm by training depth;
        #   ffn_wide: the FFNs of the named blocks (prelude, coda, core0..core5 in core order) widened (dense SwiGLU, the
        #   blocks' init: N(0, 0.02), down projection scaled as the base blocks); block_moe: the FFNs of the named blocks
        #   replaced by the standard sparse MoE (SwiGLU experts, the router reads the block's normalised FFN input as
        #   Mixtral; experts' down projections scaled as the dense FFN they replace; built last);
        #   t_share: the two translators' anchors from SwiGLU features shared by both (and optional private branches)
        for k_ in ('tin_off', 'tout_skip', 'detach_in', 'detach_out', 'ffn_wide', 'block_moe', 't_share'):
            # L250h: Chen's / Bai's boundary designs (tin_off with bo / bai) also run with full backprop (truncation test)
            full_ok = ((k_ == 'tin_off' and (f.get('bo') is not None or f.get('bai')))
                       or k_ in ('detach_in', 'detach_out'))  # L252: the anchors are computed once, outside the loop
            if f.get(k_) and (f.get('layout') != 'pair' or (f.get('full_backprop') and not full_ok)):
                raise ValueError(f'{k_} is defined for the pair layout with truncated backprop')
        if f.get('tout_skip') and self.final_t:
            raise ValueError('tout_skip replaces T_out: needs final_t=False')
        if f.get('tout_every') and (f.get('layout') != 'pair' or not self.final_t or f.get('tout_skip')):
            raise ValueError('tout_every needs the pair layout and a head T_out')
        if f.get('t_roles'):
            ro = f['t_roles']
            if (f.get('layout') != 'pair' or not self.final_t or f.get('tout_every') or f.get('tout_skip')
                    or f.get('t') != 'linear' or f.get('t_form') != 'we' or f.get('t_smoe') or f.get('full_backprop')
                    or ro.get('first') not in ('in', 'skip') or ro.get('coda') not in ('shared', 'own', 'in')
                    or ro.get('loop', 'out') not in ('in', 'out') or (ro['coda'] == 'in') != (ro.get('loop') == 'in')
                    or len(self.translators) != 2):
                raise ValueError('t_roles: plain linear we translators, pair layout, truncated backprop')
            if ro['coda'] == 'own':  # the coda's own translator, built and initialised like T_out
                tc = Translator(config.d, f['t_ff'], bool(f.get('inject')), True, f.get('t_hidden', 1), linear=True,
                                form=f.get('t_form'))
                for m_ in tc.modules():
                    if isinstance(m_, nn.Linear):
                        nn.init.normal_(m_.weight, std=.02)
                self.translators.append(tc)
            if ro['coda'] == 'in':  # one translator at every position (the loop T also feeds the coda: _tx(1) -> T0)
                del self.translators[1]
        if (f.get('detach_in') or f.get('detach_out') or f.get('t_share')) and (
                f.get('t_form') != 'we' or f.get('no_anchor_cache') or f.get('t_smoe') or self.sand is not None):
            raise ValueError('detach / t_share are defined on the plain we translators with the anchor cache')
        self.tout_lambda = nn.Parameter(torch.ones(())) if f.get('tout_skip') else None
        # L262 (user, 21 Dec: "the coda gets e and the last state - also feed the T_in output? T_in is closely tied to
        # the layers"): coda input = T_out(s, e) + g * T_in(s_(R-1), e) of the final pass, g per channel, zero-initialised
        # (so the start equals DOT); the plain readout only
        self.tin_coda_g = nn.Parameter(torch.zeros(self.c.d)) if f.get('tin_coda') else None
        self.s1_every_g = nn.Parameter(torch.zeros(())) if f.get('s1_every') else None  # L262c: zero-init scalar
        self.scm_theta = nn.Parameter(torch.zeros(())) if f.get('scm') is not None else None  # SCM: g = tanh(theta)
        # Depth rotation (25 Dec; user: a RoPE / YaRN analogue for loops; cf. Rotate the Loop 2610.14030): before every pass
        # the carried state is rotated plane-wise, s <- R(omega) s (channel pairs (2i, 2i+1)), so after t passes plane i
        # has turned t omega_i; omega learned, zero-init (the start equals the plain recurrence)
        # G3 / CLPC-Tin (Gemini, 25 Dec; latent predictive coding): from pass 2 on, position i's normalised prelude
        # representation is predicted from position i - 1's state entering the pass through a rank-r map,
        # eps_i = n_e(e_i) - rms(B A s_{i-1}); the errors are integrated over passes, q <- q + eta_R eps with
        # eta_R = min(1, eta_ref / R), and enter the loop anchor as W (n_e(e) + g * q) = a + W (g * q) (the linear
        # injection W); g zero-init (the start equals the plain recurrence); names without '.weight' -> AdamW
        self.clpc_A = self.clpc_B = self.clpc_g = None
        if f.get('clpc') is not None:
            rk = int(f['clpc'].get('rank', 64))
            self.clpc_A = nn.Parameter(torch.randn(self.c.d, rk) * self.c.d ** -0.5)
            self.clpc_B = nn.Parameter(torch.randn(rk, self.c.d) * rk ** -0.5)
            self.clpc_g = nn.Parameter(torch.zeros(self.c.d))
        self._clpc_aux = None
        # G8 / FLT, Fourier-Laplace Tape (Gemini, 25 Dec): each channel k has a shadow oscillator (p_k, q_k) with a fixed
        # frequency omega_k (geometric, pi / 32 .. pi / 2) and memory radius r_k = exp(-omega_k / pi), fed by the state's
        # change, H <- r e^{i omega} (H + sin(omega) (s_{t-1} - e)), H = p + i q; the pass reads s + g * q (g = tanh(theta),
        # zero-init): a relative kernel over depth, sum_t' r^(t-t') sin((t-t') omega) sin(omega) (s_t' - e)
        self.flt_theta = None
        if f.get('flt') is not None:
            nd = self.c.d
            om = (math.pi / 32) * (16.0 ** (torch.arange(nd, dtype=torch.float32) / (nd - 1)))  # pi/32 .. pi/2
            self.register_buffer('flt_omega', om, persistent=False)
            self.flt_theta = nn.Parameter(torch.zeros(nd))
        # G4 / IA-DOT (Gemini, 25 Dec): a Bregman / dual-ascent anchor - from pass 2 the loop anchor is a0 + g * p with
        # p <- (1 - kappa eta_R) p + eta_R (s_hat - u_hat), s_hat / u_hat the RMS-normalised state entering the pass and
        # core input of the previous pass, kappa = sigmoid(zeta) (zeta 0 -> 0.5), g zero-init, eta_R = min(1, 8 / R)
        # C6 / RER, Residual Evidence Retrieval (Codex, 25 Dec; council-agreed): rank-32 keys k_j = unit(n(e_j) Wk) and
        # values v_j = n(e_{j+1}) Wv over the causal prefix (j < i, same document); after pass 1 the residual
        # r = unit(n(s_1) Wq); before each pass t >= 2, q = unit(n(s_{t-1}) Wq), b = [r . k]_+,
        # a = softmax_j(sqrt(32) q . k + log(b + eps)), r <- r - sum a b k, m <- m + sum a b^2 v, and the loop anchor is
        # a0 + m Wo (Wo zero-init). |r| never grows and sum a b^2 <= 1 over all passes (bounded memory at any depth).
        self.rer_Wq = None
        if f.get('rer') is not None:
            rr = int(f['rer'].get('rank', 32))
            sd = self.c.d ** -0.5
            self.rer_Wq = nn.Parameter(torch.randn(self.c.d, rr) * sd)
            self.rer_Wk = nn.Parameter(torch.randn(self.c.d, rr) * sd)
            self.rer_Wv = nn.Parameter(torch.randn(self.c.d, rr) * sd)
            self.rer_Wo = nn.Parameter(torch.zeros(rr, self.c.d))
        # R13 (Gemini 02; council cross-review pending): P1 / Async-DOT and P2 / GRR-DOT, both as a wrapper of each pass
        # (self._recur), off unless flagged. P1: T_in reads the state on the RMS sphere, and in training every token keeps its
        # previous state with probability p at passes >= 2 (mixed loop ages inside one forward). P2: the pass reads
        # u = T_in(rms(s), e) and writes s' = f * rms(s) + (Core(u) - u), f = sigmoid(w . u + b) per token (w zero-init, b 1).
        if f.get('async') is not None or f.get('grr') is not None:
            if f.get('grr') is not None:
                self.grr_w = nn.Parameter(torch.zeros(self.c.d))
                self.grr_b = nn.Parameter(torch.full((1,), float(f['grr'].get('b0', 1.))))
            self._recur_plain = self._recur
            self._recur = types.MethodType(DotRecurrent._recur_p12, self)
        # C1 (Codex, 25 Dec; council-agreed): depth x token-group interaction balancing of the training loss. Token groups:
        # quartiles (per batch) of c_i = 1 - cos(e_i, E[x_i]) at the predicting position; depth groups {1, 2, 3-4, 5+}. An EMA
        # table M[d, g] of the group-mean NLL minus the batch mean; D = M - M_d. - M_.g + M_.. (means over q_g = 1/4 and the
        # sampled depth shares pi_d); w = 1 + lam D[d] with lam = min(lam_max, spread / max|D|), from the table before the
        # step; both marginals are kept (sum_g q_g w = 1). Weights are 1 until every depth row has `warm` updates.
        if f.get('c1') is not None:
            self.register_buffer('c1_M', torch.zeros(4, 4), persistent=False)
            self.register_buffer('c1_cnt', torch.zeros(4), persistent=False)
            self.register_buffer('c1_pi', torch.full((4,), 0.25), persistent=False)
        # G6 / Lateral-DOT (Gemini, 25 Dec; council's G5 replacement): before core block b at pass t >= 2 the input gains
        # g_b * dbar_b, the EMA (eta_R = min(1, 8 / R)) of block b's own RMS-normalised innovation B_b(x) - x at the earlier
        # passes; g_b zero-init (the start equals the plain recurrence), 6 x 768 parameters
        self.lat_g = None
        if f.get('lateral') is not None:
            self.lat_g = nn.Parameter(torch.zeros(2 + len(self.core_extra), self.c.d))
        self.ia_zeta = self.ia_g = None
        if f.get('iadot') is not None:
            self.ia_zeta = nn.Parameter(torch.zeros(self.c.d))
            self.ia_g = nn.Parameter(torch.zeros(self.c.d))
        self.loop_rot_w = None
        if f.get('loop_rot') is not None:
            lr_cfg = dict(init='zero', base=10000.)
            lr_cfg.update(f['loop_rot'])
            if lr_cfg['init'] == 'zero':
                w0 = torch.zeros(self.c.d // 2)
            elif lr_cfg['init'] == 'rope':  # RoPE spectrum over depth: omega_i = base^(-2i/d), plane 0 turns 1 rad per pass
                w0 = float(lr_cfg['base']) ** (-torch.arange(0, self.c.d, 2, dtype=torch.float32) / self.c.d)
            elif lr_cfg['init'] == 'geo':  # Gemini (25 Dec): theta_i = omega_i delta_i, a fixed geometric spectrum omega_i
                # from 3 pi / 2 down to pi / 32 times a learned delta_i (zero-init), so AdamW's uniform step sizes still give
                # fast planes (several turns over the trained depth) and slow ones (the planes YaRN interpolates)
                hi, lo, npl = 1.5 * math.pi, math.pi / 32, self.c.d // 2
                self.register_buffer('loop_rot_omega', hi * (lo / hi) ** (torch.arange(npl, dtype=torch.float32) / (npl - 1)),
                                     persistent=False)
                w0 = torch.zeros(npl)
            else:
                raise ValueError(f"loop_rot init {lr_cfg['init']!r}")
            self.loop_rot_w = nn.Parameter(w0)
            # Codex (25 Dec): Rotate the Loop's blockwise conformal map c_g R(theta_i), G groups of contiguous planes with one
            # learned decay each, c_g = sigmoid(z_g) initialised at 0.99 (G = 0: pure rotation)
            G = int(lr_cfg.get('groups', 0))
            self.loop_rot_z = nn.Parameter(torch.full((G,), math.log(0.99 / 0.01))) if G else None
            self.loop_rot_from = int(lr_cfg.get('from', 1))  # first pass that rotates (2: loop 1 stays plain DOT)
        self.s1_gate_g = nn.Parameter(torch.zeros(self.c.d)) if f.get('s1_gate') else None  # L270: zero-init per channel
        # L271 (ELR, arXiv 2610.12582 Eq. 2, read in full 22 Dec): the adaptive-delta state update in place of 'replace' -
        # s_i = s_(i-1) + beta_i * (core(h_i) - s_(i-1)), beta_i = sigmoid(W_b h_i + b_b) * softplus(gamma) per token and
        # channel, h_i the core's input (here T_in(s_(i-1), e), ELR's s~_i); W_b, b_b, gamma zero-init (beta = 0.35),
        # shared by every loop, d^2 + 2d parameters (W_b is a linear map -> Muon, like the other core matrices)
        self.elr_wb = self.elr_gamma = None
        if f.get('elr_delta'):
            if any(f.get(k_) for k_ in ('highway', 'multires', 'loop_layers', 't_roles', 'bai', 'bo', 'tout_every',
                                         'full_backprop', 'shortcut')) or self.sand is not None:
                raise ValueError('elr_delta: plain core loop only')
            self.elr_wb = nn.Linear(self.c.d, self.c.d, bias=True)
            nn.init.zeros_(self.elr_wb.weight)
            nn.init.zeros_(self.elr_wb.bias)
            self.elr_gamma = nn.Parameter(torch.zeros(self.c.d))
        if (self.s1_gate_g is not None or f.get('tin_tap')) and (f.get('traj_out') or f.get('tout_lens') or not self.coda):
            raise ValueError('s1_gate / tin_tap: plain readout with a coda only')
        # L267 (22 Dec; the goal: r1 good AND the deep-loop gain kept): a separate head translator for exits at depth 1
        # (a copy of T_out at init, so the start equals DOT). A fused / shared one-loop loss through the shared T_out made
        # the model flat after ~8 loops; here the depth-1 readout has its own T_out (the coda stays shared)
        self.bud_in = self.bud_out = None
        if f.get('budget_cond'):  # L269: depth-budget offsets on the T_in / T_out anchors (zero-init: the start equals DOT)
            if f.get('t_form') != 'we' or f.get('no_anchor_cache') or len(self.translators) < 2:
                raise ValueError('budget_cond: the we translators with the anchor cache')
            self.bud_in = nn.Parameter(torch.zeros(7, self.c.d))
            self.bud_out = nn.Parameter(torch.zeros(7, self.c.d))
        self.tout_r1 = None
        if f.get('tout_r1'):
            if (f.get('traj_out') or f.get('tout_lens') or f.get('tout_alt') or f.get('bai') or f.get('tout_skip')
                    or f.get('bo') or not self.final_t or not self.coda or f.get('t_form') != 'we'):
                raise ValueError('tout_r1: the plain we readout with T_out and a coda only')
            import copy
            self.tout_r1 = copy.deepcopy(self.translators[len(self.translators) - 1])
        if self.tin_coda_g is not None and (f.get('traj_out') or f.get('tout_lens') or not self.coda):
            raise ValueError('tin_coda: plain readout with a coda only')
        # L249 (docs/DOT_PARCAE_CITERS_NOVELTY_20261217.md; user, 17 Dec: "are we still unique?"): the closest prior exit
        # re-injection, Chen et al. 2609.19107's boundary operator BO(h, e) = Norm(h) + alpha e (Norm parameter-free; e the
        # raw prelude output; alpha a learned scalar here, initialised at 1, where they tune it as a hyperparameter).
        #   bo=dict(where='out'), final_t=False: BO replaces T_out, T_in kept;
        #   bo=dict(where='all'), final_t=False, tin_off=True: their whole boundary design (pass 1 reads e, BO between
        #   passes and before the coda, one shared alpha) on the DOT backbone and recipe
        bo = f.get('bo')
        if bo is not None and bo.get('where') == 'tin':
            # R15 (Gemini Job 1B): Chen's operator in place of T_in only (pass 1 reads e, later passes Norm(s) + alpha e);
            # DOT's own T_out is kept, so a comparison with the sphere T_in isolates W n(e) and the outer norm
            if (not self.final_t or not f.get('tin_off') or f.get('layout') != 'pair' or f.get('t_roles')
                    or f.get('tout_skip') or f.get('tout_every')):
                raise ValueError("bo where='tin': pair layout, final_t=True, tin_off=True")
        elif bo is not None:
            if (bo.get('where') not in ('out', 'all') or self.final_t or f.get('tout_skip') or f.get('tout_every')
                    or f.get('t_roles') or f.get('layout') != 'pair'
                    or bool(f.get('tin_off')) != (bo['where'] == 'all')):  # L250h: full backprop allowed (Chen's recipe)
                raise ValueError("bo: pair layout, final_t=False; where='all' needs tin_off")
        if bo is not None and bo.get('alpha') is not None:  # L250b: Chen's recipe - a fixed, tuned alpha (Loop-2: 0.707)
            self.register_buffer('bo_alpha', torch.tensor(float(bo['alpha'])))
        else:
            self.bo_alpha = nn.Parameter(torch.ones(())) if bo is not None else None
        alt = f.get('tout_alt')
        if alt is not None:
            if (alt not in ('s1', 'norm0', 'normc') or f.get('layout') != 'pair' or self.final_t or bo is not None
                    or f.get('bai') or f.get('tout_skip') or f.get('tout_every') or f.get('t_roles')):
                raise ValueError("tout_alt: 's1' / 'norm0' / 'normc' in place of T_out (pair layout, final_t=False)")
            if alt == 'normc':
                self.tout_alt_e, self.tout_alt_out = RMSNorm(config.d), RMSNorm(config.d)
        # L250c (user, 17 Dec: "implement or run the other papers and compare"): Bai et al.'s dense information flow,
        # ported from their released loop_v3 (two BoundaryNorms with weights, StateInjection with delta_0 = -log sqrt(0.2),
        # theta_0 = log delta_0, B = I) in place of both DOT translators; the coda reads e + s_R (raw e)
        if f.get('bai'):
            if (f.get('layout') != 'pair' or self.final_t or not f.get('tin_off') or bo is not None
                    or f.get('tout_skip') or f.get('tout_every') or f.get('t_roles')):
                raise ValueError('bai: pair layout with final_t=False and tin_off (it replaces both translators)')
            d0 = -math.log(math.sqrt(.2))
            self.bai_norm_e, self.bai_norm_b = RMSNorm(config.d), RMSNorm(config.d)
            self.bai_dt = nn.Parameter(torch.full((config.d,), math.log(math.expm1(d0))))
            self.bai_theta = nn.Parameter(torch.full((config.d,), math.log(d0)))
            self.bai_B = nn.Linear(config.d, config.d, bias=False)
            with torch.no_grad():
                self.bai_B.weight.copy_(torch.eye(config.d))
        sites = {'prelude': self.blocks[0], 'coda': self.blocks[3] if self.coda else None,
                 **{f'core{j}': b for j, b in enumerate((self.blocks[1], self.blocks[2], *self.core_extra))}}
        apps = f.get('prelude_layers', 1) + n_core * self.mean_recurrence + self.coda * f.get('coda_layers', 1)
        down_scale = 1 / math.sqrt(2 * apps) if f.get('scaled_init') else 1.
        if f.get('ffn_wide'):
            from efficient_llm.dot_pool.model import MLP as _BlockMLP
            cw = f['ffn_wide']
            for site in cw['sites']:
                if sites.get(site) is None:
                    raise ValueError(f'ffn_wide: no block {site}')
                mlp = _BlockMLP(config.d, int(cw['width']))
                for m_ in mlp.modules():
                    if isinstance(m_, nn.Linear):
                        nn.init.normal_(m_.weight, std=.02)
                with torch.no_grad():
                    mlp.down_proj.weight.mul_(down_scale)
                sites[site].mlp = mlp
        self._block_moes = []
        if f.get('block_moe'):
            cm = {**dict(e=64, top=8, hidden=384, balance=.01, zloss=1e-3, renorm=True, dispatch='grouped'), **f['block_moe']}
            for site in cm['sites']:
                if sites.get(site) is None:
                    raise ValueError(f'block_moe: no block {site}')
                moe = SparseTMoE(config.d, cm['e'], cm['top'], cm['balance'], cm['zloss'], 'swiglu', cm['hidden'])
                moe.dispatch, moe.lb_norm, moe.renorm = cm['dispatch'], True, bool(cm['renorm'])
                with torch.no_grad():
                    for ex in moe.experts:
                        ex.down_proj.weight.mul_(down_scale)
                sites[site].mlp = _MoEFFN(moe)
                self._block_moes.append((site, moe))
        self.tsh = None
        if f.get('t_share'):
            cs_ = {**dict(shared=0, private=0), **f['t_share']}
            S, Pw = int(cs_['shared']), int(cs_['private'])
            if f.get('t') != 'linear' or len(self.translators) != 2 or S <= 0:
                raise ValueError('t_share: two linear we translators and a shared width > 0')
            self.tsh = nn.ModuleDict(dict(norm=RMSNorm(config.d), gate=nn.Linear(config.d, S, bias=False),
                                          up=nn.Linear(config.d, S, bias=False),
                                          out_in=nn.Linear(S, config.d, bias=False), out_out=nn.Linear(S, config.d, bias=False)))
            if Pw:
                self.tsh['priv_in'] = TMLP(config.d, config.d, Pw)
                self.tsh['priv_out'] = TMLP(config.d, config.d, Pw)
            for m_ in self.tsh.modules():
                if isinstance(m_, nn.Linear):
                    nn.init.normal_(m_.weight, std=.02)
            for t_ in self.translators:  # the linear W is replaced (honest parameter count)
                del t_.mlp
        # L219: MASA on the loop (the core's own matrices as atoms, per-loop coefficients) or MASA as published (S shared
        # atoms replacing the core's projections); built last, so every other tensor keeps the base arm's init
        self.masa_embed = self.masa_core = None
        n_core_l = 2 + len(self.core_extra)
        if f.get('masa_loop'):
            ml = f['masa_loop']
            self.masa_embed = MasaLoop(n_core_l, ml['projs'], ml.get('groups', 2), ml.get('mode', 'direct'))
        if f.get('masa_core'):
            mc = f['masa_core']
            core_b = [self.blocks[1], self.blocks[2], *self.core_extra]
            w0 = core_b[0].self_attn.q_proj.weight
            att0 = core_b[0].self_attn.c
            if att0.kv_heads != att0.heads or att0.heads * att0.head_dim != config.d:  # code review F9.1
                raise ValueError('masa_core assumes square MHA projections (heads = kv_heads, heads * head_dim = d)')
            self.masa_core = MasaCore(w0.shape[0], w0.shape[1], n_core_l, int(mc['S']), mc['projs'], mc.get('mlp', False))
            for b in core_b:  # the replaced per-layer projections are removed (honest parameter count)
                for p_ in mc['projs']:
                    delattr(b.self_attn, f'{p_}_proj')
        self._cpn = []
        if f.get('cprms') is not None:
            # L204 (user, 11 Dec: "variants in the core layers too, not only in T"): the two pre-norms of every shared core
            # block as partial RMSNorms; cprms_rot None = the first block always, 'loop' = the block moves with the loop
            # (the same block in every core layer), 'layer' = it moves with the layer and the loop
            # L205: 'layerfix' = a different block per norm, the same in every loop (stride 0); cprms_stride overrides
            # the layer mode's loop stride (2 * #core norms by default; 1 for fractions where that stride is 0 mod nb)
            rot = f.get('cprms_rot')
            if rot not in (None, 'loop', 'layer', 'layerfix') or f.get('layout') != 'pair' or getattr(self, 'loop_layers', None):
                raise ValueError('cprms_rot is None / loop / layer / layerfix, on the shared core of the pair layout')
            core = [self.blocks[1], self.blocks[2], *self.core_extra]
            stride = {'layer': int(f.get('cprms_stride', 2 * len(core))), 'layerfix': 0}.get(rot, 1)
            for i, blk in enumerate(core):
                for j, name in enumerate(('input_layernorm', 'post_attention_layernorm')):
                    pn = PartialRMSNorm(config.d, f['cprms'], rot is not None,
                                        offset=2 * i + j if rot in ('layer', 'layerfix') else 0, stride=stride)
                    pn.weight.data.copy_(getattr(blk, name).weight.data)
                    setattr(blk, name, pn)
                    self._cpn.append(pn)

        # L251 (docs/DOT_PRELUDE_KEYED_ATTENTION_20261218.md; user, 18 Dec): prelude-keyed dual-address attention. A key
        # anchor K(e) = W_Ke RMSNorm_anc(e) (ha anchor heads, each broadcast to heads / ha attention heads, GQA-style) is
        # computed once per forward and added, through a per-head gate alpha (zero init), to W_K x of the attention in the
        # chosen blocks (before k_norm and RoPE); 'v' / 'kv' add V(e) to W_V x the same way. Built last, so every other
        # tensor keeps the base arm's initialisation; alpha = 0 makes step 0 bit-identical to DOT.
        self.anc_cfg = None
        if f.get('anc_attn'):
            ca = {**dict(kind='k', ha=2, sites=('core1', 'core3', 'core5', 'coda')), **f['anc_attn']}
            H, hd = config.heads, config.head_dim
            if (ca['kind'] not in ('k', 'v', 'kv') or f.get('layout') != 'pair' or H % int(ca['ha'])
                    or config.kv_heads != H or 'prelude' in ca['sites']):  # e is the prelude's output
                raise ValueError('anc_attn: kind k / v / kv on the MHA pair layout; ha must divide the heads')
            bmap = {'prelude': self.blocks[0], 'coda': self.blocks[3] if self.coda else None,
                    **{f'core{j}': b for j, b in enumerate((self.blocks[1], self.blocks[2], *self.core_extra))}}
            blocks = [bmap.get(n) for n in ca['sites']]
            if any(b is None or type(b.self_attn).__name__ != 'Attention' for b in blocks):
                raise ValueError('anc_attn: every site must be a block with the plain attention')
            self.anc_norm = RMSNorm(config.d)
            w = int(ca['ha']) * hd
            if 'k' in ca['kind']:
                self.anc_k_proj = nn.Linear(config.d, w, bias=False)
                nn.init.normal_(self.anc_k_proj.weight, std=.02)
                self.anc_alpha_k = nn.Parameter(torch.zeros(len(blocks), H))
            if 'v' in ca['kind']:
                self.anc_v_proj = nn.Linear(config.d, w, bias=False)
                nn.init.normal_(self.anc_v_proj.weight, std=.02)
                self.anc_alpha_v = nn.Parameter(torch.zeros(len(blocks), H))
            for blk in blocks:
                blk.self_attn.forward = types.MethodType(_anchored_attention_forward, blk.self_attn)
            object.__setattr__(self, '_anc_blocks', blocks)  # not registered: they are already submodules
            self.anc_cfg = ca

    def _anc_set(self, e):
        """L251: the gated anchor terms of this forward, attached to each site's attention (read by its forward)."""
        ca = self.anc_cfg
        b, t, _ = e.shape
        H, hd, ha = self.c.heads, self.c.head_dim, int(ca['ha'])
        en = self.anc_norm(e)
        terms = {}
        for kind in ('k', 'v'):
            if kind in ca['kind']:
                z = getattr(self, f'anc_{kind}_proj')(en).view(b, t, ha, hd).repeat_interleave(H // ha, dim=2)
                terms[kind] = (z, getattr(self, f'anc_alpha_{kind}'))
        for j, blk in enumerate(self._anc_blocks):
            add = {kind: (alpha[j].view(1, 1, H, 1).to(z.dtype) * z).reshape(b, t, H * hd)
                   for kind, (z, alpha) in terms.items()}
            blk.self_attn.__dict__['_anc_add'] = add

    def _swap_relu2(self, ff, d):
        from efficient_llm.dot_pool.model import MLP
        f = self.f
        scale = 1.
        if f.get('scaled_init'):  # as DotRecurrent's scaled init: std / sqrt(2 L), L = applications at r = mean
            apps = f.get('prelude_layers', 1) + f.get('core_layers', 2) * self.mean_recurrence + self.coda * f.get('coda_layers', 1)
            scale = 1 / math.sqrt(2 * apps)
        n = 0
        for module in list(self.modules()):
            if isinstance(module.__dict__.get('_modules', {}).get('mlp'), MLP):
                new = ReLU2MLP(d, ff)
                nn.init.normal_(new.up_proj.weight, std=.02)
                nn.init.normal_(new.down_proj.weight, std=.02 * scale)
                module.mlp = new
                n += 1
        if n == 0:
            raise ValueError('no block MLP to replace')

    def _mids(self):
        return () if self.t_mid is None else (self.t_mid, *self.t_mid_more)

    def _anchors(self, e):
        if getattr(self, 'tsh', None) is not None:  # L243 t_share: shared SwiGLU features, once per forward
            m = self.tsh
            u = m['norm'](e)
            z = F.silu(m['gate'](u)) * m['up'](u)
            a_in, a_out = m['out_in'](z), m['out_out'](z)
            if 'priv_in' in m:
                a_in = a_in + m['priv_in'](self.translators[0].norm_e(e))
                a_out = a_out + m['priv_out'](self.translators[1].norm_e(e))
            return (a_in, a_out)
        if self.f.get('detach_in') or self.f.get('detach_out') or (
                self.f.get('tin_off') and self.f.get('t_form') == 'we' and self.t_mid is None
                and getattr(self, 'smoe', None) is None and getattr(self, 'tmoe', None) is None
                and getattr(self, 'sand', None) is None):
            # L243: stop_gradient(e) before the anchor's norm; tin_off: the entrance anchor is never used - not
            # computed (follow-up review: its projection ran for nothing)
            last = len(self.translators) - 1
            if self.t_mid is not None or self.f.get('t_form') != 'we':
                raise ValueError('detach: plain we translators only')
            return tuple(None if (i == 0 and self.f.get('tin_off')) else
                         t.anchor(e.detach() if (i == 0 and self.f.get('detach_in')) or
                                  (i == last and self.f.get('detach_out')) else e)
                         for i, t in enumerate(self.translators))
        a = super()._anchors(e)  # the mid translators' anchors too, once per forward (we / weraw)
        if a is not None:
            a = a + tuple(t.anchor(e) for t in self._mids())
            if getattr(self, 'sand', None) is not None and self.sand.own_w:  # L208: the sandwich T's anchor, last
                if getattr(self, 'sand_moe', None) is None:
                    a = a + (self.sand.anchor(e),)
                elif self.sand_moe_cfg['route'] == 'e':  # L239: the e-routed mixture, once per forward (as review M3)
                    ne = self.sand.norm_e(e)
                    a = a + (self.sand_moe(ne, ne),)
            if getattr(self, 'tmoe', None) is not None:  # L228: expert terms (and e-routed weights), once per forward
                self._tmoe_pos = len(a)
                a = a + tuple(self._tmoe_terms(i, e) for i in range(len(self.translators)))
        return a

    def router_stats(self):
        """L232: the sparse MoE-T routers' running load / entropy / aux (None without t_smoe / sand_smoe), for the
        training log. L239: the sandwich MoE under the key 'sand'."""
        out = {}
        if getattr(self, 'smoe', None) is not None:
            out.update({f't{i}': self.smoe[k].stats() for i, k in self.smoe_idx.items()})
        if getattr(self, 'sand_moe', None) is not None:
            out['sand'] = self.sand_moe.stats()
        for site, m in getattr(self, '_block_moes', ()):  # L243: block FFN MoEs
            out[f'b_{site}'] = m.stats()
        return out or None

    def _tmoe_terms(self, i, e):
        """L228: (dA, pi_e) for translator i: dA (B, T, K, d) = B_k A_k n_i(e); pi_e (B, T, K) for route 'e' else None."""
        ne = self.translators[i].norm_e(e).float()
        if self.tmoe['rank'] is None:
            nx = self.translators[i].norm_e(e)
            dA = torch.stack([lin(nx) for lin in self.tmoe_W[i]], 2).float()
        else:
            low = torch.einsum('btd,krd->btkr', ne, self.tmoe_A[i].float())
            dA = torch.einsum('btkr,kdr->btkd', low, self.tmoe_B[i].float())
        pi = torch.softmax(torch.einsum('btd,kd->btk', ne, self.tmoe_R[i].float()), -1) if self.tmoe['route'] == 'e' else None
        return dA, pi

    def _recur(self, s, e, pos, segments, a=None, dsig=None, loop=None, fb=None):
        if getattr(self, '_lat_st', None) is not None:  # G6: this call's pass index (no checkpointing with lateral)
            self._lat_st['t'] += 1
        if loop is not None:  # L145: the recurrence index for the loop-modulated core FFNs (set inside: recompute-safe)
            for m in self.loop_mods:
                m.loop = loop
        if self.f.get('prms') is not None:  # L203: the partial norm's block follows the recurrence index
            self.translators[0].norm_out.loop = loop
        for pn in self._cpn:  # L204: the core's partial norms too
            pn.loop = loop
        if self.f.get('tout_every') and int(loop or 1) >= 2:
            # L246 (user, 16 Dec: "T_in runs every loop but T_out once - tried T_out at every loop?"): T_out (the head's
            # translator, same weights and cached anchor) also closes every loop, so each recurrence is T_in -> core ->
            # T_out; the last one is the existing head T_out. r = 1 is unchanged; no parameters
            s = self._tx(1, s, e, a)
        if self.f.get('t_proj') or (dsig is not None and self.f['t_depth_pos'] == 'rot'):
            # L114: the loop T's injection u = W n(e), optionally rotated by the recurrence index (RoPE-style, channel
            # pairs (2j, 2j + 1) by angle (i - 1) theta_j; |u| is unchanged), and optionally a projection injection:
            # norm_out(s - (s . u_hat) u_hat + u), so the state's component along u is replaced by u at every recurrence
            # instead of accumulating (one rank-1 projection, no parameters)
            u = self.translators[0].anchor(e) if a is None else a[0]
            if dsig is not None:
                c, sn = dsig.to(u.dtype)
                ue, uo = u[..., 0::2], u[..., 1::2]
                u = torch.stack([ue * c - uo * sn, ue * sn + uo * c], -1).flatten(-2)
            if self.f.get('t_proj'):
                uf = u.float()
                uh = uf / uf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                s = (s.float() - (s.float() * uh).sum(-1, keepdim=True) * uh).to(s.dtype)
            h = self.translators[0](s, e, anchor=u)
        elif fb is not None:  # L187: the previous recurrence's draft readout joins the loop T's anchor
            base = self.translators[0].anchor(e) if a is None else a[0]
            h = self.translators[0](s, e, anchor=base + self.fb_V(self.fb_norm(fb)).to(base.dtype))
        elif dsig is None and self.f.get('t_roles'):
            # L248 (user, 16 Dec: "swap the roles of T_in and T_out"): T_in (or nothing, first='skip') only before the first
            # pass; T_out's translator (weights + cached anchor) between passes; the coda reads T_out (coda='shared') or
            # its own third translator (coda='own', via _tx(1) = the last translator)
            if int(loop or 1) >= 2:
                h = (self._tx(0, s, e, a) if self.f['t_roles'].get('loop', 'out') == 'in'
                     else self.translators[1](s, e, anchor=None if a is None else a[1]))
            else:
                h = s if self.f['t_roles']['first'] == 'skip' else self._tx(0, s, e, a)
        elif dsig is None and self.f.get('bai'):
            # L250c: Bai et al. 2611.34276 'loop_v3' (their runtime/training/recurrent.py): pass 1 reads N_e(e); every
            # later pass alpha * N_b(s) + delta * B N_e(e), alpha = exp(-exp theta), delta = softplus(dt) (per channel)
            emb = self.bai_norm_e(e)
            if int(loop or 1) < 2:
                h = emb
            else:
                delta = F.softplus(self.bai_dt.float())
                alpha = torch.exp(-torch.exp(self.bai_theta.float()))
                h = (alpha * self.bai_norm_b(s).float() + delta * self.bai_B(emb).float()).to(s.dtype)
        elif dsig is None and (self.f.get('bo') or {}).get('where') in ('all', 'tin'):
            # L249: Chen et al. 2609.19107's boundary operator in place of T_in - the first pass reads s0 = e unchanged,
            # every later pass Norm(s) + alpha e (the same parameter-free map and alpha as before the coda)
            h = s if int(loop or 1) < 2 else _bo_norm(s) + self.bo_alpha.to(s.dtype) * e.to(s.dtype)
        elif dsig is None and self.f.get('apr') is not None:  # D1 / APR-DOT: an anchor-free register block
            h = self._apr_tin(s, e, a)
        elif dsig is None and self.f.get('cac') is not None and int(loop or 1) >= 2:  # D2 / CAC-DOT: tau-scaled anchor
            u = self.translators[0].anchor(e) if a is None else a[0]
            tok = getattr(self, '_cac_tau_tok', None)  # R20 DAC (evaluation hook): a per-token tau (B, T) for this pass
            h = self.translators[0](s, e, anchor=(u * tok[..., None].to(u.dtype)) if tok is not None
                                    else u * float(self._cac_tau))
        elif dsig is None:
            h = s if (self.f.get('tin_off') or (loop == 1 and self.f.get('t_first') == 'skip')) else self._tx(0, s, e, a)
        elif self.f['t_depth_pos'] == 'add':  # L96: norm_out(s + W n(e) + c(i)), c added to the loop T's anchor
            h = self.translators[0](s, e, anchor=(self.translators[0].anchor(e) if a is None else a[0]) + dsig.to(s.dtype))
        else:  # 'film': T(s, e) * (1 + gamma(i)) + beta(i)
            g, b = dsig.to(s.dtype).chunk(2, -1)
            h = self._tx(0, s, e, a) * (1 + g) + b
        h_in = h
        if getattr(self, 'tin_coda_g', None) is not None or self.f.get('tin_tap'):  # L262 / L270: the last pass's T_in output
            self._tin_last = h_in
        mids = dict(zip(self.t_mid_at, range(len(self._mids()))))
        core_blocks = (self.blocks[1], self.blocks[2], *self.core_extra)
        if self.f.get('multires') and loop is not None and loop >= 3:  # L189: a coarser time scale for each deeper loop
            return h + self._coarse_update(h, core_blocks, min(2 ** (loop - 2), int(self.f['multires'])), segments)
        if getattr(self, 'loop_layers', None) is not None:  # L155: the loop's own list of core blocks
            r, ls = max(int(loop or 1), 1), self.loop_layers
            j = min(r, ls['sets']) - 1 if ls['wrap'] == 'clamp' else (r - 1) % ls['sets']
            core_blocks = self._layer_sets[j]
        cn, odd = self.f.get('core_norm'), int(loop or 1) % 2 == 1
        # L216 (user, 12 Dec: "loop 1 with many layers, later loops with only a few?"; "dropout differing between loops?"):
        # the core blocks a loop >= 2 runs - a fixed subset (loop_blocks: tail3 = B4..B6, head3 = B1..B3, tail2 = B5, B6;
        # also an evaluation-only override eval_mode['loop_blocks']) or, in training only, each block dropped with
        # probability layerdrop (seeded by step, loop and block; at least one block kept). Loop 1 always runs every block.
        # L216b: unit dropout in training (loops >= 2, or every loop with udrop_all) and a fixed FFN slice in loops >= 2
        later = int(loop or 1) >= 2
        udrop = float(self.f.get('udrop', 0.)) if self.training and (later or self.f.get('udrop_all')) else 0.
        ffn_frac = float(self.f.get('ffn_later', 1.)) if later else 1.
        keep = None
        lb = self.f.get('loop_blocks') if self.training else (self.eval_mode.get('loop_blocks') or self.f.get('loop_blocks'))
        n_core_blocks = len(core_blocks)
        if int(loop or 1) >= 2 and lb:
            keep = {'tail3': [n_core_blocks - 3, n_core_blocks - 2, n_core_blocks - 1], 'head3': [0, 1, 2],
                    'tail2': [n_core_blocks - 2, n_core_blocks - 1]}[lb]
        elif int(loop or 1) >= 2 and self.training and self.f.get('layerdrop'):
            g = torch.Generator().manual_seed(777 + 7919 * int(getattr(self, '_step_now', 0)) + 31 * int(loop))
            keep = [j for j in range(n_core_blocks) if float(torch.rand(1, generator=g)) >= float(self.f['layerdrop'])]
            keep = keep or [n_core_blocks - 1]
        if self.f.get('core_rev_alt') and not odd:  # L206: even loops run the shared core blocks in reverse order
            core_blocks = tuple(core_blocks)[::-1]
        mode = ('post' if cn == 'post' or (cn == 'prepost' and int(loop or 1) >= 2) or (cn == 'postpre' and int(loop or 1) == 1)
                else 'pre')
        mode = getattr(self, '_mode_override', None) or mode  # L207: a curriculum phase fixes the arrangement
        swap = bool(self.f.get('core_order_alt')) and not odd
        # L217 (user, 12 Dec: share W_q/k/v between layers - one set in loop 1, another in later loops, no new
        # parameters): core blocks paired (B1, B2), (B3, B4), (B5, B6); in loop 1 both blocks of a pair use the first
        # block's projections named in qkv_bank, in loops >= 2 the second block's
        banks = None
        if self.f.get('qkv_bank'):
            full = tuple(core_blocks)
            src = [full[(i // 2) * 2 + (1 if later else 0)].self_attn for i in range(len(full))]
            banks = [(src[i], self.f['qkv_bank']) for i in range(len(full))]
        elif not self.training and self.eval_mode.get('swap'):
            # L218 (user, 12 Dec: in a single pass, does swapping W_q / W_k / W_v between layers hurt?) - evaluation
            # only: every core block uses its pair partner's (B1<->B2, B3<->B4, B5<->B6) projections named in 'swap'
            full = tuple(core_blocks)
            banks = [(full[i ^ 1].self_attn, self.eval_mode['swap']) for i in range(len(full))]
        aws = None  # L219: per-layer synthesised attention matrices (MASA on the loop, or MASA as published on the core)
        if getattr(self, 'masa_embed', None) is not None:
            full = tuple(core_blocks)
            cs = self.masa_embed.coeffs(loop)
            aws = [dict() for _ in full]
            for p_, c_ in cs.items():
                st = torch.stack([getattr(b.self_attn, f'{p_}_proj').weight for b in full])
                w_ = torch.einsum('ls,soi->loi', c_.to(st.dtype), st)
                for l_ in range(len(full)):
                    aws[l_][p_] = w_[l_]
        elif getattr(self, 'masa_core', None) is not None:
            ws_ = self.masa_core.weights()
            aws = [{p_: w_[l_] for p_, w_ in ws_.items()} for l_ in range(len(tuple(core_blocks)))]
        if self.sand is not None:  # L208: the sandwich core - the loop's block order, the shared T before blocks 2..n
            if getattr(self, 'sand_pos', None) is not None:  # L215: each position computes its own anchor below
                u = None
            elif self.f.get('sand_share'):  # L209: the loop T's own anchor W n(e)
                u = a[0] if a is not None else self.translators[0].anchor(e)
            elif self.f.get('sand_anchor') is False:  # L214: renormalise + receiver code only, no input anchor
                u = torch.zeros((), dtype=h.dtype, device=h.device)
            elif getattr(self, 'sand_moe', None) is not None:  # L239: the standard sparse MoE in place of W
                if self.sand_moe_cfg['route'] == 'e':
                    if a is not None:
                        u = a[-1]
                    else:
                        ne_ = self.sand.norm_e(e)
                        u = self.sand_moe(ne_, ne_)
                    u = u.to(h.dtype)
                else:  # route 's': mixed per boundary below, from the state entering it
                    u, ne_ = None, self.sand.norm_e(e)
            else:
                u = a[-1] if a is not None else self.sand.anchor(e)
            smoe_s = getattr(self, 'sand_moe', None) is not None and self.sand_moe_cfg['route'] == 's'
            order = self._sand_order(loop, len(core_blocks))
            if keep is not None:
                order = [j for j in order if j in keep]
            if self.f.get('sand_prms') is not None:  # L212: the sandwich T's output norm as a loop-rotating partial norm
                self.sand.norm_out.loop = loop
            ev = int(self.f.get('sand_every', 1))  # L240: the sandwich T only after every ev-th block (1: every boundary)
            for p_, j in enumerate(order):
                if (p_ > 0 and p_ % ev == 0) or (keep is not None and j != 0):  # L216: a subset entering at j gets T too
                    if getattr(self, 'sand_pos', None) is not None:  # L215: the T of the boundary before block j
                        pt = self.sand_pos[j - 1]  # (code review F4: indexed by the receiving block, not the list position)
                        h = pt(h, pt.anchor(e), 0)
                    elif smoe_s:  # L239: the router reads the normalised state entering this boundary
                        z_ = F.rms_norm(h.float(), (h.shape[-1],), eps=1e-6)
                        h = self.sand(h, self.sand_moe(ne_, z_).to(h.dtype), j)
                    else:
                        h = self.sand(h, u, j)
                # L212: the core arrangement (pre / post-norm, sub-layer order) applies inside the sandwich core too
                bk = None if banks is None else banks[j]
                aw_ = None if aws is None else aws[j]
                h = (core_blocks[j](h, pos, segments) if mode == 'pre' and not swap and not (udrop or ffn_frac < 1)
                     and bk is None and aw_ is None
                     else self._core_step(core_blocks[j], h, pos, segments, mode, swap, udrop, ffn_frac, bk, aw_))
            core_blocks = ()
        if keep is not None and core_blocks:  # L216: the plain core runs only the kept blocks
            core_blocks = tuple(core_blocks[j] for j in keep)
            banks = None if banks is None else [banks[j] for j in keep]
            aws = None if aws is None else [aws[j] for j in keep]
        tap_at = getattr(self, '_tap_at', None)  # L257: core blocks of this pass whose outputs feed the final pass
        for i, block in enumerate(core_blocks):
            if i in mids:
                j = mids[i]
                h = self._mids()[j](h, e, anchor=None if a is None else a[len(self.translators) + j])
            bk = None if banks is None else banks[i]
            aw_ = None if aws is None else aws[i]
            if tap_at and i in tap_at and torch.is_grad_enabled():
                # L262: the pass lies inside the backprop window - an ordinary application; the tap is its output (its
                # graph shared with the main path) or, with tap_grad False, that output detached
                h = block(h, pos, segments)
                self._taps.append(h if self._tap_grad else h.detach())
                continue
            if tap_at and i in tap_at:
                # L257 (docs/DOT_DIRECT_SHORTCUTS_20261220.md, variant A): this one block application keeps its own
                # graph (input detached) even inside the no-grad passes; the ordinary state continues detached
                with torch.enable_grad() if self._tap_grad else nullcontext():
                    y = block(h.detach(), pos, segments)
                self._taps.append(y)
                h = y.detach()
                continue
            lat = getattr(self, '_lat_st', None)  # G6 Lateral-DOT: block i's own innovation from the earlier passes
            if lat is not None and lat['t'] >= 2 and lat['dbar'][i] is not None and not lat['off']:
                h = (h.float() + self.lat_g[i].float() * lat['dbar'][i]).to(h.dtype)
            h_lat_in = h
            h = (block(h, pos, segments) if mode == 'pre' and not swap and not (udrop or ffn_frac < 1) and bk is None
                 and aw_ is None
                 else self._core_step(block, h, pos, segments, mode, swap, udrop, ffn_frac, bk, aw_))
            if lat is not None and (lat['freeze'] is None or lat['t'] <= int(lat['freeze'])):
                inn = F.rms_norm((h.float() - h_lat_in.float()), (h.shape[-1],))
                lat['dbar'][i] = inn if lat['dbar'][i] is None else (1 - lat['eta']) * lat['dbar'][i] + lat['eta'] * inn
        if self.f.get('highway') is not None and loop is not None and loop >= 2:  # L186: u_t = u_(t-1) + alpha_t Delta_t
            g = (torch.sigmoid(h_in.float() @ self.hw_w.float() + self.hw_beta.float()).unsqueeze(-1)
                 if self.f['highway'] == 'tokgate' else torch.sigmoid(self.hw_beta.float()))
            return (s.float() + 2. ** -(loop - 2) * g * (h.float() - h_in.float())).to(h.dtype)
        if getattr(self, 'elr_wb', None) is not None:  # L271: ELR adaptive delta (every loop, loop 1 included)
            beta = torch.sigmoid(self.elr_wb(h_in).float()) * F.softplus(self.elr_gamma.float())
            return (s.float() + beta * (h.float() - s.float())).to(h.dtype)
        return h

    @staticmethod
    def _coarse_update(h, core_blocks, k, segments):
        """L189 (user, 9 Dec: a strong new component): the shared core on the sequence pooled by k. Block j is the mean of
        positions jk .. jk + k - 1 (rotary position = its last token); the coarse sequence is causal in j. Fine position i
        receives the core's update of the last block that ends at or before i (j = floor((i + 1) / k) - 1; none before
        the first block ends), so nothing reads a later token. No parameters: loops 1 - 2 are the base model exactly."""
        if segments is not None:
            raise NotImplementedError('multires assumes single-document rows')
        b, n, d = h.shape
        if n % k:
            raise ValueError(f'sequence length {n} is not a multiple of the stride {k}')
        hc = h.reshape(b, n // k, k, d).mean(2)
        pos = (torch.arange(n // k, device=h.device) * k + k - 1).expand(b, -1)
        oc = hc
        for block in core_blocks:
            oc = block(oc, pos, None)
        idx = (torch.arange(n, device=h.device) + 1) // k - 1
        up = (oc - hc)[:, idx.clamp_min(0)] * (idx >= 0).to(h.dtype)[None, :, None]
        return up

    def eval_variants(self):
        v = super().eval_variants()
        if self.f.get('layerdrop') or self.f.get('loop_blocks'):  # L216: cheap later loops, measured on the same model
            for lb in ('tail3', 'head3'):
                v += [(f'r{k}_{lb}', dict(steps=k, loop_blocks=lb)) for k in (2, 4)]
        return v

    def _sand_order(self, loop, n):
        """L208: the core block order of a loop - a training override (the order-robust phase), else loop 1 canonical and
        later loops 'rev' (even loops reversed) or 'rand' (a fixed random permutation per loop index)."""
        if getattr(self, '_order_override', None) is not None:
            return self._order_override
        r, how = int(loop or 1), self.f.get('sand_order', 'fixed')
        if how == 'fixed' or r == 1:
            return list(range(n))
        if how == 'rev':
            return list(range(n))[::-1] if r % 2 == 0 else list(range(n))
        if how == 'cyc':  # L209: loop r starts at block (r - 1) mod n (one new adjacency, n-1 -> 0)
            return [(i + r - 1) % n for i in range(n)]
        if how == 'pairswap':  # L209: even loops swap neighbouring blocks (1, 0, 3, 2, 5, 4)
            return [i ^ 1 if i ^ 1 < n else i for i in range(n)] if r % 2 == 0 else list(range(n))
        if how == 'randtrain' and self.training:  # L209: a fresh random order per training step and loop
            return torch.randperm(n, generator=torch.Generator().manual_seed(
                90001 + 7919 * int(getattr(self, '_step_now', 0)) + r)).tolist()
        return torch.randperm(n, generator=torch.Generator().manual_seed(20261211 + r)).tolist()

    @staticmethod
    def _attn_banked(att, src, which, x, pos, segments):
        """L217: block attention whose q / k / v projections (those named in `which`) come from block `src`'s attention
        module; everything else (QK-norms, RoPE, o_proj) stays the block's own (as dot_pool Attention.forward)."""
        from efficient_llm.dot_pool.model import attend
        c = att.c
        b, t, _ = x.shape
        qp = src.q_proj if 'q' in which else att.q_proj
        kp = src.k_proj if 'k' in which else att.k_proj
        vp = src.v_proj if 'v' in which else att.v_proj
        q = att.q_norm(qp(x).view(b, t, c.heads, c.head_dim))
        k = att.k_norm(kp(x).view(b, t, c.kv_heads, c.head_dim))
        v = vp(x).view(b, t, c.kv_heads, c.head_dim)
        angles = pos.float()[..., None] * att.inv
        angles = torch.cat([angles, angles], -1)[:, :, None, :]
        cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)

        def rotary(z):
            return z * cos + torch.cat([-z[..., c.head_dim // 2:], z[..., :c.head_dim // 2]], -1) * sin
        return att.o_proj(attend(rotary(q), rotary(k), v, segments, c.backend))

    @staticmethod
    def _attn_weights(att, ws, x, pos, segments):
        """L219: block attention with explicit projection matrices ws = {'q','k','v'(,'o'): (out, in)} (missing ones are
        the block's own); QK-norms and RoPE the block's own (as dot_pool Attention.forward)."""
        from efficient_llm.dot_pool.model import attend
        c = att.c
        b, t, _ = x.shape
        lin = lambda name: (lambda z: F.linear(z, ws[name].to(z.dtype))) if name in ws else getattr(att, f'{name}_proj')
        q = att.q_norm(lin('q')(x).view(b, t, c.heads, c.head_dim))
        k = att.k_norm(lin('k')(x).view(b, t, c.kv_heads, c.head_dim))
        v = lin('v')(x).view(b, t, c.kv_heads, c.head_dim)
        angles = pos.float()[..., None] * att.inv
        angles = torch.cat([angles, angles], -1)[:, :, None, :]
        cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)

        def rotary(z):
            return z * cos + torch.cat([-z[..., c.head_dim // 2:], z[..., :c.head_dim // 2]], -1) * sin
        return lin('o')(attend(rotary(q), rotary(k), v, segments, c.backend))

    @staticmethod
    def _core_step(block, h, pos, segments, mode, swap, drop=0., ffn_frac=1., bank=None, aw=None):
        """L206 (user, 11 Dec: "keep the main parameters but change factors such as pre-norm -> post-norm in the core
        between loops"): the same block weights and norms in another arrangement. post: h = n1(h + Attn(h)), then
        h = n2(h + MLP(h)) (input_layernorm / post_attention_layernorm reused as the post-norms); swap: the MLP sub-layer
        before the attention sub-layer (each with its own pre-norm, or post-norm in post mode)."""
        n1, n2 = block.input_layernorm, block.post_attention_layernorm
        # L216b: drop = unit dropout on each sub-layer's output (the caller passes it in training only); ffn_frac < 1 runs
        # only the first ffn_frac of the FFN hidden units (a fixed slice, training and inference alike)
        d = (lambda y: F.dropout(y, drop, True)) if drop else (lambda y: y)

        def ffn(x):
            if ffn_frac >= 1:
                return block.mlp(x)
            m, k = block.mlp, int(round(block.mlp.gate_proj.weight.shape[0] * ffn_frac))
            return F.linear(F.silu(F.linear(x, m.gate_proj.weight[:k])) * F.linear(x, m.up_proj.weight[:k]),
                            m.down_proj.weight[:, :k])

        def sa(x):  # L217: bank = (source attention module, which projections) or None; L219: aw = explicit weights
            if aw is not None:
                return DotPair._attn_weights(block.self_attn, aw, x, pos, segments)
            return block.self_attn(x, pos, segments) if bank is None else DotPair._attn_banked(block.self_attn, bank[0], bank[1], x, pos, segments)

        def attn(x):
            return n1(x + d(sa(x))) if mode == 'post' else x + d(sa(n1(x)))

        def mlp(x):
            return n2(x + d(ffn(x))) if mode == 'post' else x + d(ffn(n2(x)))
        return attn(mlp(h)) if swap else mlp(attn(h))

    def _recur_delta(self, s, e, d, pos, segments):
        return self.blocks[2](self.blocks[1](self.translators[0](s, e, delta=d), pos, segments), pos, segments)

    def _recur_prev(self, s, p, e, pos, segments):
        return self.blocks[2](self.blocks[1](self.translators[0](s, e, prev=p), pos, segments), pos, segments)

    def _hidden_prev(self, x, segments):
        """L94: the recurrence carries (s, p), p = the state entering the previous loop boundary (e before any).
        Boundary i sees s = s_(i-1) and p = s_(i-2) (s_0 = e, s_(-1) := e); the coda T sees s_r and s_(r-1)."""
        pos = torch.arange(x.shape[1], device=x.device).expand_as(x)
        e = self.blocks[0](self.embed(x) * math.sqrt(self.c.d), pos, segments)
        s, p = e, e
        if self.training and torch.is_grad_enabled():
            n, k = self.train_steps if self.train_steps is not None else self.sample_steps(0)
        else:
            n, k = self.eval_mode.get('steps', self.mean_recurrence), 0
        dt = x.device.type
        amp = (torch.autocast(dt, dtype=torch.get_autocast_dtype(dt), cache_enabled=False)
               if torch.is_autocast_enabled(dt) else nullcontext())
        with torch.no_grad(), amp:
            for _ in range(n):
                s, p = self._recur_prev(s, p, e, pos, segments), s
        ckpt = self.f.get('full_backprop') and self.training and torch.is_grad_enabled() and self._checkpoint(k)
        for _ in range(k):
            s, p = (checkpoint(self._recur_prev, s, p, e, pos, segments, use_reentrant=False) if ckpt
                    else self._recur_prev(s, p, e, pos, segments)), s
        return self.blocks[3](self.translators[-1](s, e, prev=p), pos, segments)

    def hidden(self, x, path=None, *, skip=None, segments=None, **kwargs):
        if self.f.get('t_form') in PREV_FORMS:
            if skip is not None:
                raise ValueError('skip is not defined for the recurrent DOT')
            return self._hidden_prev(x, segments)
        if not self.use_delta:
            return super().hidden(x, path, skip=skip, segments=segments, **kwargs)
        if skip is not None:
            raise ValueError('skip is not defined for the recurrent DOT')
        pos = torch.arange(x.shape[1], device=x.device).expand_as(x)
        e = self.blocks[0](self.embed(x) * math.sqrt(self.c.d), pos, segments)
        s, d = e, torch.zeros_like(e)  # no previous module yet: delta 0
        if self.training and torch.is_grad_enabled():
            n, k = self.train_steps if self.train_steps is not None else self.sample_steps(0)
        else:
            n, k = self.eval_mode.get('steps', self.mean_recurrence), 0
        dt = x.device.type
        amp = (torch.autocast(dt, dtype=torch.get_autocast_dtype(dt), cache_enabled=False)
               if torch.is_autocast_enabled(dt) else nullcontext())
        with torch.no_grad(), amp:
            for _ in range(n):
                t = self._recur_delta(s, e, d, pos, segments)
                s, d = t, t - s
        ckpt = self.f.get('full_backprop') and self.training and torch.is_grad_enabled() and self._checkpoint(k)
        for _ in range(k):
            t = (checkpoint(self._recur_delta, s, e, d, pos, segments, use_reentrant=False) if ckpt
                 else self._recur_delta(s, e, d, pos, segments))
            s, d = t, t - s
        return self.translators[-1](s, e, delta=d)
