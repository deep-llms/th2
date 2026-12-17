"""Parcae trained with the authors' own model code and optimizer (user, 3 Dec 2026: side by side with DOT).

Model: the authors' `Parcae` (efficient_llm/baselines/parcae_official/parcae_lm, vendored unmodified from GitHub
SandyResearch/parcae 4b86c2a, MIT), built from their released `parcae-small-140m` config with only the sizes changed:
width d, heads of the published size 128 (MHA, kv heads = heads), FFN 4d (published ratio), layers per section, vocab,
context, mean recurrence and backprop depth. Everything else is theirs: diagonal injection (decay, dt, B), readout map
C, prelude norm, pre-norm blocks with QK-norm and ReLU^2, gated value embeddings on alternating layers, scaled-zero init,
like-init state, per-sequence 'poisson-truncated-full' depth sampling.

Optimizer and schedule: the authors' MuonAdamW (vendored recpre/optim/muon_adamw.py) with their parameter grouping,
betas (0.8, 0.95), eps 1e-10, AdamW weight decay 0, Muon weight decay 0.2 scaled by (768 / d)^2 and decayed linearly to
0 over training, Muon momentum warmed 0.85 -> 0.95 over 300 steps, as in their train.py; LR trapezoid with no warm-up
and a linear cool-down to 0 over the last 50% (parcae-small yaml). The peak LR is our sweep variable (both groups).

What this wrapper adds: the shared CE of every arm (positions >= prefix, tied embedding, the model's logit scale) on
ln_f(coda(C h_T)), computed by calling the authors' modules in the order of `Parcae.forward` and stopping before
`lm_head`; the depth sampler seeded by our step; evaluation at a fixed depth r via their `num_steps_pair`.
"""
from pathlib import Path
import sys

import torch

from .full_methods import _Base

ROOT = Path(__file__).resolve().parents[1]/'baselines'/'parcae_official'

OPTIM = dict(betas=(.8, .95), eps=1e-10, weight_decay=0., muon_momentum=.95, muon_wd=.2, muon_ns_steps=5,
             momentum_warmup_start=.85, momentum_warmup_steps=300)


def compute_scaled_muon_wd(base, d_model, d_ref=768):
    """recpre/optim/__init__.py compute_scaled_muon_wd (nanochat-style 1/channels^2 scaling, reference 768), verbatim."""
    return base * (d_ref / d_model) ** 2


def parcae_config(c, f):
    """The released parcae-small-140m config, loaded through the authors' own Config.from_name, with only our sizes
    overridden (head size kept at the published 128, MHA; FFN 4d as published).

    L138 fairness ladder (user, 4 Dec): optional swaps of single recipe ingredients, each through the authors' own config
    fields: f['blocks'] = 'ours' uses DOT's block shapes (GQA, 12 query / 4 key-value heads of 64 at d768, SwiGLU FFN of
    width 2048 x d / 768) via their GatedMLP + SiLU; f['depth'] = 'per-batch' draws one depth per step for the whole batch
    (their 'per-batch' method, as our DOT and Huginn do) instead of one per sequence."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from parcae_lm.models.parcae.config import ParcaeConfig
    extra = {}
    if f.get('blocks', 'parcae') == 'ours':
        heads, kv, ff = c.d // 64, c.d // 192, 2048 * c.d // 768
        extra = dict(mlp_class_name='GatedMLP', nonlin_name='SiLU')
    elif f.get('blocks', 'parcae') == 'parcae':
        head = 128  # the published head size (768 / 6)
        if c.d % head:
            raise ValueError('width must be a multiple of the published head size 128')
        heads = kv = c.d // head
        ff = 4 * c.d
    else:
        raise ValueError(f"blocks {f['blocks']}")
    if f.get('depth', 'per-sequence') not in ('per-sequence', 'per-batch'):
        raise ValueError(f"depth {f['depth']}")
    if f.get('pln') and (f.get('depth') != 'per-batch' or f.get('depth_p1')):
        raise ValueError('pln (L250a) draws one depth per step: per-batch depth, no r = 1 tilt')
    if f.get('depth_p1') and f.get('depth') != 'per-batch':
        raise ValueError('depth_p1 (the r = 1-tilted sampler) is defined for per-batch depth')
    if f.get('depth_p1_warm') is not None and not (f.get('depth_p1') and 0 < float(f['depth_p1_warm']) <= 1):
        raise ValueError('depth_p1_warm (a fraction in (0, 1]) needs depth_p1')
    cfg = ParcaeConfig.from_name(
        'parcae-small-140m', block_size=c.length, vocab_size=c.vocab, n_embd=c.d, num_attention_heads=heads,
        num_key_value_heads=kv, intermediate_size=ff, recurrent_embedding_dimension=c.d,
        recurrent_intermediation_embedding_dimension=ff, n_layers_in_prelude=f['prelude'],
        n_layers_in_recurrent_block=f['core'], n_layers_in_coda=f['coda'], mean_recurrence=f['mean_recurrence'],
        mean_backprop_depth=f['backprop'], recurrent_iteration_method=f.get('depth', 'per-sequence'), **extra)
    rc = cfg.recurrent_block_config
    if rc is not cfg and rc.num_key_value_heads != kv:
        # their _create_recurrent_block_config always makes the core MHA (num_key_value_heads = heads); give the core the
        # same GQA as the prelude / coda (the value-embedding tables are built with the outer config's kv width)
        rc.num_key_value_heads = rc.n_query_groups = kv
    return cfg


class ParcaeOfficialLM(_Base):
    def __init__(self, c, arm, spec):
        super().__init__(c, arm, spec)
        f = self.f
        cfg = parcae_config(c, f)  # also puts the vendored root on sys.path
        from parcae_lm.models.parcae.parcae import Parcae
        self.mean_recurrence, self.backprop = f['mean_recurrence'], f['backprop']
        self.parcae = Parcae(cfg)
        if f.get('pln_full'):  # L250a: gradients through every sampled loop - their per-iteration activation checkpointing
            self.parcae.gradient_checkpointing = True  # (same values and gradients; one extra forward per loop)
        self._step, self._total = 0, 1
        self._opt = None
        if f.get('no_ve'):  # L138 (user, 4 Dec): does the value embedding help? No tables and no gates at all
            self.parcae.value_embeds = torch.nn.ModuleDict()
            for sec in ('prelude', 'core_block', 'coda'):
                for blk in self.parcae.transformer[sec]:
                    blk.attn.ve_gate = None
        # The authors draw the initial state h0 with torch.randn inside iterate_forward at every call, evaluation
        # included (two identical calls differ by up to ~0.08 in a logit). Keep their law (like-init: truncated normal,
        # std = init.get_std('embedding'), +-3 std) but draw it from a fixed CPU generator in every no-grad forward, so
        # evaluation is reproducible and CPU / device see the same h0 (as the Huginn wrapper does); training keeps the
        # authors' own draw. An instance attribute, so their file is unchanged.
        object.__setattr__(self.parcae, 'initialize_state', self._initial_state)
        # L201 (user, 10 Dec: compare T_out with the earlier ways of doing the same job, on the same base): the exit to the
        # coda on plain Parcae - 'identity' (C = I), 'skip' (C h + lambda e, a learned scalar long skip from the prelude
        # as modded-nanogpt's U-Net skips / DenseFormer, lambda = 1 at init), 'tout' (DOT's T_out in C's place),
        # 'tout_nonorm' (C's place: h + W' n(e), no output norm), 'tout_x0' (T_out reading the token embedding instead
        # of the prelude output). Built after the authors' model, inside transformer so their optimiser grouping sees them
        ex = f.get('exit')
        if ex is not None:
            if ex not in ('identity', 'skip', 'vskip', 'tout', 'tout_nonorm', 'tout_x0'):
                raise ValueError(f'exit {ex}')
            if ex in ('skip', 'vskip'):  # L210: vskip = a per-channel lambda (ones at init)
                self.parcae.transformer['exit_skip'] = _Scalar(1., cfg.n_embd if ex == 'vskip' else 1)
            else:  # C is unused: drop it (no parameter without a gradient in the optimiser)
                del self.parcae.transformer['C']
                if ex != 'identity':
                    self.parcae.transformer['exit_t'] = DotOut(cfg)

    def _initial_state(self, input_embeds):
        m = self.parcae
        if self.training and torch.is_grad_enabled():
            return type(m).initialize_state(m, input_embeds)
        if m.config.state_init != 'like-init':
            raise ValueError('the fixed evaluation draw is defined for like-init')
        shape = list(input_embeds.size())
        shape[-1] = m.config.recurrent_embedding_dimension
        std = m.config.init.get_std('embedding')
        # code review F6 (12 Dec): one (position, channel) draw shared by every row, independent of batch position and
        # padded length (before: the whole (B, T, D) tensor was filled, so a row's h0 depended on where it sat)
        from .full_methods import fixed_eval_state
        x = fixed_eval_state(tuple(shape), std, 20261203)
        return x.to(device=input_embeds.device, dtype=input_embeds.dtype)

    @property
    def embed(self):
        return self.parcae.transformer.wte

    def hidden(self, x, path=None, *, skip=None, segments=None):
        """Parcae.forward up to ln_f, unchanged (authors' modules in their order); depth: their per-sequence sampler in
        training, a fixed r (eval_mode 'steps', default mean_recurrence) in evaluation."""
        if segments is not None:
            raise NotImplementedError('single-document rows only')
        m = self.parcae
        freqs_cis = m.freqs_cis[:, : x.shape[1]]
        h = m.transformer.wte(x)
        if m.emb_scale != 1:
            h = h * m.emb_scale
        self._x0 = h  # L201: the token embedding, for exit = 'tout_x0'
        m._current_input_ids = x
        for i, block in enumerate(m.transformer.prelude):
            ve = m.value_embeds[str(i)](x) if str(i) in m.value_embeds else None
            h = block(h, freqs_cis, None, ve=ve)
        if m.config.prelude_norm:
            h = m.transformer.ln_prelude(h)
        e = h  # the injected input of every recurrence (Parcae.forward: input_embeds)
        if self.training and torch.is_grad_enabled():
            m.step = self._step  # their sampler seeds from model.step
            pair = None
            p1 = self.f.get('depth_p1')
            warm = self.f.get('depth_p1_warm')  # L173: loop warm-up - p1 falls linearly from 1 (every step at r = 1)
            if p1 and warm:                      # to depth_p1 over the first `warm` fraction of training, then stays
                frac = min(self._step / max(float(warm) * self._total, 1.), 1.)
                p1 = 1. - (1. - float(p1)) * frac
            if p1:  # L163: L158 (2a) ported - with probability p1 (seeded by the step) the step trains at r = 1 (n, k = 0, 1)
                g = torch.Generator().manual_seed(271828 + int(self._step))
                if float(torch.rand(1, generator=g)) < float(p1):
                    pair = torch.tensor([0, 1])
            if self.f.get('pln'):  # L250a (Part II's truncation test): Huginn's Poisson-log-normal depth, the same draw
                from .full_methods import HuginnLM  # (generator 514229 + step) as DOT; last `backprop` loops with gradient
                n, k = HuginnLM.sample_steps(self, int(self._step))
                pair = torch.tensor([0, n + k] if self.f.get('pln_full') else [n, k])
        else:
            pair = torch.tensor([int(self.eval_mode.get('steps', self.mean_recurrence)), 0])
        depth = self._depth_override(x.shape[0]) if pair is None else None  # L141 warm-up copies: own depth law
        h = m.iterate_forward(h, freqs_cis, None, pair, **(depth or {}))[0]
        h = self._pre_coda(h, e)
        off = m.config.n_layers_in_prelude + m.config.n_layers_in_recurrent_block
        for i, block in enumerate(m.transformer.coda):
            ve = m.value_embeds[str(off + i)](x) if str(off + i) in m.value_embeds else None
            h = block(h, freqs_cis, None, ve=ve)
        return m.transformer.ln_f(h)

    def _depth_override(self, batch):
        return None  # the authors' per-sequence sampler

    def _pre_coda(self, h, e):
        ex = self.f.get('exit')
        t = self.parcae.transformer
        if ex is None:
            return t.C(h)  # Parcae: C h_T
        if ex == 'identity':
            return h
        if ex in ('skip', 'vskip'):
            return t.C(h) + t['exit_skip'].w.to(h.dtype) * e
        if ex == 'tout_nonorm':
            return h + t['exit_t'].W(t['exit_t'].norm_e(e))
        return t['exit_t'](h, self._x0 if ex == 'tout_x0' else e)

    def readout_hidden(self, h):
        return h * self.parcae.config.init.logit_scale  # 1.0 under the released scaled-zero init

    def output_weight(self):
        return self.embed.weight[: self.c.vocab]  # tied; padding rows (if any) are never read

    def train_loss(self, x, path, step, total):
        return self.token_losses(x, path).mean()

    def eval_variants(self):
        r = sorted({1, 2, 3, 4, 6, 8, 16, 32, 2 * self.mean_recurrence} - {self.mean_recurrence})
        return [(f'r{v}', dict(steps=v)) for v in r]

    def optimizer(self, peak, named=None):
        if self.f.get('optim') == 'adamw':  # L138: DOT's optimizer (AdamW 0.9 / 0.95, eps 1e-8, no weight decay) on all
            self._opt = torch.optim.AdamW(self.parcae.parameters(), lr=peak, betas=(.9, .95), eps=1e-8, weight_decay=0.)
            for g in self._opt.param_groups:
                g['kind'] = 'adamw'
            return self._opt
        sys.path.insert(0, str(ROOT)) if str(ROOT) not in sys.path else None
        from recpre_optim.muon_adamw import MuonAdamW, get_muon_param_groups
        o = OPTIM
        wd = compute_scaled_muon_wd(o['muon_wd'], self.c.d)
        groups = get_muon_param_groups(self.parcae.named_parameters() if named is None else named, adamw_lr=peak, adamw_betas=o['betas'],
                                       adamw_eps=o['eps'], adamw_wd=o['weight_decay'], muon_lr=peak,
                                       muon_momentum=o['muon_momentum'], muon_wd=wd, muon_ns_steps=o['muon_ns_steps'])
        model = self

        class Scheduled(MuonAdamW):
            @torch.no_grad()
            def step(self):  # train.py: Muon wd decays linearly to 0; Muon momentum warms 0.85 -> 0.95 over 300 steps
                t, total = model._step, max(model._total, 1)
                frac = min(t / o['momentum_warmup_steps'], 1.)
                for g in self.param_groups:
                    if g['kind'] == 'muon':
                        g['weight_decay'] = max(0., wd * (1 - t / total))
                        g['momentum'] = o['momentum_warmup_start'] + frac * (o['muon_momentum'] - o['momentum_warmup_start'])
                super().step()

        self._opt = Scheduled(groups)
        return self._opt

    def lr(self, step, total, peak):
        """parcae-small yaml: trapezoid, warm-up 0, cool-down 50% linear to min_lr 0 (train.py get_lr)."""
        self._step, self._total = step, total
        cool = total // 2
        if step >= total - cool:
            return max(peak * (total - step) / cool, 0.)
        return peak

    def applications(self):
        f = self.f
        return f['prelude'] + f['core'] * self.mean_recurrence + f['coda']


def gpt_config(c, f):
    """The authors' Transformer baseline config (released gpt-small-140m: same blocks, value embeddings, init and recipe as
    Parcae, no loop), loaded through their Config.from_name, with only our sizes and its layer count overridden."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from parcae_lm.models.gpt.config import GPTConfig
    head = 128
    if c.d % head:
        raise ValueError('width must be a multiple of the published head size 128')
    # Their GPT always builds the fused LinearCrossEntropyLoss head, which asserts a padded vocabulary that is a multiple of
    # 4096 (theirs is 32768); ours (50304) is padded to 53248 for it. The padding rows are never read: the shared CE uses
    # the first `vocab` rows of the tied embedding, as an unpadded vocabulary would.
    return GPTConfig.from_name(
        'gpt-small-140m', block_size=c.length, vocab_size=c.vocab, padding_multiple=4096, n_embd=c.d,
        num_attention_heads=c.d // head, num_key_value_heads=c.d // head, intermediate_size=4 * c.d, n_layer=f['layers'])


class ParcaeGPTOfficialLM(ParcaeOfficialLM):
    """The dense Transformer Parcae is compared with in its paper (their GPT class, gpt-small-140m config), trained with the
    same optimizer and schedule as ParcaeOfficialLM (their gpt-small-140m yaml equals the Parcae yaml in every optimizer and
    schedule field). The hidden state is GPT.forward up to ln_f, unchanged."""

    def __init__(self, c, arm, spec):
        _Base.__init__(self, c, arm, spec)
        cfg = gpt_config(c, self.f)
        from parcae_lm.models.gpt.gpt import GPT
        self.mean_recurrence = self.backprop = None
        self.parcae = GPT(cfg)
        self._step, self._total = 0, 1
        self._opt = None
        if self.f.get('no_ve'):  # L150 (user, 5 Dec): GPT8 without value embeddings (no tables, no gates), as L138's no_ve
            self.parcae.value_embeds = torch.nn.ModuleDict()
            for blk in self.parcae.transformer.h:
                blk.attn.ve_gate = None
        if self.f.get('gpt_tout'):
            # L182 (L180: the never-looping DOT-in-Parcae (1, 6, 1) beats GPT8 by 0.022 at r = 1 - is it T_out?): DOT's T_out
            # on the plain dense baseline - before the last layer h = norm_out(h + W' norm_e(e)), e = the output of layer 1;
            # W' initialised as DotOut's (Parcae's init table, key C); inside transformer so the authors' grouping sees it
            t = DotInjection(cfg)
            cfg.init.fn('C', 1)(t.W.weight)
            self.parcae.transformer['t_out'] = t
        if self.f.get('gpt_skips'):
            # L182: the closest dense prior - modded-nanogpt's residual mixing: every block input is lam_i x + lam0_i x0 (x0 =
            # the first block's input; lam = 1, lam0 = 0 at init) and U-Net skips (layer L/2 + j adds w_j times the output of
            # layer L/2 - 1 - j; w = 1 at init); scalars, so AdamW in the authors' grouping
            if self.f['layers'] % 2:
                raise ValueError('gpt_skips (U-Net pairs) needs an even layer count')
            self.parcae.transformer['resid_mix'] = ResidMix(self.f['layers'])

    def hidden(self, x, path=None, *, skip=None, segments=None):
        if segments is not None:
            raise NotImplementedError('single-document rows only')
        m = self.parcae
        if m.config.use_abacus or m.config.randomize_positions_from is not None:
            raise ValueError('not the released configuration')
        freqs_cis = m.freqs_cis[:, : x.shape[1]]
        h = m.transformer.wte(x)
        if m.emb_scale != 1:
            h = h * m.emb_scale
        t_out = m.transformer['t_out'] if 't_out' in m.transformer else None
        mix = m.transformer['resid_mix'] if 'resid_mix' in m.transformer else None
        n = len(m.transformer.h)
        x0, e, skips = h, None, []
        for i, block in enumerate(m.transformer.h):
            if mix is not None:
                if i >= n // 2:
                    h = h + mix.skip_w[i - n // 2] * skips.pop()
                h = mix.lam[i] * h + mix.lam0[i] * x0
            if t_out is not None and i == n - 1:
                h = t_out(h, e)
            ve = m.value_embeds[str(i)](x) if str(i) in m.value_embeds else None
            h = block(h, freqs_cis, None, ve=ve)
            if i == 0:
                e = h
            if mix is not None and i < n // 2:
                skips.append(h)
        return m.transformer.ln_f(h)

    def eval_variants(self):
        return []

    def applications(self):
        return self.f['layers']


class _Scalar(torch.nn.Module):
    """One learned scalar (a 1-element vector: AdamW in the authors' grouping)."""

    def __init__(self, value, n=1):
        super().__init__()
        self.w = torch.nn.Parameter(torch.full((int(n),), float(value)))


class ResidMix(torch.nn.Module):
    """modded-nanogpt's residual scalars for an L-layer stack: lam / lam0 (x0 mixing per block) and U-Net skip weights."""

    def __init__(self, layers):
        super().__init__()
        self.lam = torch.nn.Parameter(torch.ones(layers))
        self.lam0 = torch.nn.Parameter(torch.zeros(layers))
        self.skip_w = torch.nn.Parameter(torch.ones(layers - layers // 2))


class CosStateGate(torch.nn.Module):
    """DOT's L122 V3 / L131 cos gate (wesgc): g = 2 sigmoid(alpha (1 - cos(s, u)) + beta), one scalar per token, alpha =
    beta = 0 at init (g = 1)."""

    def __init__(self):
        super().__init__()
        self.gate_ab = torch.nn.Parameter(torch.zeros(2))

    def forward(self, s, u):
        cos = torch.nn.functional.cosine_similarity(s.float(), u.float(), dim=-1, eps=1e-6)
        alpha, beta = self.gate_ab.float()
        return (2 * torch.sigmoid(alpha * (1 - cos) + beta)).unsqueeze(-1).to(s.dtype)


def _make_gate(kind, d):
    if kind is None:
        return None
    if kind == 'lowrank':
        return LowRankStateGate(d)
    if kind == 'cos':
        return CosStateGate()
    raise ValueError(f'gate {kind}')


class DotInjection(torch.nn.Module):
    """DOT's loop translator (we form) in Parcae's adapter slot: u = norm_out(h + W norm_e(e)), replacing Parcae's
    decay * h + dt * B e. W is initialised as Parcae initialises B (identity), so the combination rule is the only change.
    L136: with a state gate (DOT's L131 wesgl / wesgc), u = norm_out(h + g(h) * W norm_e(e))."""

    def __init__(self, cfg, gate=None):
        super().__init__()
        d = cfg.n_embd
        self.W = torch.nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.W.weight.copy_(torch.eye(d))
        self.norm_e = cfg.Norm(d, eps=cfg.norm_eps)
        self.norm_out = cfg.Norm(d, eps=cfg.norm_eps)
        self.gate_kind = gate
        self.gate = _make_gate(gate, d)

    def forward(self, x, e):
        u = self.W(self.norm_e(e))
        if self.gate is not None:
            u = (self.gate(x) if self.gate_kind == 'lowrank' else self.gate(x, u)) * u
        return self.norm_out(x + u)


class DotOut(DotInjection):
    """DOT's T_out in Parcae's C slot: h = norm_out(h_T + W norm_e(e)) re-injects the prelude output before the coda,
    replacing Parcae's C h_T. W is initialised as Parcae initialises C (normal, the init table's std). Gated as the loop
    translator when a state gate is set (DOT's L131 gates both translators)."""

    def __init__(self, cfg, gate=None):
        super().__init__(cfg, gate)
        cfg.init.fn('C', cfg.n_layers_in_prelude)(self.W.weight)


class XAttnOut(torch.nn.Module):
    """L178 (user, 8 Dec: "try something different / a breakthrough"): an attention T_out. After DOT's linear T_out, the
    coda input also reads the prelude output e through one causal cross-attention - queries from the state, keys and
    values from e (token mixing between the two depths, which the per-token linear T cannot do), no RoPE (the causal
    mask orders it), o zero-initialised so the model starts exactly as DOT. 4 d^2 parameters, one attention per forward."""

    def __init__(self, cfg, head_dim=128):
        super().__init__()
        d = cfg.n_embd
        if d % head_dim:
            raise ValueError('width must be a multiple of the head size')
        self.heads, self.hd = d // head_dim, head_dim
        self.norm_q = cfg.Norm(d, eps=cfg.norm_eps)
        self.norm_kv = cfg.Norm(d, eps=cfg.norm_eps)
        self.q, self.k, self.v, self.o = (torch.nn.Linear(d, d, bias=False) for _ in range(4))
        with torch.no_grad():
            for lin in (self.q, self.k, self.v):
                lin.weight.normal_(0., .02)
            self.o.weight.zero_()

    def forward(self, h, e):
        b, t, d = h.shape
        split = lambda z: z.view(b, t, self.heads, self.hd).transpose(1, 2)
        q, kv = self.norm_q(h), self.norm_kv(e)
        a = torch.nn.functional.scaled_dot_product_attention(split(self.q(q)), split(self.k(kv)), split(self.v(kv)),
                                                             is_causal=True)
        return h + self.o(a.transpose(1, 2).reshape(b, t, d))


class ParcaeDotLM(ParcaeOfficialLM):
    """L134 (user, 3 Dec: can DOT beat Parcae with its current differences, in Parcae's own setup?). The authors' Parcae
    model, optimizer (MuonAdamW), schedule, depth sampler and truncation, with exactly DOT's three differences:
      1. loop combination: norm_out(h + W norm_e(e)) instead of decay * h + dt * B e (DotInjection, adapter slot);
      2. before the coda: norm_out(h_T + W' norm_e(e)) (DOT's T_out) instead of C h_T (DotOut; C is removed);
      3. initial state h_0 = e (DOT) instead of Parcae's random like-init draw.
    Only modules are swapped on the instance; the vendored files are unchanged."""

    PARTS = ('combine', 'tout', 's0')

    def __init__(self, c, arm, spec):
        super().__init__(c, arm, spec)
        # L135 (user, 3 Dec): single-difference ablations swap in only some of DOT's three differences
        self.parts = tuple(self.f.get('dot_parts', self.PARTS))
        if not self.parts or set(self.parts) - set(self.PARTS):
            raise ValueError(f'dot_parts must be a non-empty subset of {self.PARTS}')
        m = self.parcae
        cfg = m.config
        gate = self.f.get('gate')  # L136: DOT's state gate on both translators (requires both of them)
        if gate is not None and not {'combine', 'tout'} <= set(self.parts):
            raise ValueError('the state gate is defined for the full DOT translators')
        if 'combine' in self.parts:
            m.transformer['adapter'] = DotInjection(cfg, gate)
        if 'tout' in self.parts:
            del m.transformer['C']
            m.transformer['t_out'] = DotOut(cfg, gate)  # inside the model, so the authors' param grouping sees it
        if self.f.get('tout_xattn'):  # L178: attention T_out after the linear one
            if 'tout' not in self.parts:
                raise ValueError('tout_xattn needs the linear T_out')
            m.transformer['t_xattn'] = XAttnOut(cfg)
        rot = self.f.get('rot')  # L139 (user, 4 Dec): per-loop orthogonal transforms of the core weights
        if rot is not None:
            from .loop_rotation import LoopRotation
            m.transformer['loop_rot'] = LoopRotation(cfg.recurrent_block_config, len(m.transformer.core_block), rot)
        # L140 (user, 4 Dec: "DOT looped + DOT dynamic order in the core"): the core blocks run in a loop-dependent order
        # (reorder: 'cyc' = shift by r, 'rev' = reversed on odd loops, 'rand' = fixed random permutations cycled over 8),
        # with an optional DOT translator between consecutive core blocks (tmid: 'shared' = one T for every boundary,
        # 'pos' = one per boundary). T_mid(s, e) = norm_out(s + W norm_e(e)) with W = 0 at init (a normalising boundary that
        # learns how much prelude output to re-inject). Loop 0 keeps the authors' order.
        self.reorder, self.tmid = self.f.get('reorder'), self.f.get('tmid')
        if self.reorder not in (None, 'cyc', 'rev', 'rand') or self.tmid not in (None, 'shared', 'pos', 'all'):
            raise ValueError('reorder in cyc / rev / rand; tmid in shared / pos / all')
        if self.tmid == 'all':
            # user (4 Dec): "one single T": the loop translator itself (identity-initialised W) is also the translator
            # between core blocks and before the coda (one module, one set of parameters)
            if set(self.parts) != set(self.PARTS) or gate is not None:
                raise ValueError("tmid 'all' is defined for the full ungated DOT translators")
            m.transformer['t_out'] = m.transformer['adapter']
            m.transformer['t_mid'] = torch.nn.ModuleList([m.transformer['adapter']])
        elif self.tmid is not None:
            n_mid = 1 if self.tmid == 'shared' else len(m.transformer.core_block) - 1
            mids = torch.nn.ModuleList(DotInjection(cfg) for _ in range(n_mid))
            with torch.no_grad():
                for t in mids:
                    t.W.weight.zero_()
            m.transformer['t_mid'] = mids
        # L141 (user, 4 Dec): a learned loop-position vector p_k (zero init) added to the loop translator's output at
        # loop r (main model: p_(r mod K)). Warm-up copies (ParcaeDotWarmLM) set fixed_order / pos_slot / pos_mode: copy
        # k runs order pi_k at every loop and adds p_k at every loop ('every') or only at loop k ('at_k').
        self.fixed_order = self.pos_slot = self.pos_mode = None
        if self.f.get('loop_pos'):
            m.transformer['loop_pos'] = LoopPosition(int(self.f['loop_pos']), cfg.n_embd)
        if rot is not None or self.reorder is not None or self.tmid is not None or self.f.get('loop_pos') \
                or self.f.get('warm'):
            object.__setattr__(m, 'update_recurrent_state', self._rot_update)

    def _warm_roles(self):
        return self.fixed_order, self.pos_slot  # (None, None) for the main model

    def core_order(self, r):
        fixed, _ = self._warm_roles()
        ow = self.f.get('order_warm')
        if fixed is None and ow and self.training and torch.is_grad_enabled() and self._step < int(ow['steps']):
            # L141 (user, 4 Dec: "early DOT trained with random layer orders lost nothing"): an order-robust warm-up of
            # ONE model: random core order per training step ('step': one order for every loop of the step; 'loop': one
            # per loop index), then the loop-dependent order. Evaluation always uses the loop-dependent order.
            n = len(self.parcae.transformer.core_block)
            g = torch.Generator().manual_seed(20261205 + 1_000_003 * int(self._step) + (7_919 * r if ow['mode'] == 'loop' else 0))
            return torch.randperm(n, generator=g).tolist()
        return self._order_for(r if fixed is None else fixed)

    def _order_for(self, r):
        n = len(self.parcae.transformer.core_block)
        if self.reorder is None or r == 0:
            return list(range(n))
        if self.reorder == 'cyc':
            return [(j + r) % n for j in range(n)]
        if self.reorder == 'rev':
            return list(range(n))[::-1] if r % 2 else list(range(n))
        g = torch.Generator().manual_seed(20261204 + ((r - 1) % 8) + 1)
        while True:  # 'rand': a fixed non-identity permutation per loop index (cycled over 8)
            p = torch.randperm(n, generator=g).tolist()
            if p != list(range(n)):
                return p

    def _rot_update(self, x, input_embeds, freqs_cis, mask, step, total_steps, **kwargs):
        """Parcae.core_block_forward with loop r's transformed weights. The loop index of a sequence is the number of
        updates it has received: the global step in the no-grad phase (every active sequence started together), and
        n_i + j in the gradient phase (the authors' per-sequence sampler runs the gradient steps after the longest
        no-grad prefix of the batch). Sequences with different indices run as separate sub-batches."""
        m = self.parcae
        if kwargs.get('past_key_values') is not None:
            raise NotImplementedError('no KV cache with loop rotations')
        t, ids, nps = int(step), m._current_input_ids, m._current_n_per_sample
        fixed, _ = self._warm_roles()
        if 'loop_rot' not in m.transformer and 'loop_pos' not in m.transformer and (self.reorder is None or fixed is not None):
            # nothing depends on the loop index (T_mid only, or a warm-up copy with one fixed order and no position)
            return self._rot_core(x, input_embeds, ids, freqs_cis, mask, 0)
        if nps is None or t < int(nps.max()):
            return self._rot_core(x, input_embeds, ids, freqs_cis, mask, t)
        idx = nps.to(x.device) + (t - int(nps.max()))
        vals = sorted(set(idx.tolist()))
        if len(vals) == 1:
            return self._rot_core(x, input_embeds, ids, freqs_cis, mask, vals[0])
        out = torch.zeros_like(x)
        for v in vals:
            sel = (idx == v).nonzero().squeeze(1)
            y = self._rot_core(x.index_select(0, sel), input_embeds.index_select(0, sel), ids.index_select(0, sel),
                               freqs_cis, mask, v)
            out = out.index_copy(0, sel, y)
        return out

    def _rot_core(self, x, e, ids, freqs_cis, mask, r):
        from torch.func import functional_call
        m = self.parcae
        x = m.transformer.adapter(x, e)
        if 'loop_pos' in m.transformer:
            vec = m.transformer.loop_pos.vec
            _, slot = self._warm_roles()
            if slot is None:
                x = x + vec[r % vec.shape[0]].to(x.dtype)
            elif self.pos_mode == 'every' or (self.pos_mode == 'at_k' and r == slot):
                x = x + vec[slot].to(x.dtype)
        off = m.config.n_layers_in_prelude
        mids = m.transformer['t_mid'] if 't_mid' in m.transformer else None
        for pos, j in enumerate(self.core_order(r)):  # block j keeps its own value-embedding table and gate
            if pos and mids is not None:
                x = mids[0 if len(mids) == 1 else pos - 1](x, e)
            block = m.transformer.core_block[j]
            k = str(off + j)
            ve = m.value_embeds[k](ids) if k in m.value_embeds else None
            o = m.transformer.loop_rot.overrides(block, r, j) if 'loop_rot' in m.transformer else {}
            x = functional_call(block, o, (x, freqs_cis, mask), dict(ve=ve)) if o else block(x, freqs_cis, mask, ve=ve)
        return x

    def _initial_state(self, input_embeds):
        if 's0' in self.parts:
            return input_embeds  # DOT: s_0 = e
        return super()._initial_state(input_embeds)  # Parcae's like-init draw (fixed draw in evaluation)

    def _pre_coda(self, h, e):
        if 'tout' in self.parts:
            h = self.parcae.transformer.t_out(h, e)
            if 't_xattn' in self.parcae.transformer:
                h = self.parcae.transformer.t_xattn(h, e)
            return h
        return super()._pre_coda(h, e)


class LoopPosition(torch.nn.Module):
    """K learned loop-position vectors (zero init), stored 3-D so the authors' grouping sends them to AdamW."""

    def __init__(self, k, d):
        super().__init__()
        self.vec = torch.nn.Parameter(torch.zeros(k, 1, d))


class LowRankStateGate(torch.nn.Module):
    """DOT's L122 V5 / L131 state gate (wesgl): g(s) = 2 sigmoid(B A rmsnorm(s)) per channel, rank 64, A ~ N(0, .02),
    B = 0 so g = 1 at init (the gated model starts as the ungated one)."""

    def __init__(self, d, rank=64):
        super().__init__()
        self.gate_A = torch.nn.Parameter(torch.randn(rank, d) * .02)
        self.gate_B = torch.nn.Parameter(torch.zeros(d, rank))

    def forward(self, s):
        sf = s.float()
        ns = sf * torch.rsqrt(sf.pow(2).mean(-1, keepdim=True) + 1e-6)
        return (2 * torch.sigmoid((ns @ self.gate_A.float().t()) @ self.gate_B.float().t())).to(s.dtype)


class GatedDiagonalInjection(torch.nn.Module):
    """Parcae's DiagonalInjection with the state gate on its input term: decay * h + g(h) * dt * B e. The authors' module
    is kept as `inner` (same A_log / dt_bias / B parameters, init and optimizer grouping); only the gate is added."""

    def __init__(self, inner, d):
        super().__init__()
        self.inner = inner
        self.gate = LowRankStateGate(d)

    def forward(self, x_t, e):
        a = self.inner
        dt = torch.nn.functional.softplus(a.dt_bias)
        decay = torch.exp(-dt * torch.exp(a.A_log))
        return x_t * decay + self.gate(x_t) * (dt * (e @ a.B.T))


class ParcaeGateLM(ParcaeOfficialLM):
    """L134 (user, 3 Dec: the state gate is the only new piece; test it where it matters): the authors' Parcae and recipe
    with DOT's low-rank state gate (which passed at d1536 in L131) on the injection term of Parcae's update."""

    def __init__(self, c, arm, spec):
        super().__init__(c, arm, spec)
        m = self.parcae
        m.transformer['adapter'] = GatedDiagonalInjection(m.transformer['adapter'], m.config.n_embd)


class _OptProxy:
    """The trainer keeps one optimizer object; the warm-up model swaps the optimizer it points to at the merge."""

    def __init__(self, inner):
        self.inner = inner

    @property
    def param_groups(self):
        return self.inner.param_groups

    def zero_grad(self, set_to_none=True):
        self.inner.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.inner.step()

    def state_dict(self):
        return self.inner.state_dict()


class ParcaeDotWarmLM(ParcaeDotLM):
    """L141 (user, 4 Dec: "warm up, then merge"): K identical copies of DOT-in-Parcae from one init; copy k runs the core
    in order pi_k (the order the merged model will use at loop k) at every loop, with random depth, on the same batches,
    for `steps` optimizer steps. Then the K copies are merged by averaging every parameter and the optimizer state
    (loop-position vector k is taken from copy k), and the merged model trains on with the loop-dependent order (loop r
    -> pi_(r mod K)) and random depth as usual. Options (f['warm']): k, steps, pos (None / 'every' / 'at_k': copy k adds
    p_k at every loop or only at loop k), bias (copy k draws half of its depths as k + 1 + Poisson(1), the last copy as
    exactly K), full_bp (gradients through every loop during the warm-up), same_order (control: every copy runs pi_0 and
    the merged model keeps the authors' order). Copy 0 is this module; the others live in warm_copies."""

    def __init__(self, c, arm, spec):
        super().__init__(c, arm, spec)
        w = self.f['warm']
        self.n_copies, self.warm_steps = int(w['k']), int(w['steps'])
        self.same_order, self.bias, self.full_bp = bool(w.get('same_order')), bool(w.get('bias')), bool(w.get('full_bp'))
        if w.get('pos') not in (None, 'every', 'at_k') or (w.get('pos') and int(self.f.get('loop_pos') or 0) != self.n_copies):
            raise ValueError('warm pos needs loop_pos = k')
        if (self.reorder is None) != self.same_order or (self.reorder not in (None, 'cyc')):
            raise ValueError("warm-up copies represent the 'cyc' orders (or same_order with no reorder)")
        copies = []
        for _ in range(self.n_copies - 1):
            cp = ParcaeDotLM(c, arm, spec)
            cp.parcae.load_state_dict(self.parcae.state_dict())  # identical init
            copies.append(cp)
        self.warm_copies = torch.nn.ModuleList(copies)
        for k, cp in enumerate([self] + copies):
            cp.fixed_order, cp.pos_slot, cp.pos_mode = (0 if self.same_order else k), k, w.get('pos')
            cp.warm_bias, cp.warm_full_bp, cp.warm_k = self.bias, self.full_bp, self.n_copies
            if cp is not self:
                object.__setattr__(cp, '_depth_override', ParcaeDotWarmLM._copy_depths.__get__(cp))
        self.register_buffer('warm_merged', torch.zeros((), dtype=torch.long))
        # user (4 Dec): keep the warm-up set so later runs can merge it differently. Copies 1..K-1 stop changing at the
        # merge (the new optimizer holds only copy 0); copy 0's pre-merge weights are kept here (saved with the model).
        snap = torch.nn.Module()
        for n, p in self.parcae.named_parameters():
            snap.register_buffer(n.replace('.', '__'), torch.zeros_like(p))
        self.warm_snapshot0 = snap
        self._proxy = None

    def _warm_roles(self):
        return (None, None) if int(self.warm_merged) else (self.fixed_order, self.pos_slot)

    def _depth_override(self, batch):
        return None if int(self.warm_merged) else ParcaeDotWarmLM._copy_depths(self, batch)

    @staticmethod
    def _copy_depths(cp, batch):
        """Per-sequence depth of warm-up copy cp: the authors' law (Poisson(mean) clamped at 1) or, with bias, half the
        sequences at k + 1 + Poisson(1) (the last copy: exactly K); truncated to the last `backprop` loops unless
        full_bp. Deterministic in (copy, step)."""
        if not (cp.warm_bias or cp.warm_full_bp):
            return None
        g = torch.Generator().manual_seed(1_000_003 * (cp.pos_slot + 1) + 7_919 * cp._step + 20261204)
        mu = float(cp.mean_recurrence)
        total = torch.clamp(torch.poisson(torch.full((batch,), mu), generator=g), min=1).long()
        if cp.warm_bias:
            k = cp.pos_slot
            pick = torch.rand(batch, generator=g) < .5
            biased = (torch.full((batch,), cp.warm_k).long() if k == cp.warm_k - 1 else
                      k + 1 + torch.poisson(torch.ones(batch), generator=g).long())
            total = torch.where(pick, biased, total)
        s = total if cp.warm_full_bp else torch.clamp(total, max=int(cp.backprop))
        return dict(n_per_sample=total - s, k_per_sample=s)

    def _all(self):
        return [self] + list(self.warm_copies)

    def train_loss(self, x, path, step, total):
        if not int(self.warm_merged) and step >= self.warm_steps:
            self._merge()
        if int(self.warm_merged):
            return super().train_loss(x, path, step, total)
        # Independent parameters: each copy gets its own gradient (scaled 1/K, the mean loss). The other copies are
        # backpropagated here one at a time (only one copy's activations are alive at once); the returned tensor has the
        # mean loss as its value and copy 0's graph for the trainer's backward.
        k = len(self._all())
        others = []
        for cp in self.warm_copies:
            cp._step, cp._total = self._step, self._total
            loss = ParcaeDotLM.train_loss(cp, x, path, step, total)
            if torch.is_grad_enabled() and loss.requires_grad:
                (loss / k).backward()
            others.append(loss.detach())
        own = ParcaeDotLM.train_loss(self, x, path, step, total)
        return own / k + torch.stack(others).sum() / k

    def optimizer(self, peak):
        self._peak = peak
        if int(self.warm_merged):
            self._proxy = _OptProxy(super().optimizer(peak))
            return self._proxy
        from itertools import chain
        named = chain(*[cp.parcae.named_parameters(prefix=f'copy{k}') for k, cp in enumerate(self._all())])
        self._proxy = _OptProxy(super().optimizer(peak, named=named))
        return self._proxy

    @torch.no_grad()
    def _merge(self):
        copies = self._all()
        named = [dict(cp.parcae.named_parameters()) for cp in copies]
        for n, p in named[0].items():
            getattr(self.warm_snapshot0, n.replace('.', '__')).copy_(p)
        for n, p in named[0].items():
            if n == 'transformer.loop_pos.vec':
                for k in range(1, len(copies)):
                    p[k].copy_(named[k][n][k])  # p_k comes from the copy that learned it
            else:
                p.copy_(torch.stack([nk[n] for nk in named]).mean(0))
        old = self._proxy.inner if self._proxy is not None else None
        new = ParcaeOfficialLM.optimizer(self, self._peak)
        if old is not None:
            self._merge_state(old, new, named)
            self._proxy.inner = new
        self.warm_merged.fill_(1)

    @staticmethod
    def _merge_state(old, new, named):
        name_of = {id(p): n for n, p in named[0].items()}
        for g in new.param_groups:
            if g['kind'] == 'adamw':
                for p in g['params']:
                    olds = [old.state.get(nk[name_of[id(p)]]) for nk in named]
                    if all(s and 'm' in s for s in olds):
                        new.state[p] = dict(step=olds[0]['step'], m=torch.stack([s['m'] for s in olds]).mean(0),
                                            v=torch.stack([s['v'] for s in olds]).mean(0))
            else:  # Muon: one stacked state per shape group; average each parameter's slice over the copies
                og = next((o for o in old.param_groups if o['kind'] == 'muon' and o['params'][0].shape == g['params'][0].shape), None)
                if og is None or 'm' not in old.state[og['params'][0]]:
                    continue
                pos = {id(p): i for i, p in enumerate(og['params'])}
                so = old.state[og['params'][0]]
                idx = [[pos[id(nk[name_of[id(p)]])] for nk in named] for p in g['params']]
                new.state[g['params'][0]] = dict(m=torch.stack([so['m'][i].mean(0) for i in idx]),
                                                 v=torch.stack([so['v'][i].mean(0) for i in idx]))
