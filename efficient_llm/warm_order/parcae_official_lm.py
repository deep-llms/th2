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
    overridden (head size kept at the published 128, MHA; FFN 4d as published)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from parcae_lm.models.parcae.config import ParcaeConfig
    head = 128  # the published head size (768 / 6)
    if c.d % head:
        raise ValueError('width must be a multiple of the published head size 128')
    return ParcaeConfig.from_name(
        'parcae-small-140m', block_size=c.length, vocab_size=c.vocab, n_embd=c.d, num_attention_heads=c.d // head,
        num_key_value_heads=c.d // head, intermediate_size=4 * c.d, recurrent_embedding_dimension=c.d,
        recurrent_intermediation_embedding_dimension=4 * c.d, n_layers_in_prelude=f['prelude'],
        n_layers_in_recurrent_block=f['core'], n_layers_in_coda=f['coda'], mean_recurrence=f['mean_recurrence'],
        mean_backprop_depth=f['backprop'])


class ParcaeOfficialLM(_Base):
    def __init__(self, c, arm, spec):
        super().__init__(c, arm, spec)
        f = self.f
        cfg = parcae_config(c, f)  # also puts the vendored root on sys.path
        from parcae_lm.models.parcae.parcae import Parcae
        self.mean_recurrence, self.backprop = f['mean_recurrence'], f['backprop']
        self.parcae = Parcae(cfg)
        self._step, self._total = 0, 1
        self._opt = None
        # The authors draw the initial state h0 with torch.randn inside iterate_forward at every call, evaluation
        # included (two identical calls differ by up to ~0.08 in a logit). Keep their law (like-init: truncated normal,
        # std = init.get_std('embedding'), +-3 std) but draw it from a fixed CPU generator in every no-grad forward, so
        # evaluation is reproducible and CPU / device see the same h0 (as the Huginn wrapper does); training keeps the
        # authors' own draw. An instance attribute, so their file is unchanged.
        object.__setattr__(self.parcae, 'initialize_state', self._initial_state)

    def _initial_state(self, input_embeds):
        m = self.parcae
        if self.training and torch.is_grad_enabled():
            return type(m).initialize_state(m, input_embeds)
        if m.config.state_init != 'like-init':
            raise ValueError('the fixed evaluation draw is defined for like-init')
        shape = list(input_embeds.size())
        shape[-1] = m.config.recurrent_embedding_dimension
        std = m.config.init.get_std('embedding')
        x = torch.empty(shape, dtype=torch.float32)
        torch.nn.init.trunc_normal_(x, mean=0., std=std, a=-3 * std, b=3 * std, generator=torch.Generator().manual_seed(20261203))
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
        else:
            pair = torch.tensor([int(self.eval_mode.get('steps', self.mean_recurrence)), 0])
        h = m.iterate_forward(h, freqs_cis, None, pair)[0]
        h = self._pre_coda(h, e)
        off = m.config.n_layers_in_prelude + m.config.n_layers_in_recurrent_block
        for i, block in enumerate(m.transformer.coda):
            ve = m.value_embeds[str(off + i)](x) if str(off + i) in m.value_embeds else None
            h = block(h, freqs_cis, None, ve=ve)
        return m.transformer.ln_f(h)

    def _pre_coda(self, h, e):
        return self.parcae.transformer.C(h)  # Parcae: C h_T

    def readout_hidden(self, h):
        return h * self.parcae.config.init.logit_scale  # 1.0 under the released scaled-zero init

    def output_weight(self):
        return self.embed.weight[: self.c.vocab]  # tied; padding rows (if any) are never read

    def train_loss(self, x, path, step, total):
        return self.token_losses(x, path).mean()

    def eval_variants(self):
        r = sorted({1, 2, 3, 4, 6, 8, 16, 32, 2 * self.mean_recurrence} - {self.mean_recurrence})
        return [(f'r{v}', dict(steps=v)) for v in r]

    def optimizer(self, peak):
        sys.path.insert(0, str(ROOT)) if str(ROOT) not in sys.path else None
        from recpre_optim.muon_adamw import MuonAdamW, get_muon_param_groups
        o = OPTIM
        wd = compute_scaled_muon_wd(o['muon_wd'], self.c.d)
        groups = get_muon_param_groups(self.parcae.named_parameters(), adamw_lr=peak, adamw_betas=o['betas'],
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
        for i, block in enumerate(m.transformer.h):
            ve = m.value_embeds[str(i)](x) if str(i) in m.value_embeds else None
            h = block(h, freqs_cis, None, ve=ve)
        return m.transformer.ln_f(h)

    def eval_variants(self):
        return []

    def applications(self):
        return self.f['layers']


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

    def _initial_state(self, input_embeds):
        if 's0' in self.parts:
            return input_embeds  # DOT: s_0 = e
        return super()._initial_state(input_embeds)  # Parcae's like-init draw (fixed draw in evaluation)

    def _pre_coda(self, h, e):
        if 'tout' in self.parts:
            return self.parcae.transformer.t_out(h, e)
        return super()._pre_coda(h, e)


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
