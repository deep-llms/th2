"""Huginn trained with the authors' own model code (user, 2 Dec 2026).

The model is the authors' `RavenForCausalLM` (efficient_llm/baselines/huginn_official, vendored unmodified from HF
tomg-group-umd/huginn-0125 rev bb6621b6). Only the `RavenConfig` sizes are ours (width, heads, layers per section, vocab,
context, mean recurrence, backprop depth). Attention is the published multi-head attention (the official code has no
GQA: kv heads = q heads).

What this wrapper adds, and why it is outside the authors' model file:
  - Training recipe from the authors' training code (GitHub seal-rg/recurrent-pretraining 1ea7220e), already in our
    verified port (HuginnLM): the lockstep per-step depth sampler, truncated backprop (n frozen + k gradient iterations,
    passed to the authors' `iterate_forward` as num_steps), ELLISAdam and the trapezoid LR schedule.
  - The shared loss of every arm in this study: next-token CE on positions >= prefix (chunked), on the authors' final
    hidden state ln_f(coda(...)) and the tied embedding. The authors' `forward` also computes full-vocabulary logits;
    we call their modules in the same order as `RavenForCausalLM.forward` and stop before `lm_head`, so every method
    pays the same readout cost.
  - The initial state s0 is drawn with the authors' law (truncated normal, std init_values['std'], times embed_scale)
    from our generators and passed as `input_states`, so evaluation is reproducible (a fixed CPU generator) and training
    uses the device generator, as in the port.
  - The no-grad iterations run with the autocast weight cache disabled (as in the port): a weight cast first made under
    no_grad would otherwise cut the gradient of the later iterations (paper appendix A.2 caveat).
"""
from contextlib import nullcontext

import torch

from .full_methods import HuginnLM, _Base


class HuginnOfficialLM(_Base):
    """r-mean recurrence with the authors' modules: e = prelude(sqrt(d) wte(x)); s = iterate_forward(e, s0, (n, k));
    h = coda(s); readout ln_f(h) with the tied embedding."""

    def __init__(self, c, arm, spec):
        super().__init__(c, arm, spec)
        from ..baselines.huginn_official.raven_config_minimal import RavenConfig
        from ..baselines.huginn_official.raven_modeling_minimal import RavenForCausalLM
        f = self.f
        if c.kv_heads != c.heads or c.d != c.heads * c.head_dim:
            raise ValueError('the official Huginn code is multi-head attention only (kv heads = heads)')
        self.ablate = tuple(f.get('ablate', ()))
        if self.ablate:
            raise ValueError('the official-code arm runs the published method only')
        self.mean_recurrence, self.backprop = f['mean_recurrence'], f['backprop']
        cfg = RavenConfig(n_embd=c.d, n_heads=c.heads, n_layers=f['prelude'] + f['core'] + f['coda'], block_size=c.length,
                          vocab_size=c.vocab, intermediate_size=c.ff, n_layers_in_prelude=f['prelude'],
                          n_layers_in_recurrent_block=f['core'], n_layers_in_coda=f['coda'],
                          mean_recurrence=f['mean_recurrence'], mean_backprop_depth=f['backprop'], tie_embeddings=True,
                          rope_base=50000)
        self.raven = RavenForCausalLM(cfg)
        self.std, self.emb_scale = cfg.init_values['std'], cfg.init_values['embed_scale']
        self.generator = None  # set by the trainer: device generator for the training s0
        self.train_steps = None
        self.state_override = None

    @property
    def embed(self):
        return self.raven.transformer.wte

    # the authors' training recipe, as verified in the port
    sample_steps = HuginnLM.sample_steps
    initial_state = HuginnLM.initial_state
    train_loss = HuginnLM.train_loss
    eval_variants = HuginnLM.eval_variants
    optimizer = HuginnLM.optimizer
    lr = HuginnLM.lr
    applications = HuginnLM.applications

    def hidden(self, x, path=None, *, skip=None, segments=None):
        if segments is not None:
            raise NotImplementedError('the official Huginn code has no document masks (single-document rows only)')
        r = self.raven
        freqs_cis = r.freqs_cis[:, : x.shape[1]]
        e = r.transformer.wte(x)
        if r.emb_scale != 1:
            e = e * r.emb_scale
        block_idx = torch.tensor(-1, device=torch.device('cpu'), dtype=torch.long)
        for block in r.transformer.prelude:
            block_idx += 1
            e = block(e, freqs_cis, block_idx, None, None)
        if self.training and torch.is_grad_enabled():
            n, k = self.train_steps if self.train_steps is not None else self.sample_steps(0)
        else:
            n, k = self.eval_mode.get('steps', self.mean_recurrence), 0
        s0 = self.initial_state(e)
        dt = x.device.type
        amp = (torch.autocast(dt, dtype=torch.get_autocast_dtype(dt), cache_enabled=False)
               if torch.is_autocast_enabled(dt) else nullcontext())
        with amp:
            h, *_ = r.iterate_forward(e, s0, freqs_cis, block_idx, None, None,
                                      (torch.tensor(int(n)), torch.tensor(int(k))))
        block_idx = torch.tensor(0, device=torch.device('cpu'), dtype=torch.long)
        for block in r.transformer.coda:
            block_idx -= 1
            h = block(h, freqs_cis, block_idx, None, None)
        return h

    def readout_hidden(self, h):
        return self.raven.transformer.ln_f(h)

