"""Ouro trained with the authors' own model code (user, 2 Dec 2026).

The model is the authors' `OuroForCausalLM` (efficient_llm/baselines/ouro_official, vendored unmodified from HF
ByteDance/Ouro-1.4B rev 574fa66c). Only the `OuroConfig` sizes are ours (width, heads, layers, vocab, context, steps);
everything else is the published configuration (multi-head attention, rope_theta 1e6, rms_norm_eps 1e-6, untied head,
SDPA attention through transformers' attention interface, RoPE computed once per forward and shared by every layer and
step). Needs transformers 4.55.0 (envs/ouro_env.txt).

The authors' `OuroModel.forward` returns the normalized hidden state and the exit-gate logit of every step; the exit
pdf, the Eq. 4 training loss (no public training code), the evaluation variants and the optimizer / schedule are the
verified port's (OuroLM), so this arm differs from the port only in running the authors' modules.
"""
import torch
from torch.nn import functional as F

from .full_methods import OuroLM, _Base, suffix_ce


class OuroOfficialLM(_Base):
    def __init__(self, c, arm, spec):
        super().__init__(c, arm, spec)
        from ..baselines.ouro_official.configuration_ouro import OuroConfig
        from ..baselines.ouro_official.modeling_ouro import OuroForCausalLM
        f = self.f
        if c.kv_heads != c.heads or c.d != c.heads * c.head_dim:
            raise ValueError('the published Ouro uses multi-head attention (kv heads = heads)')
        self.steps = f['steps']
        cfg = OuroConfig(vocab_size=c.vocab, hidden_size=c.d, intermediate_size=c.ff, num_hidden_layers=f['layers'],
                         num_attention_heads=c.heads, num_key_value_heads=c.kv_heads, head_dim=c.head_dim,
                         max_position_embeddings=c.length, rope_theta=1000000.0, rms_norm_eps=1e-6,
                         total_ut_steps=self.steps, early_exit_threshold=1.0, tie_word_embeddings=False, use_cache=False,
                         use_sliding_window=False, attention_dropout=0.0, hidden_act='silu', initializer_range=0.02)
        cfg._attn_implementation = f.get('attn_implementation', 'sdpa')
        self.ouro = OuroForCausalLM(cfg)

    @property
    def embed(self):
        return self.ouro.model.embed_tokens

    @property
    def lm_head(self):
        return self.ouro.lm_head

    def output_weight(self):
        return self.ouro.lm_head.weight

    def states(self, x, steps, segments=None):
        if segments is not None:
            raise NotImplementedError('single-document rows only')
        model = self.ouro.model
        model.total_ut_steps = steps  # the loop count the authors' forward reads (evaluation sweeps other T)
        try:
            _, hs, gates = model(input_ids=x, use_cache=False)
        finally:
            model.total_ut_steps = self.steps
        return hs, [g.squeeze(-1) for g in gates]

    exit_pdf = staticmethod(OuroLM.exit_pdf)
    hidden = OuroLM.hidden
    readout_hidden = OuroLM.readout_hidden

    def token_losses(self, x, path=None, skip=None, segments=None):
        """OuroLM.token_losses (it calls super(), so it is restated here unchanged)."""
        mode = self.eval_mode
        if 'q' not in mode and not mode.get('mix'):
            return _Base.token_losses(self, x, path, segments=segments)
        hs, gates = self.states(x, mode.get('steps', self.steps), segments)
        p = self.c.prefix
        pdf = self.exit_pdf([g[:, p - 1:-1] for g in gates])
        y = x[:, p:]
        if mode.get('mix'):
            logits = sum(F.linear(h[:, p - 1:-1], self.lm_head.weight).float() * pdf[..., i:i + 1]
                         for i, h in enumerate(hs))
            return F.cross_entropy(logits.transpose(1, 2), y, reduction='none')
        cdf = pdf.cumsum(-1)
        reach = cdf >= mode['q']
        first = torch.where(reach.any(-1), reach.long().argmax(-1), torch.full_like(y, len(hs) - 1))
        ce = torch.stack([suffix_ce(self, h, x, self.lm_head.weight) for h in hs], -1)
        self.last_exit = first
        return ce.gather(-1, first[..., None]).squeeze(-1)

    beta = OuroLM.beta
    train_loss = OuroLM.train_loss
    eval_variants = OuroLM.eval_variants
    optimizer = OuroLM.optimizer
    lr = OuroLM.lr
    applications = OuroLM.applications
