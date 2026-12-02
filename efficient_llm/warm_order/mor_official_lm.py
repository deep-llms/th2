"""MoR trained with the authors' own model code (user, 2 Dec 2026).

The model is the authors' `MoRLlamaForCausalLM` with their Middle-Cycle `sharing_strategy` and
`transform_layer_to_mor_expert` (efficient_llm/baselines/mor_official, vendored unmodified from GitHub
raymin0223/mixture_of_recursions 82c97f29). Only the Llama config sizes are ours; the rest is the published SmolLM-360M
setting (GQA with the published 3:1 ratio, rope_theta 1e4, RMSNorm eps 1e-5, tied embeddings) and the published expert-choice
MoR (linear router, sigmoid, alpha 0.1, weighted gating, auxiliary BCE "sampling" loss with coeff 1e-3, include_first,
capacities 1, 2/3, 1/3). Needs transformers 4.52.4 and omegaconf (envs/mor_env.txt).

Training: the authors' forward in training mode (top-k expert choice, gather / scatter of the selected tokens) and the
authors' loss composition total = CE + coeff * sampling_loss (util/trainer_pt.py), with CE on positions >= prefix as for
every arm. Evaluation: the paper says expert choice "suffers from information leakage" and uses the auxiliary loss so the
router can "detect top-k tokens at inference without access to future token information". The released forward still ranks
top-k over the whole sequence in eval mode, which uses future tokens. So the default evaluation is the causal rule of the
verified port (a token continues when sigmoid(router) >= 0.5), run on the port with this model's weights copied in (the two
are equal to 1e-6, parity test), and the authors' top-k forward is reported as the 'topk' variant.
"""
from pathlib import Path
import sys

import torch

from .full_methods import MoRLM, _Base, suffix_ce

ROOT = Path(__file__).resolve().parents[1]/'baselines'/'mor_official'


class MoROfficialLM(_Base):
    def __init__(self, c, arm, spec):
        super().__init__(c, arm, spec)
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))  # the authors' absolute imports: model.*, util.misc
        from omegaconf import OmegaConf
        from transformers import LlamaConfig
        from model.mor_model.modeling_llama import MoRLlamaForCausalLM
        from model.sharing_strategy.llama import sharing_strategy
        f = self.f
        self.recursions, self.alpha, self.coeff = f['recursions'], f.get('alpha', .1), f.get('coeff', 1e-3)
        self.base_depth = f['base_depth']
        self.capacity = f.get('capacity') or [(self.recursions - i) / self.recursions for i in range(self.recursions)]
        nr = self.recursions
        config = LlamaConfig(vocab_size=c.vocab, hidden_size=c.d, intermediate_size=c.ff,
                             num_hidden_layers=1 + nr * self.base_depth + 1, num_attention_heads=c.heads,
                             num_key_value_heads=c.kv_heads, head_dim=c.head_dim, max_position_embeddings=c.length,
                             rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True, initializer_range=0.02,
                             hidden_act='silu', use_cache=False)
        cfg = OmegaConf.create({
            'precision': 'fp32', 'num_warmup_steps': 0, 'gradient_accumulation_steps': 1,
            'recursive': {'enable': True, 'base_depth': None, 'num_recursion': nr, 'sharing': 'middle_cycle',
                          'ln_share': True, 'initialization': 'random'},
            'kv_sharing': {'enable': False},
            'mor': {'enable': True, 'type': 'expert', 'capacity': ','.join(str(x) for x in self.capacity),
                    'rand_router': False, 'router_type': 'linear', 'z_loss': False, 'z_coeff': 0.001, 'temp': 1.0,
                    'expert': {'cap_warmup_step': 0, 'router_func': 'sigmoid', 'alpha': self.alpha, 'sampling': 'aux_loss',
                               'include_first': True, 'coeff': self.coeff, 'gating': 'weighted'}}})
        model = MoRLlamaForCausalLM._from_config(config, attn_implementation=f.get('attn_implementation', 'sdpa'),
                                                 torch_dtype=torch.float32)
        # The published run (middle_cycle_random) picks the shared block's source layers with np.random.choice; the
        # authors' training seeds numpy with the run seed (HF set_seed). Do the same, from this build's torch seed, and
        # restore numpy's state, so equal seeds give equal models (the trainer's CPU-vs-GPU qualification needs it).
        import numpy as np
        state = np.random.get_state()
        np.random.seed(torch.initial_seed() % 2**32)
        try:
            model, _ = sharing_strategy(cfg, model)
        finally:
            np.random.set_state(state)
        model.transform_layer_to_mor_expert(cfg)
        self.mor = model
        self._sampling_loss = None
        # the causal-rule evaluator: the verified port, not a registered submodule (weights copied in before each use)
        object.__setattr__(self, '_twin', None)
        # the trainer's CPU-vs-device qualification shares the discrete routing decided on CPU with the device model
        # (as for the port: a sigmoid >= 0.5 decision can flip between CPU and GPU rounding at a random init)
        self.forced_decisions = None

    @property
    def decisions(self):
        """The causal evaluator's last per-recursion decisions (None before the first causal evaluation)."""
        return None if self._twin is None else self._twin.decisions

    @property
    def embed(self):
        return self.mor.model.embed_tokens

    def port_state(self):
        """The port's state dict from this model's weights (the parity mapping)."""
        L = self.mor.model.layers
        out = {'embed.weight': self.mor.model.embed_tokens.weight, 'norm.weight': self.mor.model.norm.weight}

        def layer(prefix, module):
            out.update({f'{prefix}.{k}': v for k, v in module.state_dict().items()})
        layer('first', L[0])
        layer('last', L[-1])
        for j in range(self.base_depth):
            layer(f'middle.{j}', L[1].block[j])
        for r in range(self.recursions):
            out[f'routers.{r}.weight'] = L[1 + r].mor_router.router.weight
        return out

    def twin(self):
        if self._twin is None:  # built once; its random init is discarded (weights copied), so keep the RNG state
            with torch.random.fork_rng(devices=[]):
                object.__setattr__(self, '_twin', MoRLM(self.c, self.arm, dict(self.spec, full=dict(self.f, kind='mor'))))
        t = self._twin.to(self.embed.weight.device)
        t.load_state_dict({k: v.detach() for k, v in self.port_state().items()}, strict=True)
        t.eval()
        t.eval_mode = dict(self.eval_mode)
        t.forced_decisions = self.forced_decisions
        return t

    def token_losses(self, x, path=None, skip=None, segments=None):
        if segments is not None:
            raise NotImplementedError('single-document rows only')
        if not self.training and self.eval_mode.get('route', 'causal') == 'causal':
            return self.twin().token_losses(x, path)
        out = self.mor.model(input_ids=x, use_cache=False, return_dict=True)
        self._sampling_loss = out.sampling_loss
        return suffix_ce(self, out.last_hidden_state, x, self.embed.weight)

    def train_loss(self, x, path, step, total):
        lm = self.token_losses(x, path).mean()
        return lm + self.coeff * self._sampling_loss

    def hidden(self, x, path=None, *, skip=None, segments=None):
        raise NotImplementedError('MoROfficialLM reads out through token_losses')

    eval_variants = MoRLM.eval_variants
    optimizer = MoRLM.optimizer
    lr = MoRLM.lr

    def applications(self):
        return 2 + self.base_depth * sum(self.capacity)
