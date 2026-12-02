# MoR official model code (vendored, unmodified)

- Source: GitHub `raymin0223/mixture_of_recursions`, commit in `COMMIT` (82c97f29), Apache License 2.0 (`LICENSE`).
- Copied byte for byte: the whole `model/` package, `util/misc.py` (the only `util` module the model code imports) and
  `paths.py` (imported by `util/misc.py`).
  `SHA256SUMS` pins every file; a test checks it.
- Paper: Bae et al., "Mixture-of-Recursions" (arXiv 2507.10524, NeurIPS 2025). Published base model SmolLM-360M: Llama,
  GQA 15 q / 5 kv heads (ratio 3), rope_theta 1e4, RMSNorm eps 1e-5, tied embeddings. Config
  `250720_pretrain_smollm-360m_rec3_middle_cycle_random_lr3e-3_mor_expert_linear_alpha_0.1_sigmoid_aux_loss_0.001`.
- Requires transformers 4.52.4 and omegaconf (`envs/mor_env.txt`); the code fails under 4.57 (`LossKwargs` was removed).
- Attention implementation: `sdpa` (the published runs used `flash_attention_2`; torch SDPA dispatches to its FlashAttention
  kernels). Our wrapper: `efficient_llm/warm_order/mor_official_lm.py`.
