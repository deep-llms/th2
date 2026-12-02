# Huginn official model code (vendored, unmodified)

- Source: Hugging Face `tomg-group-umd/huginn-0125`, revision `bb6621b65e90b6a4b9b29ef88dc83866d450470c`
  - `raven_modeling_minimal.py` (sha256 `a1d447da93c605a6dc11fbc17cbc7185663f4a41ae12335b34b5847edf0f84aa`)
  - `raven_config_minimal.py` (sha256 `36a39939e76dc9e8f7563187c6498e012ca7f64a3d86b32ff1daa7f4c41a4278`)
- Authors: Geiping et al., "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach" (arXiv 2502.05171).
  Training code: GitHub `seal-rg/recurrent-pretraining` (commit `1ea7220e`).
- License: Apache License 2.0 (model repository and training repository). These two files are copied byte for byte; no line
  is changed. Our wrapper `efficient_llm/warm_order/huginn_official_lm.py` only builds a `RavenConfig` with our sizes and
  calls the authors' modules.
