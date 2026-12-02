# Ouro official model code (vendored, unmodified)

- Source: Hugging Face `ByteDance/Ouro-1.4B`, revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`
  - `modeling_ouro.py` (sha256 `c5c68fbb368ce2909c257ae2afc50719be8c91539333d3295e19312c4316f413`)
  - `configuration_ouro.py` (sha256 `950443e32929047aa08d02abad2e1888bc1914b3db988d3d675f70787f65dafb`)
- Paper: Ouro / LoopLM (arXiv 2510.25741 v6). No public training code; the training loss (Eq. 4) is written from the paper
  in our wrapper (`efficient_llm/warm_order/ouro_official_lm.py`), as in the verified port.
- Published configuration kept except sizes: multi-head attention (kv heads = q heads), rope_theta 1e6, rms_norm_eps 1e-6,
  untied head, SiLU MLP, total_ut_steps 4, no sliding window.
- Requires transformers 4.55.0 (the file's `check_model_inputs` API; it fails under 4.57). Runs in `envs/ouro_env.txt`.
- License: Apache License 2.0. The two files are copied byte for byte; no line is changed.
