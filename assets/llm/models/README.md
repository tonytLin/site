# nano-gpt model

`nano-gpt.json` is the pre-trained nano-gpt sorting model used by Brendan
Bycroft's LLM Visualization.

- Upstream: https://github.com/bbycroft/llm-viz
- Model: `public/gpt-nano-sort-model.json`
- License: MIT, Copyright (c) 2023-2026 Brendan Bycroft
- Architecture: 3 layers, 3 heads, 48 embedding channels, vocab size 3,
  block size 11. The demo input is `CBABBC`, tokenized as `[2, 1, 0, 1, 1, 2]`.
- Weights are encoded as little-endian float32 base64 in the upstream JSON.

The trace generator in `tools/generate_nano_gpt_trace.py` reads this file.
