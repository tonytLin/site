# `llama-viz-bridge`

Live `llama.cpp` instrumentation bridge (`ggml_cgraph` + `cb_eval`) and zero-dependency local mock/replay server for the **LLM Visualizer**.

Streams real per-layer activation statistics, active MoE experts, attention weights, and **Logit Lens** token predictions directly to the static web visualizer over HTTP + Server-Sent Events (SSE).

---

## Quick Start: Instant Testing with `mock_bridge.py`

No compiler or GGUF weights required — uses Python 3 standard library only:

```bash
python3 tools/llm/llama-viz-bridge/mock_bridge.py --port 8081 --skeleton amazon-ergo
```

Supported options:

| Flag | Default | Description |
| --- | --- | --- |
| `--skeleton`, `--model` | `amazon-ergo` | Built-in skeleton (`amazon-ergo`, `gemma-4-e4b`, `nano-gpt`, `kimi-k3`, `mamba-2`, `deepseek-v41-flash-1017`, `qwen-3.5`, `minimax-m4`, `inkling-2-mini`) or path to any `.json` skeleton |
| `--host` | `127.0.0.1` | Bind address |
| `--port` | `8081` | HTTP listen port |
| `--ctx` | `2048` | Reported context length |
| `--delay` | `-1` (auto) | Per-layer SSE stream delay in milliseconds (`0` for instant) |
| `--no-flash-attn` / `--flash-attn` | `--no-flash-attn` | Toggle explicit attention score reporting |

Then open the visualizer, enter `http://127.0.0.1:8081` in **Live llama.cpp bridge**, click **Connect**, and click **Run live**.

---

## Building the Native C++ Bridge against `llama.cpp`

`llama_viz_bridge.cpp` is pure C++17 + POSIX sockets with zero third-party HTTP or JSON dependencies.

### Prerequisites

Clone and build `llama.cpp` (with CPU, CUDA, Metal, or Vulkan backend as desired):

```bash
git clone https://github.com/ggml-org/llama.cpp.git ~/llama.cpp
cmake -S ~/llama.cpp -B ~/llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build ~/llama.cpp/build -j
```

### Option A: CMake

```bash
cd tools/llm/llama-viz-bridge
cmake -B build -DLLAMA_CPP_DIR=~/llama.cpp
cmake --build build -j
```

### Option B: Makefile

```bash
cd tools/llm/llama-viz-bridge
LLAMA_CPP_DIR=~/llama.cpp make
```

### Running Locally

Pass `--no-flash-attn` (the default) so `llama.cpp` materializes `kq_soft_max-*` tensors and the inspector can display per-token attention weights:

```bash
./build/llama-viz-bridge \
  --model /path/to/model.gguf \
  --port 8081 \
  --ctx 2048 \
  --n-gpu-layers 99 \
  --no-flash-attn
```

CLI flags:
- `--model <path.gguf>`: GGUF checkpoint to load (required)
- `--host <addr>`: Bind address (default `127.0.0.1`)
- `--port <port>`: HTTP port (default `8081`)
- `--ctx <tokens>`: Context size (default `2048`)
- `--n-gpu-layers <N>` (`-ngl`): Number of layers to offload to GPU (default `0`)
- `--no-flash-attn`: Keep explicit `kq_soft_max-*` tensors inspectable (default)
- `--flash-attn`: Enable FlashAttention (faster, omits explicit attention matrix)

---

## Connecting to a Remote GPU Instance over HTTPS

When opening the visualizer on HTTPS (such as GitHub Pages), browsers require either `http://127.0.0.1:<port>` (with `Access-Control-Allow-Private-Network: true`, already included on every response) or an `https://` endpoint.

### 1. SSH Port-Forward (simplest, no public exposure)

```bash
ssh -N -L 8081:127.0.0.1:8081 user@gpu-box
```

Then connect the browser UI to `http://127.0.0.1:8081`.

### 2. Tailscale Serve (private HTTPS inside your tailnet)

On the GPU host:

```bash
tailscale serve --bg 8081
```

Then paste your `https://<machine>.<tailnet>.ts.net` URL into the visualizer.

### 3. Cloudflare Tunnel (temporary HTTPS URL)

On the GPU host:

```bash
cloudflared tunnel --url http://127.0.0.1:8081
```

Paste the generated `https://*.trycloudflare.com` URL into the visualizer.

---

## HTTP + SSE API Reference

Every response (including `OPTIONS` preflight) includes:

```http
Access-Control-Allow-Origin: *
Access-Control-Allow-Methods: GET, POST, OPTIONS
Access-Control-Allow-Headers: Content-Type
Access-Control-Allow-Private-Network: true
```

### `GET /health`

```json
{
  "ok": true,
  "mode": "llama.cpp",
  "model_name": "Qwen2.5-7B-Instruct",
  "architecture": "qwen2",
  "n_layers": 28,
  "n_ctx": 2048,
  "flash_attn": false,
  "source": "ggml_cgraph"
}
```

### `GET /graph`

Returns a full `llm-dataflow-skeleton` JSON document (`schema_version: "0.1.0"`) derived directly from the live `ggml_cgraph` (or loaded skeleton in `mock_bridge.py`) that passes `tools/llm/scripts/validate_skeleton.py`.

### `POST /infer`

Request body:

```json
{
  "prompt": "The quick brown fox",
  "max_tokens": 1,
  "logit_lens": true
}
```

Response (`Content-Type: text/event-stream`):

- `event: tokens`
  ```json
  { "tokens": [{ "id": 791, "text": "The", "pos": 0 }] }
  ```
- `event: layer`
  ```json
  {
    "layer": 0,
    "token_pos": 3,
    "node_stats": {
      "L0.softmax_op": {
        "rms": 0.24,
        "min": 0.01,
        "max": 0.62,
        "mean": 0.14,
        "attn_top": [{ "from_pos": 0, "weight": 0.42 }]
      }
    },
    "logit_lens": [{ "token": " jumps", "prob": 0.68 }]
  }
  ```
- `event: generated` (includes top 20 candidate next tokens from the LM head)
  ```json
  {
    "token": { "id": 18294, "text": " jumps", "pos": 4 },
    "top_probs": [{ "id": 18294, "token": " jumps", "prob": 0.74, "logit": 12.6 }]
  }
  ```
- `event: done`
  ```json
  { "ok": true, "total_tokens": 5, "generated_text": " jumps" }
  ```

### `GET /tensor?node=<nodeId>&token=<pos>`

```json
{
  "ok": true,
  "node_id": "L1.experts_op",
  "token_pos": 3,
  "shape": [8, 8192],
  "dtype": "bf16",
  "rms": 1.4218,
  "min": -3.8412,
  "max": 4.2105,
  "mean": 0.0142,
  "sparsity": 0.184,
  "sample_values": [0.12, -0.45, 1.03],
  "active_experts": [{ "id": 12, "weight": 0.241 }],
  "attn_weights": { "tokens": ["The", " quick", " brown", " fox"], "scores": [0.38, 0.12, 0.19, 0.31] },
  "top_tokens": [{ "id": 18294, "token": " jumps", "prob": 0.74, "logit": 12.6 }]
}
```
