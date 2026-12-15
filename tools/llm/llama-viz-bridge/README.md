# Live `llama.cpp` Integration (`llama-server` & `llama-viz-bridge`)

Connect the **LLM Visualizer** directly to a running local or remote `llama.cpp` model.

The browser client (`tools/llm/assets/llama_client.js`) auto-detects **two** server modes:

1. **Standard `llama-server` (recommended, zero custom build)** — works out of the box on port `8080`. Streams real tokenization (`POST /tokenize`), real token generation, and **real top-20 LM Head next-token probabilities** (`POST /completion` with `n_probs: 20, post_sampling_probs: true`) while preserving your selected architecture diagram cleanly.
2. **Full `llama-viz-bridge` (optional C++ `cb_eval` server or `mock_bridge.py`)** — runs on port `8081` and hooks `ggml_cgraph` + `cb_eval` to also stream per-layer activation statistics (`RMS`, `Min`, `Max`, `Mean`, `Sparsity`), 32-point sparklines, active MoE expert routing, attention weights (`--no-flash-attn`), and per-layer **Logit Lens** predictions.

---

## Option 1: Quick Start with Standard `llama-server` (Port `8080`)

### 1. Install `llama.cpp`

- **macOS (Homebrew):**
  ```bash
  brew install llama.cpp
  ```
- **Linux (Arch / Homebrew / prebuilt releases):**
  ```bash
  # Arch / CachyOS
  sudo pacman -S llama.cpp
  # or Homebrew on Linux
  brew install llama.cpp
  ```
  Prebuilt Linux/macOS/Windows binaries are also published on the [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) page.
- **Windows (WinGet):**
  ```powershell
  winget install ggml.llamacpp
  ```

### 2. Start `llama-server` with a lightweight Hugging Face GGUF model

```bash
llama-server -hf ggml-org/tinygemma3-GGUF:Q8_0
```

`llama-server` downloads and caches the tiny ~40 MB GGUF automatically and listens on **`http://127.0.0.1:8080`** (use `--offline` on subsequent runs to stay completely offline, or `--port 8080` to customize the port).

### 3. Connect in the Visualizer

1. In the **Controls** tab, find **Live llama.cpp** (`http://127.0.0.1:8080`).
2. Click **Connect** — the client detects `llama-server` via `/health`, `/props`, and `/v1/models` without replacing your layout with a mismatched graph.
3. Enter a prompt and click **Run live** to see real tokenized pills, generated output, and real top-20 next-token probabilities in the Token Journey and LM Head inspector.

---

## Option 2: Instant Local Testing with `mock_bridge.py` (Port `8081`)

No compiler or GGUF weights required — uses Python 3 standard library only and simulates full per-layer `cb_eval` stats + Logit Lens:

```bash
python3 tools/llm/llama-viz-bridge/mock_bridge.py --port 8081 --skeleton amazon-ergo
```

Supported flags:

| Flag | Default | Description |
| --- | --- | --- |
| `--skeleton`, `--model` | `amazon-ergo` | Built-in skeleton (`amazon-ergo`, `gemma-4-e4b`, `llama-4-scout`, `nano-gpt`, `kimi-k3`, `mamba-2`, `deepseek-v41-flash-1017`, `qwen-3.5`, `minimax-m4`, `inkling-2-mini`) or path to any `.json` skeleton |
| `--host` | `127.0.0.1` | Bind address |
| `--port` | `8081` | HTTP listen port |
| `--ctx` | `2048` | Reported context length |
| `--delay` | `-1` (auto) | Per-layer SSE stream delay in milliseconds (`0` for instant) |
| `--no-flash-attn` / `--flash-attn` | `--no-flash-attn` | Toggle explicit attention score reporting |

---

## Option 3: Build Native `llama-viz-bridge` (Full `cb_eval` + Logit Lens)

`llama_viz_bridge.cpp` is pure C++17 + POSIX sockets with zero third-party HTTP or JSON dependencies.

### Prerequisites

```bash
git clone https://github.com/ggml-org/llama.cpp.git ~/llama.cpp
cmake -S ~/llama.cpp -B ~/llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build ~/llama.cpp/build -j
```

### Build with CMake

```bash
cd tools/llm/llama-viz-bridge
cmake -B build -DLLAMA_CPP_DIR=~/llama.cpp
cmake --build build -j
```

### Build with Makefile

```bash
cd tools/llm/llama-viz-bridge
LLAMA_CPP_DIR=~/llama.cpp make
```

### Run Locally

Keep `--no-flash-attn` (the default) so `llama.cpp` materializes `kq_soft_max-*` tensors for attention weight inspection:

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
- `--n-gpu-layers <N>` (`-ngl`): GPU layers to offload (default `0`)
- `--no-flash-attn`: Keep explicit `kq_soft_max-*` tensors inspectable (default)
- `--flash-attn`: Enable FlashAttention

---

## Connecting to a Remote GPU Instance over HTTPS

When viewing the visualizer over HTTPS (e.g. GitHub Pages), browsers connect cleanly to `http://127.0.0.1:<port>` (via SSH port-forwarding) or an `https://` tunnel:

### 1. SSH Port-Forward (simplest, no public exposure)

```bash
ssh -N -L 8080:127.0.0.1:8080 user@gpu-box
```

### 2. Tailscale Serve (private HTTPS inside your tailnet)

```bash
tailscale serve --bg 8080
```

### 3. Cloudflare Tunnel (temporary HTTPS URL)

```bash
cloudflared tunnel --url http://127.0.0.1:8080
```

---

## Protocol Reference

### Standard `llama-server` Endpoints (Auto-detected)

- `GET /health` -> `{"status":"ok"}`
- `GET /props` -> `model_alias`, `model_path`, `model_ftype`, `default_generation_settings.n_ctx`, `modalities`
- `GET /v1/models` -> model metadata (`n_vocab`, `n_embd`, `n_ctx`, `n_params`, `ftype`)
- `POST /tokenize` -> `{ "content": "...", "add_special": true, "with_pieces": true }`
- `POST /completion` -> `{ "prompt": "...", "n_predict": 1, "stream": true, "n_probs": 20, "post_sampling_probs": true }`

### `llama-viz-bridge` / `mock_bridge.py` Endpoints

Every response (including `OPTIONS` preflight) includes CORS & Private Network headers:

```http
Access-Control-Allow-Origin: *
Access-Control-Allow-Methods: GET, POST, OPTIONS
Access-Control-Allow-Headers: Content-Type
Access-Control-Allow-Private-Network: true
```

- `GET /health` -> `{ ok, mode, model_name, architecture, n_layers, n_ctx, flash_attn, source }`
- `GET /graph` -> normalized `llm-dataflow-skeleton` JSON (passes `validate_skeleton.py` 4/4 checks)
- `POST /infer` -> SSE stream (`event: tokens`, `event: layer`, `event: generated`, `event: done`)
- `GET /tensor?node=<nodeId>&token=<pos>` -> `{ ok, node_id, token_pos, shape, dtype, rms, min, max, mean, sparsity, sample_values, active_experts?, attn_weights? }`
