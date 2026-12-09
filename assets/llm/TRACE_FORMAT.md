# LLM inference trace format

`config.json` describes tensor shapes and hyperparameters, but it does not
describe the actual operations, their order, their parameter values, or the
values flowing between them. To visualize inference accurately, record an
execution trace.

## Current implementation

The first trace is the actual pretrained nano-gpt sorting model from
[Brendan Bycroft's LLM Visualization](https://github.com/bbycroft/llm-viz):

- 3 transformer layers
- 3 attention heads
- 48 embedding channels
- vocabulary size 3 (`A`, `B`, `C`)
- block size 11
- demo prompt `CBABBC`, tokenized as `[2, 1, 0, 1, 1, 2]`
- input traced at sequence length 6; the upstream GPU demo pads to 11, which
  does not change the first six causal positions
- float32 reference semantics
- 70 operation nodes, 81 activation edges, 133 tensors
- 86,091 parameters in the model JSON

The weights and graph semantics come from the MIT-licensed upstream project.
See `models/README.md`.

## Files

```text
assets/llm/
  models/nano-gpt.json                 upstream weights + config
  traces/nano-gpt-cbabbc.json          generated inference trace
  trace-schema.json                    JSON Schema for traces
  trace-utils.js                       browser helper for tensor decoding
tools/
  generate_nano_gpt_trace.py           trace generator
```

Generate the sample trace:

```bash
python3 tools/generate_nano_gpt_trace.py
```

The generator uses NumPy and has no PyTorch dependency.

## Trace structure

```json
{
  "schema_version": "0.1.0",
  "format": "llm-inference-trace",
  "model": {},
  "tokenizer": {},
  "input": {},
  "graph": { "nodes": [], "edges": [] },
  "tensors": {},
  "output": {},
  "notes": {}
}
```

### Tensors

Each tensor has:

- `id`
- `shape`
- `dtype` (`float32` or `int32`)
- `role` (`input`, `activation`, `parameter`, `output`)
- `encoding`: `"array"` or `"base64"`
- `data`
- `stats` (`min`, `max`, `mean`, `std` where applicable)

Parameters use the upstream little-endian float32 base64 format. Activations
use JSON arrays so the small nano-gpt trace stays inspectable; for larger
models, store activations as base64 as well.

Use `trace-utils.js` to decode either representation:

```js
import { loadTrace } from '/assets/llm/trace-utils.js';
const trace = await loadTrace('/assets/llm/traces/nano-gpt-cbabbc.json');
const probs = trace.tensor('final.probs');
```

### Nodes

Every node records one operation:

```json
{
  "id": "L0.attn.qk_dot",
  "op": "qk_dot",
  "label": "Layer 1 · QKᵀ dot products",
  "section": "attention",
  "layer": 0,
  "inputs": ["L0.attn.q_heads", "L0.attn.k_heads"],
  "output": "L0.attn.qk_dot",
  "attrs": { "head_dim": 16, "operation": "Q_h @ K_hᵀ" }
}
```

Supported operation names:

| `op` | Meaning |
| --- | --- |
| `embedding_lookup` | Token or position embedding lookup |
| `add` | Elementwise addition |
| `layernorm` | Layer normalization |
| `linear` | Matrix multiplication + optional bias |
| `slice` | Select Q/K/V from the fused QKV projection |
| `reshape_heads` | Split channels into attention heads |
| `qk_dot` | Per-head `Q @ Kᵀ` |
| `scale` | Scale attention scores |
| `causal_mask` | Apply the causal mask |
| `softmax` | Numerically stable softmax |
| `weighted_values` | `attention_probabilities @ V` |
| `concat_heads` | Concatenate head outputs |
| `residual_add` | Residual stream addition |
| `gelu` | GELU activation |
| `argmax` | Select the most likely token |

Node `inputs` reference tensor IDs, including parameter tensor IDs where
relevant. `graph.edges` only connect activation-producing nodes; parameters are
referenced from node `attrs` and are available in `tensors`.

### Values and execution order

`graph.nodes` is in execution order. This is the order inference actually
computes operations, and is the intended source for the renderer.

The trace includes:

- token and position embeddings
- every layer's LayerNorm inputs/outputs, means, and variances
- fused QKV projection
- Q/K/V slices and per-head reshapes
- per-head QK dot products
- scaling, causal mask, and softmax
- per-head weighted values
- head concatenation
- output projection and residual
- MLP expansion, GELU, projection, and residual
- final norm, LM head, logits, softmax, and argmax

## Accuracy notes

This is a float32, unfused reference graph. It intentionally exposes operations
that production kernels may fuse or quantize, such as FlashAttention and fused
linear layers. For llama.cpp/GGUF traces, the same schema can be used after
instrumenting the ggml graph and tensor evaluation.

The generator's first-layer results were checked against the upstream
`gpt-nano-sort-t0-partials.json` reference tensors.

## Loading traces in the site

The visualization panel now accepts:

- a trace JSON object pasted into the text box
- a URL to a trace JSON file
- a local `.json` trace file via **Open file…**
- the bundled nano-gpt sample via **Load nano-gpt sample**

The browser only consumes the trace. It does **not** run a model or infer a trace
from `config.json`, a GGUF file, or model source code. Those are inputs to an
offline tracer, not to the renderer.

## Generating a trace for another model

A complete trace requires four things:

1. a reference implementation of the forward pass
2. the model weights
3. the tokenizer and an input prompt
4. instrumentation that records intermediate tensors

`config.json` supplies shapes and hyperparameters, but not operations, weights,
or runtime values, so it cannot produce this trace by itself.

For a Hugging Face Transformers model:

1. Load the model and tokenizer.
2. Use `attn_implementation="eager"` so attention is not hidden inside a fused
   kernel.
3. Run a short forward pass.
4. Register forward hooks or use a tracing exporter to record inputs, outputs,
   shapes, and operation types.
5. Normalize the captured operations into the schema in
   `trace-schema.json`.
6. Write the trace JSON and load it through the panel.

For llama.cpp/GGUF, the same schema works, but you must instrument the `ggml`
graph or add tensor-dump hooks around graph execution. The `src/models/*.cpp`
files are useful references for per-architecture operations, but they are not a
machine-readable trace format.

The included `tools/generate_nano_gpt_trace.py` is the reference example: it
implements the forward pass explicitly, captures every intermediate tensor, and
writes the same schema the browser consumes.


## Skeleton mode

The panel has two source modes:

- **Trace** — operations, shapes, tensor values; heatmaps and final output are shown.
- **Skeleton** — operations, shapes, and edges only; fixed weights and activations appear as shape-only blocks, with no tensor values, tokenizer, heatmaps, or final inference result.

Skeleton files can include weight tensors as **shape-only** entries, which lets the visualizer draw fixed-weight blocks without heatmaps. They contain no tensor values, tokenizer, heatmaps, or final inference result. Skeleton files use:

```json
{
  "schema_version": "0.1.0",
  "format": "llm-dataflow-skeleton",
  "trace_mode": "structure",
  "model": {},
  "input": {},
  "graph": { "nodes": [], "edges": [] },
  "tensors": {}
}
```

Tensor entries contain only `id`, `label`, `shape`, `dtype`, and `role`. There is no
`data` field. Parameter tensors have `role: "parameter"` and no data, so the
skeleton can draw fixed-weight blocks without storing weights.

A static skeleton can be pasted into the box, loaded from a URL, or opened as a
local file. `assets/llm/skeletons/nano-gpt.json` is a sample. It was produced by
stripping the recorded nano-gpt trace with:

```bash
python3 tools/make_skeleton.py
```

That converter is only a demonstration. For a large model, the goal is to emit
the skeleton format directly from the static extractor, without materializing
weights:

- run a meta/fake-tensor forward pass, or
- dump a `ggml_cgraph` from llama.cpp and normalize its operations,
- then record only operation IDs, shapes, dtypes, and edges.

The browser still does not derive the skeleton from `config.json`. A skeleton
file must already contain the extracted graph. Config alone gives dimensions but
not operation order or topology.
