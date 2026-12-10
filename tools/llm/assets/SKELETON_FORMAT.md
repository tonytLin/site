# Data-flow skeleton format

The visualizer renders **static data-flow skeletons**. A skeleton contains the
operation graph and tensor shapes, but no tensor values, tokenizer, heatmaps, or
final inference result.

## Skeleton file

```json
{
  "schema_version": "0.1.0",
  "format": "llm-dataflow-skeleton",
  "mode": "structure",
  "model": {
    "name": "Gemma 4 E4B",
    "config": {},
    "layer_mode": "representative",
    "layer_labels": { "0": "Sliding attention" }
  },
  "input": {
    "tokens": [0, 0, 0, 0, 0, 0, 0, 0],
    "sequence_length": 8,
    "batch_size": 1
  },
  "graph": { "nodes": [], "edges": [] },
  "tensors": {}
}
```

### Tensors

Tensors have only:

- `id`
- `label`
- `shape`
- `dtype`
- `role` (`input`, `activation`, or `parameter`)

There is no `data` field. Weight blocks are rendered from parameter tensors as
solid shape-only blocks; activation blocks are rendered from their output
shapes and section colors.

### Nodes

Each node records:

- `id`
- `op`
- `label`
- `section` (`embedding`, `attention`, `mlp`, `output`)
- `layer`
- `inputs`
- `output`
- `attrs`

`attrs.weight` references a parameter tensor and produces the `W` block.
`attrs.operation` appears in the hover tooltip.

### Edges

Edges are the **only** source of operation arrows. Each edge records:

- `from` — producer node
- `to` — consumer node
- `tensor` — tensor that flows along the edge
- `kind` — `data`, `residual`, or `shared_kv`
- `representative` — optional; links between collapsed detail columns

A `data` edge must match a tensor in the target's `inputs`. A `residual` edge
feeds an `input` node from the previous layer's residual output. A `shared_kv`
edge feeds a `cache_read` node from the layer that owns the cached K/V or
compressed index state.

External inputs such as token ids and constant masks have no producer and
therefore no arrow. The validator reports their count explicitly.

Validate every skeleton with:

```bash
python3 tools/llm/scripts/validate_skeleton.py
```

The validator checks producer/consumer identity, edge kinds, duplicate edges,
missing inputs, weight references, cycles, and layer-schedule length.

## Samples

- `tools/llm/assets/skeletons/nano-gpt.json` — 3-layer nano-gpt
- `tools/llm/assets/skeletons/gemma-4-e4b.json` — representative Gemma 4 E4B skeleton

### Gemma 4 representation

Gemma 4 E4B has 42 layers. Rendering every layer as a separate column is not
useful at overview scale, so the sample contains three representative layer
variants:

- sliding attention with a KV-producing layer
- full attention with a larger global head dimension
- KV-shared, Q-only attention with a double-wide MLP

The model card still reports the real 42-layer configuration. A 3D forward-order object above the detail graph shows the exact forward-pass order: seven groups of five sliding layers plus one full-attention layer, with the final 20 layers marked as Q-only shared KV. The skeleton
includes the Gemma 4 operations: RMSNorm sandwich, Q/K/V projections, QK norm,
RoPE, sliding/causal masking, GQA, per-layer embedding injection, GeGLU MLP,
shared KV, double-wide MLP, and logit softcapping.

## Generate

```bash
python3 tools/llm/scripts/generate_gemma4_skeleton.py
```

The generator is fully static: it does not load weights or run a model.

For another model, emit the same format from a static extractor. For very large
models this can be generated from metadata and a graph builder / meta-tensor
pass, without materializing weights. The browser only renders the resulting
skeleton file.

## 3D attention heads

Tensors with a compact head axis (for example `[8, T, D]` or `[2, T, D]`) are
rendered as stacked slabs along the depth axis. Each slab is one attention head,
the stack label includes `×N`, and the tooltip reports the head count and head
dimension. Slabs are separated by visible gaps and thin per-head outlines so the
number of heads remains readable from an angled view. This applies to Q/K/V head tensors, QK score matrices, masked scores,
softmax probabilities, and weighted values.

Arrows are drawn once per head at that head's depth. Edges that skip over
intermediate operations (for example V heads → A·V) are routed around the side
of the column rather than through the intervening QK/softmax blocks.


## DeepSeek V4.1 Flash 1017

`tools/llm/assets/skeletons/deepseek-v41-flash-1017.json` is a representative
text-backbone skeleton generated from the released config and
`inference/model.py`.

- 40 layers, 64 attention heads, 5120 hidden
- MLA-style low-rank Q projection and latent KV
- sliding-window attention of 128 tokens
- compressed KV at layers 3–40, produced by four KV-source layers
- eight sparse-indexer source layers and top-k compressed positions
- 384 routed experts, 6 active per token, plus one shared expert
- Hyper-Connections with 4 residual copies
- Engram n-gram injections at layers 2 and 15
- four representative operation columns: sliding, sliding + Engram,
  compressed KV source + indexer, and compressed KV consumer

The 40-layer map shows the exact schedule. The vision encoder and the three MTP
draft layers are deliberately omitted from this text-backbone skeleton.

Generate it with:

```bash
python3 tools/llm/scripts/generate_deepseek_v41_skeleton.py
```
