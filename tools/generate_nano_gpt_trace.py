#!/usr/bin/env python3
"""Generate a normalized inference trace for the bbycroft nano-gpt model.

The model file uses little-endian float32 base64 tensors. This script implements
the same forward pass as the upstream Odin reference (gpt_model.odin) using an
explicit sequence of operations, then records every intermediate tensor.

Usage:
    python3 tools/generate_nano_gpt_trace.py
    python3 tools/generate_nano_gpt_trace.py --prompt CBABBC --out assets/llm/traces/nano-gpt-cbabbc.json
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import pathlib
from datetime import datetime, timezone

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "assets/llm/models/nano-gpt.json"
DEFAULT_OUT = ROOT / "assets/llm/traces/nano-gpt-cbabbc.json"
ITOS = ["A", "B", "C"]
STOI = {token: index for index, token in enumerate(ITOS)}


class TraceBuilder:
    def __init__(self, model: dict, config: dict):
        self.model = model
        self.config = config
        self.nodes: list[dict] = []
        self.edges: list[dict] = []
        self.tensors: dict[str, dict] = {}
        self.producers: dict[str, str] = {}

    @staticmethod
    def stats(array: np.ndarray) -> dict:
        if array.dtype.kind in "iu":
            return {
                "min": int(array.min()) if array.size else 0,
                "max": int(array.max()) if array.size else 0,
            }
        flat = array.astype(np.float64).ravel()
        return {
            "min": float(flat.min()) if flat.size else 0.0,
            "max": float(flat.max()) if flat.size else 0.0,
            "mean": float(flat.mean()) if flat.size else 0.0,
            "std": float(flat.std()) if flat.size else 0.0,
        }

    def parameter(self, tensor_id: str, raw: dict) -> str:
        shape = list(raw["shape"])
        dtype = "float32"
        count = int(np.prod(shape))
        decoded = np.frombuffer(base64.b64decode(raw["data"]), dtype="<f4")
        if decoded.size != count:
            raise ValueError(f"{tensor_id}: expected {count} values, got {decoded.size}")
        array = decoded.reshape(shape)
        self.tensors[tensor_id] = {
            "id": tensor_id,
            "label": tensor_id,
            "shape": shape,
            "dtype": dtype,
            "role": "parameter",
            "encoding": "base64",
            "data": raw["data"],
            "stats": self.stats(array),
        }
        return tensor_id

    def tensor(self, tensor_id: str, array: np.ndarray, role: str = "activation", label: str | None = None) -> str:
        array = np.asarray(array)
        if array.dtype.kind == "f":
            array = array.astype(np.float32)
            data = np.round(array.astype(np.float64), 7).tolist()
            dtype = "float32"
        elif array.dtype.kind in "iu":
            array = array.astype(np.int32)
            data = array.tolist()
            dtype = "int32"
        else:
            raise ValueError(f"unsupported dtype {array.dtype}")
        self.tensors[tensor_id] = {
            "id": tensor_id,
            "label": label or tensor_id,
            "shape": list(array.shape),
            "dtype": dtype,
            "role": role,
            "encoding": "array",
            "data": data,
            "stats": self.stats(array),
        }
        return tensor_id

    def node(self, node_id: str, op: str, label: str, inputs: list[str], output: str,
             section: str, layer: int, attrs: dict | None = None) -> str:
        producer_inputs = [tensor for tensor in inputs if tensor in self.producers]
        for tensor in producer_inputs:
            self.edges.append({
                "from": self.producers[tensor],
                "to": node_id,
                "tensor": tensor,
            })
        self.nodes.append({
            "id": node_id,
            "op": op,
            "label": label,
            "section": section,
            "layer": layer,
            "inputs": inputs,
            "output": output,
            "attrs": attrs or {},
        })
        self.producers[output] = node_id
        return output

    def finalize(self, prompt: str, tokens: list[int], output: dict, source: dict) -> dict:
        return {
            "schema_version": "0.1.0",
            "format": "llm-inference-trace",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model": {
                "id": "bbycroft-nano-gpt-sort",
                "name": "nano-gpt",
                "architecture": "gpt-nano",
                "source": source,
                "config": self.config,
                "parameter_count": sum(
                    int(np.prod(t["shape"]))
                    for t in self.tensors.values()
                    if t["role"] == "parameter"
                ),
                "precision": "float32",
                "sequence_length": len(tokens),
                "batch_size": 1,
            },
            "tokenizer": {
                "type": "char",
                "itos": ITOS,
                "stoi": STOI,
            },
            "input": {
                "prompt": prompt,
                "tokens": tokens,
                "positions": list(range(len(tokens))),
                "batch_size": 1,
                "sequence_length": len(tokens),
            },
            "graph": {
                "nodes": self.nodes,
                "edges": self.edges,
            },
            "tensors": self.tensors,
            "output": output,
            "notes": {
                "attention": "Causal attention computed explicitly per head. Future positions are masked with -1e9 before softmax.",
                "layer_norm": "Population variance, epsilon 1e-5, gamma/beta applied after normalization.",
                "gelu": "tanh approximation: 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3))).",
                "precision": "float32 reference semantics; weights copied from the upstream model JSON.",
                "sequence": "The six-token demo is traced directly; the upstream GPU model pads the block to 11 positions, which does not change the first six causal positions.",
            },
        }


def load_model(path: pathlib.Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def decode_parameter(model: dict, name: str) -> np.ndarray:
    raw = model[name]
    return np.frombuffer(base64.b64decode(raw["data"]), dtype="<f4").reshape(raw["shape"]).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=pathlib.Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--prompt", default="CBABBC")
    args = parser.parse_args()

    model = load_model(args.model)
    config = model["config"]
    T = len(args.prompt)
    C = int(config["n_embd"])
    H = int(config["n_head"])
    A = C // H
    n_layers = int(config["n_layer"])
    vocab = int(config["vocab_size"])

    if T > int(config["block_size"]):
        raise ValueError(f"prompt length {T} exceeds block size {config['block_size']}")
    for ch in args.prompt:
        if ch not in STOI:
            raise ValueError(f"token {ch!r} is not in the vocabulary {ITOS}")
    tokens = [STOI[ch] for ch in args.prompt]
    tokens_array = np.asarray(tokens, dtype=np.int32)
    positions = np.arange(T, dtype=np.int32)
    position_ids = np.arange(T, dtype=np.int32)

    builder = TraceBuilder(model, config)
    source = {
        "upstream": "https://github.com/bbycroft/llm-viz",
        "model_file": "public/gpt-nano-sort-model.json",
        "license": "MIT",
        "copyright": "Copyright (c) 2023-2026 Brendan Bycroft",
        "reference": "src/llm/wasm/gpt_model.odin",
    }

    # Register parameters.
    param_ids = {}
    for name, raw in model.items():
        if name == "config":
            continue
        param_ids[name] = builder.parameter("param." + name, raw)

    # The layer norm helper uses a placeholder node input that must be known by
    # the caller. Keep a small wrapper that does the real trace node creation.
    def add_ln(node_id: str, input_id: str, x: np.ndarray, prefix: str, label: str,
               section: str, layer: int) -> tuple[str, np.ndarray]:
        gamma = decode_parameter(model, f"transformer.h.{layer}.{prefix}.weight")
        beta = decode_parameter(model, f"transformer.h.{layer}.{prefix}.bias")
        mean = x.mean(axis=-1, keepdims=True)
        variance = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        normalized = (x - mean) / np.sqrt(variance + 1e-5)
        out = normalized * gamma + beta
        mean_id = builder.tensor(node_id + ".mean", mean.squeeze(-1), label=label + " mean")
        variance_id = builder.tensor(node_id + ".variance", variance.squeeze(-1), label=label + " variance")
        out_id = builder.tensor(node_id + ".out", out, label=label + " output")
        builder.node(
            node_id, "layernorm", label, [input_id], out_id, section, layer,
            {
                "epsilon": 1e-5,
                "normalized_shape": [C],
                "weight": param_ids[f"transformer.h.{layer}.{prefix}.weight"],
                "bias": param_ids[f"transformer.h.{layer}.{prefix}.bias"],
                "mean_tensor": mean_id,
                "variance_tensor": variance_id,
            },
        )
        return out_id, out

    def add_linear(node_id: str, input_id: str, x: np.ndarray, weight_name: str, bias_name: str | None,
                   label: str, attrs: dict, section: str, layer: int) -> tuple[str, np.ndarray]:
        weight = decode_parameter(model, weight_name)
        out = x @ weight.T
        if bias_name:
            out = out + decode_parameter(model, bias_name)
        out_id = builder.tensor(node_id + ".out", out, label=label + " output")
        node_attrs = {
            "weight": param_ids[weight_name],
            "weight_layout": "out_features,in_features",
            "input_features": int(weight.shape[1]),
            "output_features": int(weight.shape[0]),
            **attrs,
        }
        if bias_name:
            node_attrs["bias"] = param_ids[bias_name]
        builder.node(node_id, "linear", label, [input_id], out_id, section, layer, node_attrs)
        return out_id, out

    # Embeddings.
    input_id = builder.tensor("input.tokens", tokens_array, role="input", label="Input tokens")
    position_id = builder.tensor("input.positions", position_ids, role="input", label="Positions")
    wte = decode_parameter(model, "transformer.wte.weight")
    wpe = decode_parameter(model, "transformer.wpe.weight")
    tok_embed = wte[tokens_array]
    pos_embed = wpe[position_ids]
    tok_embed_id = builder.tensor("embed.token", tok_embed, label="Token embeddings")
    pos_embed_id = builder.tensor("embed.position", pos_embed, label="Position embeddings")
    builder.node(
        "embed.token_lookup", "embedding_lookup", "Token embedding lookup",
        [input_id], tok_embed_id, "embedding", -1,
        {"weight": param_ids["transformer.wte.weight"], "vocab_size": vocab, "embedding_dim": C},
    )
    builder.node(
        "embed.position_lookup", "embedding_lookup", "Position embedding lookup",
        [position_id], pos_embed_id, "embedding", -1,
        {"weight": param_ids["transformer.wpe.weight"], "block_size": int(config["block_size"]), "embedding_dim": C},
    )
    embed_out = tok_embed + pos_embed
    embed_out_id = builder.tensor("embed.output", embed_out, label="Embedding output")
    builder.node(
        "embed.add", "add", "Embedding add",
        [tok_embed_id, pos_embed_id], embed_out_id, "embedding", -1,
        {"operation": "token_embedding + position_embedding"},
    )

    prev = embed_out
    prev_id = embed_out_id
    for layer_index in range(n_layers):
        p = f"transformer.h.{layer_index}"
        section_layer = layer_index
        ln1_out_id, ln1_out = add_ln(f"L{layer_index}.attn.ln1", prev_id, prev, "ln_1", f"Layer {layer_index + 1} · LayerNorm 1", "attention", section_layer)
        qkv_id, qkv = add_linear(
            f"L{layer_index}.attn.qkv", ln1_out_id, ln1_out, f"{p}.attn.c_attn.weight", f"{p}.attn.c_attn.bias",
            f"Layer {layer_index + 1} · QKV projection", {"operation": "X @ W_QKVᵀ + b_QKV"}, "attention", section_layer,
        )
        # The linear input link points at the normalized tensor; add it after the
        # tensor exists (the node helper above uses a placeholder for readability).
        q_tensor = qkv[:, :C]
        k_tensor = qkv[:, C:2 * C]
        v_tensor = qkv[:, 2 * C:3 * C]
        q_id = builder.tensor(f"L{layer_index}.attn.q", q_tensor, label=f"Layer {layer_index + 1} Q")
        k_id = builder.tensor(f"L{layer_index}.attn.k", k_tensor, label=f"Layer {layer_index + 1} K")
        v_id = builder.tensor(f"L{layer_index}.attn.v", v_tensor, label=f"Layer {layer_index + 1} V")
        builder.node(f"L{layer_index}.attn.q_slice", "slice", f"Layer {layer_index + 1} · Q slice", [qkv_id], q_id, "attention", section_layer, {"axis": 1, "start": 0, "stop": C})
        builder.node(f"L{layer_index}.attn.k_slice", "slice", f"Layer {layer_index + 1} · K slice", [qkv_id], k_id, "attention", section_layer, {"axis": 1, "start": C, "stop": 2 * C})
        builder.node(f"L{layer_index}.attn.v_slice", "slice", f"Layer {layer_index + 1} · V slice", [qkv_id], v_id, "attention", section_layer, {"axis": 1, "start": 2 * C, "stop": 3 * C})

        q_heads = q_tensor.reshape(T, H, A).transpose(1, 0, 2)
        k_heads = k_tensor.reshape(T, H, A).transpose(1, 0, 2)
        v_heads = v_tensor.reshape(T, H, A).transpose(1, 0, 2)
        qh_id = builder.tensor(f"L{layer_index}.attn.q_heads", q_heads, label=f"Layer {layer_index + 1} Q heads")
        kh_id = builder.tensor(f"L{layer_index}.attn.k_heads", k_heads, label=f"Layer {layer_index + 1} K heads")
        vh_id = builder.tensor(f"L{layer_index}.attn.v_heads", v_heads, label=f"Layer {layer_index + 1} V heads")
        builder.node(f"L{layer_index}.attn.q_reshape", "reshape_heads", f"Layer {layer_index + 1} · Q heads", [q_id], qh_id, "attention", section_layer, {"heads": H, "head_dim": A, "layout": "heads,seq,head_dim"})
        builder.node(f"L{layer_index}.attn.k_reshape", "reshape_heads", f"Layer {layer_index + 1} · K heads", [k_id], kh_id, "attention", section_layer, {"heads": H, "head_dim": A, "layout": "heads,seq,head_dim"})
        builder.node(f"L{layer_index}.attn.v_reshape", "reshape_heads", f"Layer {layer_index + 1} · V heads", [v_id], vh_id, "attention", section_layer, {"heads": H, "head_dim": A, "layout": "heads,seq,head_dim"})

        raw_scores = np.einsum("htd,hsd->hts", q_heads, k_heads)
        raw_id = builder.tensor(f"L{layer_index}.attn.qk_dot", raw_scores, label=f"Layer {layer_index + 1} QK dot products")
        builder.node(f"L{layer_index}.attn.qk_dot", "qk_dot", f"Layer {layer_index + 1} · QKᵀ dot products", [qh_id, kh_id], raw_id, "attention", section_layer, {"head_dim": A, "operation": "Q_h @ K_hᵀ"})

        scale = 1.0 / math.sqrt(A)
        scaled_scores = raw_scores * scale
        scaled_id = builder.tensor(f"L{layer_index}.attn.scaled", scaled_scores, label=f"Layer {layer_index + 1} scaled scores")
        builder.node(f"L{layer_index}.attn.scale", "scale", f"Layer {layer_index + 1} · Scale 1/√d", [raw_id], scaled_id, "attention", section_layer, {"factor": scale, "head_dim": A})

        mask = np.tril(np.ones((T, T), dtype=bool))
        mask_id = builder.tensor(f"L{layer_index}.attn.mask", mask.astype(np.int32), role="activation", label=f"Layer {layer_index + 1} causal mask")
        masked_scores = np.where(mask[None, :, :], scaled_scores, -1e9)
        masked_id = builder.tensor(f"L{layer_index}.attn.masked", masked_scores, label=f"Layer {layer_index + 1} masked scores")
        builder.node(f"L{layer_index}.attn.causal_mask", "causal_mask", f"Layer {layer_index + 1} · Causal mask", [scaled_id, mask_id], masked_id, "attention", section_layer, {"masked_value": -1e9, "mask_tensor": mask_id})

        shifted = masked_scores - masked_scores.max(axis=-1, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / exp_scores.sum(axis=-1, keepdims=True)
        probs_id = builder.tensor(f"L{layer_index}.attn.probs", probs, label=f"Layer {layer_index + 1} attention probabilities")
        builder.node(f"L{layer_index}.attn.softmax", "softmax", f"Layer {layer_index + 1} · Attention softmax", [masked_id], probs_id, "attention", section_layer, {"axis": -1, "normalization": "exp(x - max) / sum(exp(x - max))"})

        weighted = np.einsum("hts,hsd->htd", probs, v_heads)
        weighted_id = builder.tensor(f"L{layer_index}.attn.weighted_values", weighted, label=f"Layer {layer_index + 1} weighted values")
        builder.node(f"L{layer_index}.attn.weighted_values", "weighted_values", f"Layer {layer_index + 1} · A · V", [probs_id, vh_id], weighted_id, "attention", section_layer, {"operation": "attention_probabilities @ V_h"})

        concat = weighted.transpose(1, 0, 2).reshape(T, C)
        concat_id = builder.tensor(f"L{layer_index}.attn.concat", concat, label=f"Layer {layer_index + 1} concatenated heads")
        builder.node(f"L{layer_index}.attn.concat_heads", "concat_heads", f"Layer {layer_index + 1} · Concat heads", [weighted_id], concat_id, "attention", section_layer, {"heads": H, "head_dim": A, "output_dim": C})

        proj_id, proj = add_linear(
            f"L{layer_index}.attn.proj", concat_id, concat, f"{p}.attn.c_proj.weight", f"{p}.attn.c_proj.bias",
            f"Layer {layer_index + 1} · Attention output projection", {"operation": "concat_heads @ W_Oᵀ + b_O"}, "attention", section_layer,
        )
        attn_residual = prev + proj
        attn_residual_id = builder.tensor(f"L{layer_index}.attn.residual", attn_residual, label=f"Layer {layer_index + 1} attention residual")
        builder.node(f"L{layer_index}.attn.residual_add", "residual_add", f"Layer {layer_index + 1} · Attention residual", [prev_id, proj_id], attn_residual_id, "attention", section_layer, {"operation": "residual_stream + attention_output"})

        ln2_out_id, ln2_out = add_ln(f"L{layer_index}.mlp.ln2", attn_residual_id, attn_residual, "ln_2", f"Layer {layer_index + 1} · LayerNorm 2", "mlp", section_layer)
        fc_id, fc = add_linear(
            f"L{layer_index}.mlp.fc", ln2_out_id, ln2_out, f"{p}.mlp.c_fc.weight", f"{p}.mlp.c_fc.bias",
            f"Layer {layer_index + 1} · MLP up", {"operation": "X @ W_fcᵀ + b_fc"}, "mlp", section_layer,
        )
        # Replace the linear node's placeholder input with the actual normalized tensor.
        gelu = 0.5 * fc * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (fc + 0.044715 * fc ** 3)))
        gelu_id = builder.tensor(f"L{layer_index}.mlp.gelu", gelu, label=f"Layer {layer_index + 1} GELU activation")
        builder.node(f"L{layer_index}.mlp.gelu_op", "gelu", f"Layer {layer_index + 1} · GELU", [fc_id], gelu_id, "mlp", section_layer, {"approximation": "tanh", "formula": "0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))"})

        mlp_proj_id, mlp_proj = add_linear(
            f"L{layer_index}.mlp.proj", gelu_id, gelu, f"{p}.mlp.c_proj.weight", f"{p}.mlp.c_proj.bias",
            f"Layer {layer_index + 1} · MLP down", {"operation": "activation @ W_downᵀ + b_down"}, "mlp", section_layer,
        )
        mlp_residual = attn_residual + mlp_proj
        mlp_residual_id = builder.tensor(f"L{layer_index}.mlp.residual", mlp_residual, label=f"Layer {layer_index + 1} MLP residual")
        builder.node(f"L{layer_index}.mlp.residual_add", "residual_add", f"Layer {layer_index + 1} · MLP residual", [attn_residual_id, mlp_proj_id], mlp_residual_id, "mlp", section_layer, {"operation": "attention_residual + mlp_output"})

        prev = mlp_residual
        prev_id = mlp_residual_id

    # Final norm / head / softmax.
    gamma_f = decode_parameter(model, "transformer.ln_f.weight")
    beta_f = decode_parameter(model, "transformer.ln_f.bias")
    mean_f = prev.mean(axis=-1, keepdims=True)
    var_f = ((prev - mean_f) ** 2).mean(axis=-1, keepdims=True)
    norm_f = (prev - mean_f) / np.sqrt(var_f + 1e-5) * gamma_f + beta_f
    mean_f_id = builder.tensor("final.ln.mean", mean_f.squeeze(-1), label="Final LayerNorm mean")
    var_f_id = builder.tensor("final.ln.variance", var_f.squeeze(-1), label="Final LayerNorm variance")
    norm_f_id = builder.tensor("final.ln.out", norm_f, label="Final LayerNorm output")
    builder.node("final.ln", "layernorm", "Final LayerNorm", [prev_id], norm_f_id, "output", -1, {
        "epsilon": 1e-5,
        "normalized_shape": [C],
        "weight": param_ids["transformer.ln_f.weight"],
        "bias": param_ids["transformer.ln_f.bias"],
        "mean_tensor": mean_f_id,
        "variance_tensor": var_f_id,
    })

    lm_head = decode_parameter(model, "lm_head.weight")
    logits = norm_f @ lm_head.T
    logits_id = builder.tensor("final.logits", logits, label="Logits")
    builder.node("final.lm_head", "linear", "LM head", [norm_f_id], logits_id, "output", -1, {
        "weight": param_ids["lm_head.weight"],
        "weight_layout": "vocab,hidden",
        "input_features": C,
        "output_features": vocab,
        "operation": "X @ W_vocabᵀ",
    })

    shifted_logits = logits - logits.max(axis=-1, keepdims=True)
    exp_logits = np.exp(shifted_logits)
    probs = exp_logits / exp_logits.sum(axis=-1, keepdims=True)
    probs_id = builder.tensor("final.probs", probs, label="Output probabilities")
    builder.node("final.softmax", "softmax", "Output softmax", [logits_id], probs_id, "output", -1, {"axis": -1})

    argmax_tokens = probs.argmax(axis=-1).astype(np.int32)
    argmax_id = builder.tensor("final.argmax", argmax_tokens, label="Argmax tokens")
    builder.node("final.argmax", "argmax", "Argmax", [probs_id], argmax_id, "output", -1, {"axis": -1})

    last_id = int(argmax_tokens[-1])
    output = {
        "logits_tensor": logits_id,
        "probabilities_tensor": probs_id,
        "argmax_tensor": argmax_id,
        "last_token_id": last_id,
        "last_token": ITOS[last_id],
        "last_token_probability": float(probs[-1, last_id]),
        "token_probabilities": [float(v) for v in probs[-1]],
        "next_token": ITOS[last_id],
        "generated_tokens": [ITOS[int(i)] for i in argmax_tokens],
    }

    trace = builder.finalize(args.prompt, tokens, output, source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(trace, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"wrote {args.out}")
    print(f"model: {config}")
    print(f"prompt: {args.prompt} tokens={tokens}")
    print(f"nodes={len(builder.nodes)} edges={len(builder.edges)} tensors={len(builder.tensors)}")
    print(f"prediction: {output['last_token']} p={output['last_token_probability']:.6f} probs={output['token_probabilities']}")
    print(f"file size: {args.out.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
