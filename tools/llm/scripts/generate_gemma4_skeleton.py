#!/usr/bin/env python3
"""Generate a static Gemma 4 E4B data-flow skeleton (no weights, no values)."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "tools/llm/assets/skeletons/gemma-4-e4b.json"

T = 8
HIDDEN = 2560
LAYERS = 42
Q_HEADS = 8
KV_HEADS = 2
SLIDING_HEAD = 256
GLOBAL_HEAD = 512
INTERMEDIATE = 10240
SHARED_INTERMEDIATE = 12288
VOCAB = 262144
PLE_DIM = 256
SLIDING_WINDOW = 512


class Builder:
    def __init__(self):
        self.tensors: dict[str, dict] = {}
        self.nodes: list[dict] = []
        self.edges: list[dict] = []
        self.producers: dict[str, str] = {}
        self.params: dict[str, str] = {}

    def add_tensor(self, tensor_id: str, shape: list[int], role: str = "activation", label: str | None = None):
        self.tensors[tensor_id] = {
            "id": tensor_id,
            "label": label or tensor_id,
            "shape": shape,
            "dtype": "float32",
            "role": role,
        }
        return tensor_id

    def param(self, name: str, shape: list[int]):
        tensor_id = "param." + name
        if tensor_id not in self.tensors:
            self.add_tensor(tensor_id, shape, "parameter", name)
        return tensor_id

    def node(self, node_id: str, op: str, label: str, inputs: list[str], output: str,
             section: str, layer: int, attrs: dict | None = None):
        for tensor_id in inputs:
            if tensor_id in self.producers:
                self.edges.append({"from": self.producers[tensor_id], "to": node_id, "tensor": tensor_id})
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

    def linear(self, node_id: str, label: str, x_id: str, out_features: int, in_features: int,
               name: str, section: str, layer: int, out_id: str, batch: int = T):
        weight = self.param(name, [out_features, in_features])
        out = self.add_tensor(out_id, [batch, out_features])
        self.node(node_id, "linear", label, [x_id], out, section, layer, {
            "weight": weight,
            "input_features": in_features,
            "output_features": out_features,
            "operation": "X @ Wᵀ",
        })
        return out

    def rmsnorm(self, node_id: str, label: str, x_id: str, dim: int, name: str,
                section: str, layer: int, out_id: str):
        weight = self.param(name, [dim])
        out = self.add_tensor(out_id, [T, dim])
        self.node(node_id, "rmsnorm", label, [x_id], out, section, layer, {
            "weight": weight,
            "epsilon": 1e-6,
            "operation": "x / rms(x) * weight",
        })
        return out


def main():
    b = Builder()

    # Embedding
    tok_weight = b.param("model.embed_tokens.weight", [VOCAB, HIDDEN])
    tokens = b.add_tensor("input.tokens", [T], "input", "Token ids")
    embed = b.add_tensor("embed.output", [T, HIDDEN], "activation", "Embedding")
    b.node("embed.lookup", "embedding_lookup", "Token embedding", [tokens], embed, "embedding", -1, {
        "weight": tok_weight,
        "vocab_size": VOCAB,
        "embedding_dim": HIDDEN,
    })

    variant_specs = [
        ("sliding", "Sliding attention", 0, SLIDING_HEAD, INTERMEDIATE, False),
        ("full", "Full attention", 1, GLOBAL_HEAD, INTERMEDIATE, False),
        ("shared_sliding", "Shared sliding · Q-only", 2, SLIDING_HEAD, SHARED_INTERMEDIATE, True),
        ("shared_full", "Shared full · Q-only", 3, GLOBAL_HEAD, SHARED_INTERMEDIATE, True),
    ]

    for kind, label, layer, head_dim, intermediate, shared_kv in variant_specs:
        prefix = f"L{layer}"
        is_full = kind in ("full", "shared_full")
        if kind == "sliding":
            residual_id = embed
        else:
            residual_id = b.add_tensor(f"{prefix}.input", [T, HIDDEN], "input", f"{label} residual input")
            b.node(f"{prefix}.input_node", "input", f"{label} residual in", [], residual_id, "attention", layer, {})

        q_dim = Q_HEADS * head_dim
        kv_dim = KV_HEADS * head_dim
        pre_attn = b.rmsnorm(f"{prefix}.pre_attn_norm", "Pre-attn RMSNorm", residual_id, HIDDEN,
                             f"model.layers.{layer}.input_layernorm.weight", "attention", layer,
                             f"{prefix}.pre_attn")
        q = b.linear(f"{prefix}.q_proj", "Q projection", pre_attn, q_dim, HIDDEN,
                     f"model.layers.{layer}.self_attn.q_proj.weight", "attention", layer,
                     f"{prefix}.q")
        if shared_kv:
            k = b.add_tensor(f"{prefix}.k_cache", [T, KV_HEADS, head_dim], "input", "Shared K")
            v = b.add_tensor(f"{prefix}.v_cache", [T, KV_HEADS, head_dim], "input", "Shared V")
            b.node(f"{prefix}.k_read", "cache_read", "Shared K", [], k, "attention", layer, {"heads": KV_HEADS, "head_axis": 1, "head_dim": head_dim})
            b.node(f"{prefix}.v_read", "cache_read", "Shared V", [], v, "attention", layer, {"heads": KV_HEADS, "head_axis": 1, "head_dim": head_dim})
            k_flat = k
            v_flat = v
        else:
            k_flat = b.linear(f"{prefix}.k_proj", "K projection", pre_attn, kv_dim, HIDDEN,
                              f"model.layers.{layer}.self_attn.k_proj.weight", "attention", layer,
                              f"{prefix}.k")
            v_flat = b.linear(f"{prefix}.v_proj", "V projection", pre_attn, kv_dim, HIDDEN,
                              f"model.layers.{layer}.self_attn.v_proj.weight", "attention", layer,
                              f"{prefix}.v")

        q_norm = b.rmsnorm(f"{prefix}.q_norm", "Q RMSNorm", q, q_dim,
                           f"model.layers.{layer}.self_attn.q_norm.weight", "attention", layer,
                           f"{prefix}.q_norm")
        q_rot = b.add_tensor(f"{prefix}.q_rope", [T, q_dim], "activation", "Q after RoPE")
        b.node(f"{prefix}.q_rope_op", "rope", "Q RoPE", [q_norm], q_rot, "attention", layer, {
            "theta": 1000000.0 if is_full else 10000.0,
            "partial_rotary_factor": 0.25 if is_full else 1.0,
        })

        if shared_kv:
            # K/V are already projected, normalized, and rotated by the producer
            # layer. A Q-only layer reads the shared cache directly.
            k_rot = k_flat
            v_norm = v_flat
        else:
            k_norm = b.rmsnorm(f"{prefix}.k_norm", "K RMSNorm", k_flat, kv_dim,
                               f"model.layers.{layer}.self_attn.k_norm.weight", "attention", layer,
                               f"{prefix}.k_norm")
            v_norm = b.rmsnorm(f"{prefix}.v_norm", "V RMSNorm", v_flat, kv_dim,
                               f"model.layers.{layer}.self_attn.v_norm.weight", "attention", layer,
                               f"{prefix}.v_norm")
            k_rot = b.add_tensor(f"{prefix}.k_rope", [T, kv_dim], "activation", "K after RoPE")
            b.node(f"{prefix}.k_rope_op", "rope", "K RoPE", [k_norm], k_rot, "attention", layer, {
                "theta": 1000000.0 if is_full else 10000.0,
                "partial_rotary_factor": 0.25 if is_full else 1.0,
            })

        q_heads = b.add_tensor(f"{prefix}.q_heads", [Q_HEADS, T, head_dim], "activation", "Q heads")
        k_heads = b.add_tensor(f"{prefix}.k_heads", [KV_HEADS, T, head_dim], "activation", "K heads")
        v_heads = b.add_tensor(f"{prefix}.v_heads", [KV_HEADS, T, head_dim], "activation", "V heads")
        b.node(f"{prefix}.q_reshape", "reshape_heads", "Q heads", [q_rot], q_heads, "attention", layer,
               {"heads": Q_HEADS, "head_dim": head_dim})
        b.node(f"{prefix}.k_reshape", "reshape_heads", "K heads", [k_rot], k_heads, "attention", layer,
               {"heads": KV_HEADS, "head_dim": head_dim})
        b.node(f"{prefix}.v_reshape", "reshape_heads", "V heads", [v_norm], v_heads, "attention", layer,
               {"heads": KV_HEADS, "head_dim": head_dim})

        k_exp = b.add_tensor(f"{prefix}.k_expanded", [Q_HEADS, T, head_dim], "activation", "K repeated for GQA")
        v_exp = b.add_tensor(f"{prefix}.v_expanded", [Q_HEADS, T, head_dim], "activation", "V repeated for GQA")
        b.node(f"{prefix}.k_repeat", "repeat_kv", "Repeat K heads", [k_heads], k_exp, "attention", layer,
               {"groups": Q_HEADS // KV_HEADS})
        b.node(f"{prefix}.v_repeat", "repeat_kv", "Repeat V heads", [v_heads], v_exp, "attention", layer,
               {"groups": Q_HEADS // KV_HEADS})

        scores = b.add_tensor(f"{prefix}.scores", [Q_HEADS, T, T], "activation", "QK scores")
        b.node(f"{prefix}.qk_dot", "qk_dot", "QKᵀ", [q_heads, k_exp], scores, "attention", layer,
               {"head_dim": head_dim})
        scaled = b.add_tensor(f"{prefix}.scores_scaled", [Q_HEADS, T, T], "activation", "Scaled scores")
        b.node(f"{prefix}.scale", "scale", "Scale 1/√d", [scores], scaled, "attention", layer,
               {"factor": 1.0 / (head_dim ** 0.5)})
        masked = b.add_tensor(f"{prefix}.scores_masked", [Q_HEADS, T, T], "activation", "Masked scores")
        b.node(f"{prefix}.mask", "causal_mask", "Sliding mask" if not is_full else "Causal mask",
               [scaled], masked, "attention", layer,
               {"sliding_window": SLIDING_WINDOW if not is_full else None})
        probs = b.add_tensor(f"{prefix}.probs", [Q_HEADS, T, T], "activation", "Attention probabilities")
        b.node(f"{prefix}.softmax", "softmax", "Attention softmax", [masked], probs, "attention", layer, {"axis": -1})
        weighted = b.add_tensor(f"{prefix}.weighted", [Q_HEADS, T, head_dim], "activation", "Weighted values")
        b.node(f"{prefix}.weighted_values", "weighted_values", "A · V", [probs, v_exp], weighted, "attention", layer, {})
        concat = b.add_tensor(f"{prefix}.concat", [T, q_dim], "activation", "Concatenated heads")
        b.node(f"{prefix}.concat_heads", "concat_heads", "Concat heads", [weighted], concat, "attention", layer,
               {"heads": Q_HEADS, "head_dim": head_dim})
        attn_out = b.linear(f"{prefix}.o_proj", "Attn output", concat, HIDDEN, q_dim,
                            f"model.layers.{layer}.self_attn.o_proj.weight", "attention", layer,
                            f"{prefix}.attn_out")
        post_attn = b.rmsnorm(f"{prefix}.post_attn_norm", "Post-attn RMSNorm", attn_out, HIDDEN,
                              f"model.layers.{layer}.post_attention_layernorm.weight", "attention", layer,
                              f"{prefix}.post_attn")
        attn_res = b.add_tensor(f"{prefix}.attn_residual", [T, HIDDEN], "activation", "Attention residual")
        b.node(f"{prefix}.attn_residual_add", "residual_add", "Attn residual", [residual_id, post_attn],
               attn_res, "attention", layer, {})
        ple = b.add_tensor(f"{prefix}.ple", [T, HIDDEN], "activation", "Per-layer embedding injection")
        b.node(f"{prefix}.ple_inject", "per_layer_embedding", "PLE inject", [attn_res], ple, "attention", layer,
               {"per_layer_dim": PLE_DIM, "num_layers": LAYERS})
        pre_ffn = b.rmsnorm(f"{prefix}.pre_ffn_norm", "Pre-FFN RMSNorm", ple, HIDDEN,
                            f"model.layers.{layer}.pre_feedforward_layernorm.weight", "mlp", layer,
                            f"{prefix}.pre_ffn")
        gate = b.linear(f"{prefix}.gate_proj", "Gate projection", pre_ffn, intermediate, HIDDEN,
                        f"model.layers.{layer}.mlp.gate_proj.weight", "mlp", layer, f"{prefix}.gate")
        up = b.linear(f"{prefix}.up_proj", "Up projection", pre_ffn, intermediate, HIDDEN,
                      f"model.layers.{layer}.mlp.up_proj.weight", "mlp", layer, f"{prefix}.up")
        gelu = b.add_tensor(f"{prefix}.gelu", [T, intermediate], "activation", "GELU(gate)")
        b.node(f"{prefix}.gelu_op", "gelu", "GELU", [gate], gelu, "mlp", layer,
               {"approximation": "gelu_pytorch_tanh"})
        fused = b.add_tensor(f"{prefix}.fused", [T, intermediate], "activation", "GELU(gate) × up")
        b.node(f"{prefix}.multiply", "multiply", "Gate × up", [gelu, up], fused, "mlp", layer, {})
        down = b.linear(f"{prefix}.down_proj", "Down projection", fused, HIDDEN, intermediate,
                        f"model.layers.{layer}.mlp.down_proj.weight", "mlp", layer, f"{prefix}.down")
        post_ffn = b.rmsnorm(f"{prefix}.post_ffn_norm", "Post-FFN RMSNorm", down, HIDDEN,
                             f"model.layers.{layer}.post_feedforward_layernorm.weight", "mlp", layer,
                             f"{prefix}.post_ffn")
        ffn_res = b.add_tensor(f"{prefix}.ffn_residual", [T, HIDDEN], "activation", "FFN residual")
        b.node(f"{prefix}.ffn_residual_add", "residual_add", "FFN residual", [ple, post_ffn],
               ffn_res, "mlp", layer, {})

    # Output head (no softmax/argmax: skeleton only)
    last = "L3.ffn_residual"
    final_norm = b.rmsnorm("final.norm", "Final RMSNorm", last, HIDDEN,
                           "model.norm.weight", "output", -1, "final.norm.out")
    logits = b.linear("final.lm_head", "LM head", final_norm, VOCAB, HIDDEN,
                      "lm_head.weight", "output", -1, "final.logits")
    capped = b.add_tensor("final.logits_capped", [T, VOCAB], "activation", "Softcapped logits")
    b.node("final.softcap", "softcap", "Logit softcap", [logits], capped, "output", -1,
           {"softcap": 30.0, "formula": "tanh(x / 30) * 30"})

    layer_schedule = []
    for index in range(LAYERS):
        attention = "full" if index % 6 == 5 else "sliding"
        kv = "shared" if index >= LAYERS - 20 else "producer"
        layer_schedule.append({
            "layer": index,
            "attention": attention,
            "kv": kv,
        })

    for source, target, tensor in [
        ("L0.ffn_residual_add", "L1.input_node", "L0.ffn_residual"),
        ("L1.ffn_residual_add", "L2.input_node", "L1.ffn_residual"),
        ("L2.ffn_residual_add", "L3.input_node", "L2.ffn_residual"),
    ]:
        b.edges.append({
            "from": source, "to": target, "tensor": tensor,
            "kind": "residual", "representative": True,
        })
    for source, target, tensor in [
        ("L0.k_reshape", "L2.k_read", "L0.k_heads"),
        ("L0.v_reshape", "L2.v_read", "L0.v_heads"),
        ("L1.k_reshape", "L3.k_read", "L1.k_heads"),
        ("L1.v_reshape", "L3.v_read", "L1.v_heads"),
    ]:
        b.edges.append({
            "from": source, "to": target, "tensor": tensor,
            "kind": "shared_kv", "representative": True,
        })

    skeleton = {
        "schema_version": "0.1.0",
        "format": "llm-dataflow-skeleton",
        "mode": "structure",
        "model": {
            "id": "gemma-4-e4b",
            "name": "Gemma 4 E4B",
            "architecture": "gemma4_text",
            "config": {
                "hidden_size": HIDDEN,
                "num_hidden_layers": LAYERS,
                "num_attention_heads": Q_HEADS,
                "num_key_value_heads": KV_HEADS,
                "head_dim_sliding": SLIDING_HEAD,
                "global_head_dim": GLOBAL_HEAD,
                "intermediate_size": INTERMEDIATE,
                "shared_kv_intermediate_size": SHARED_INTERMEDIATE,
                "vocab_size": VOCAB,
                "sliding_window": SLIDING_WINDOW,
                "num_kv_shared_layers": 20,
                "hidden_size_per_layer_input": PLE_DIM,
                "final_logit_softcapping": 30.0,
            },
            "layer_mode": "representative",
            "layer_labels": {
                "0": "Sliding attention",
                "1": "Full attention",
                "2": "Q-only\nsliding",
                "3": "Q-only\nfull",
            },
            "layer_schedule": layer_schedule,
            "layer_details": {
                "0": {"attention": "sliding", "kv": "producer", "engram": False},
                "1": {"attention": "full", "kv": "producer", "engram": False},
                "2": {"attention": "sliding", "kv": "shared", "engram": False},
                "3": {"attention": "full", "kv": "shared", "engram": False},
            },
            "layer_map_title": "42-layer forward order",
            "layer_map_subtitle": "5 sliding + 1 full · last 20 Q-only shared KV · 3D details are representative",
            "precision": "float32",
            "batch_size": 1,
            "sequence_length": T,
            "source": {
                "architecture": "gemma4_text",
                "note": "Static representative layer skeleton; 42 layers total.",
            },
        },
        "input": {
            "prompt": "",
            "tokens": [0] * T,
            "positions": list(range(T)),
            "batch_size": 1,
            "sequence_length": T,
        },
        "graph": {"nodes": b.nodes, "edges": b.edges},
        "tensors": b.tensors,
        "notes": {
            "mode": "structure-only",
            "desc": "Representative Gemma 4 E4B layers: sliding, full, and KV-shared. No weights, tokenizer, values, heatmaps, or final inference result.",
            "layer_count": LAYERS,
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        json.dump(skeleton, f, indent=2)
        f.write("\n")
    print(f"wrote {OUT}")
    print(f"nodes={len(b.nodes)} edges={len(b.edges)} tensors={len(b.tensors)} size={OUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
