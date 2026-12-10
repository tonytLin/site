#!/usr/bin/env python3
"""Generate a static Mamba-2 (State Space Duality / SSD) data-flow skeleton."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "tools/llm/assets/skeletons/mamba-2.json"

T = 8
HIDDEN = 2048
LAYERS = 24
EXPAND = 2
D_INNER = HIDDEN * EXPAND  # 4096
HEAD_DIM = 64
N_HEADS = D_INNER // HEAD_DIM  # 64
D_STATE = 128
N_GROUPS = 1
D_CONV = 4
CONV_DIM = D_INNER + 2 * N_GROUPS * D_STATE  # 4096 + 256 = 4352
IN_PROJ_DIM = D_INNER + CONV_DIM + N_HEADS   # 4096 + 4352 + 64 = 8512
VOCAB = 50288
CHUNK_SIZE = 256


class Builder:
    def __init__(self):
        self.tensors: dict[str, dict] = {}
        self.nodes: list[dict] = []
        self.edges: list[dict] = []
        self.producers: dict[str, str] = {}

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
                self.edges.append({"from": self.producers[tensor_id], "to": node_id, "tensor": tensor_id, "kind": "data"})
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
               name: str, section: str, layer: int, out_id: str):
        in_shape = list(self.tensors[x_id]["shape"])
        weight = self.param(name, [out_features, in_features])
        out = self.add_tensor(out_id, in_shape[:-1] + [out_features], label=label)
        self.node(node_id, "linear", label, [x_id], out, section, layer, {
            "weight": weight,
            "input_features": in_features,
            "output_features": out_features,
            "operation": "X @ Wᵀ",
        })
        return out

    def rmsnorm(self, node_id: str, label: str, x_id: str, dim: int, name: str,
                section: str, layer: int, out_id: str):
        in_shape = list(self.tensors[x_id]["shape"])
        weight = self.param(name, [dim])
        out = self.add_tensor(out_id, in_shape, label=label)
        self.node(node_id, "rmsnorm", label, [x_id], out, section, layer, {
            "weight": weight,
            "epsilon": 1e-5,
            "operation": "x / rms(x) * weight",
        })
        return out


def main():
    b = Builder()

    # Embedding
    tok_weight = b.param("backbone.embeddings.weight", [VOCAB, HIDDEN])
    tokens = b.add_tensor("input.tokens", [T], "input", "Token ids")
    embed = b.add_tensor("embed.output", [T, HIDDEN], "activation", "Token embedding")
    b.node("embed.lookup", "embedding_lookup", "Token embedding", [tokens], embed, "embedding", -1, {
        "weight": tok_weight,
        "vocab_size": VOCAB,
        "embedding_dim": HIDDEN,
    })

    # Representative Mamba-2 SSD block (section: "ssm", layer: 0)
    prefix = "L0"
    normed = b.rmsnorm(f"{prefix}.norm", "Pre-SSM RMSNorm", embed, HIDDEN,
                       "backbone.layers.0.norm.weight", "ssm", 0, f"{prefix}.norm_out")

    # Parallel input projection -> Z (gate), XBC (conv input), dt (discretization step)
    zxbcdt = b.linear(f"{prefix}.in_proj", "SSM in projection", normed, IN_PROJ_DIM, HIDDEN,
                      "backbone.layers.0.mixer.in_proj.weight", "ssm", 0, f"{prefix}.zxbcdt")

    z = b.add_tensor(f"{prefix}.z", [T, D_INNER], "activation", "Gate Z")
    b.node(f"{prefix}.z_slice", "slice", "Z gate slice", [zxbcdt], z, "ssm", 0, {
        "start": 0, "stop": D_INNER,
    })
    xbc = b.add_tensor(f"{prefix}.xbc", [T, CONV_DIM], "activation", "X, B, C stream")
    b.node(f"{prefix}.xbc_slice", "slice", "X/B/C slice", [zxbcdt], xbc, "ssm", 0, {
        "start": D_INNER, "stop": D_INNER + CONV_DIM,
    })
    dt = b.add_tensor(f"{prefix}.dt", [T, N_HEADS], "activation", "Step size Δt")
    b.node(f"{prefix}.dt_slice", "slice", "Δt slice", [zxbcdt], dt, "ssm", 0, {
        "start": D_INNER + CONV_DIM, "stop": IN_PROJ_DIM,
    })

    # Causal depthwise Conv1D + SiLU on [X, B, C]
    conv_w = b.param("backbone.layers.0.mixer.conv1d.weight", [CONV_DIM, 1, D_CONV])
    xbc_conv = b.add_tensor(f"{prefix}.xbc_conv", [T, CONV_DIM], "activation", "Causal Conv1D output")
    b.node(f"{prefix}.conv1d", "conv1d", "Causal Conv1D", [xbc], xbc_conv, "ssm", 0, {
        "weight": conv_w,
        "kernel_size": D_CONV,
        "groups": CONV_DIM,
        "stride": 1,
        "padding": D_CONV - 1,
        "causal": True,
    })
    xbc_act = b.add_tensor(f"{prefix}.xbc_silu", [T, CONV_DIM], "activation", "SiLU(Conv1D)")
    b.node(f"{prefix}.conv_silu", "silu", "SiLU", [xbc_conv], xbc_act, "ssm", 0, {})

    # Split activated stream into X, B, C
    x_ssm = b.add_tensor(f"{prefix}.x", [T, D_INNER], "activation", "SSM input X")
    b.node(f"{prefix}.x_slice", "slice", "X slice", [xbc_act], x_ssm, "ssm", 0, {
        "start": 0, "stop": D_INNER,
    })
    b_ssm = b.add_tensor(f"{prefix}.b", [T, N_GROUPS * D_STATE], "activation", "SSM input matrix B")
    b.node(f"{prefix}.b_slice", "slice", "B slice", [xbc_act], b_ssm, "ssm", 0, {
        "start": D_INNER, "stop": D_INNER + N_GROUPS * D_STATE,
    })
    c_ssm = b.add_tensor(f"{prefix}.c", [T, N_GROUPS * D_STATE], "activation", "SSM output matrix C")
    b.node(f"{prefix}.c_slice", "slice", "C slice", [xbc_act], c_ssm, "ssm", 0, {
        "start": D_INNER + N_GROUPS * D_STATE, "stop": CONV_DIM,
    })

    # Selective State Space Duality (SSD) scan
    a_log = b.param("backbone.layers.0.mixer.A_log", [N_HEADS])
    y_ssm = b.add_tensor(f"{prefix}.ssm_y", [T, D_INNER], "activation", "SSD scan output Y")
    b.node(f"{prefix}.ssm_scan", "ssm_scan", "SSD selective scan", [x_ssm, b_ssm, c_ssm, dt], y_ssm, "ssm", 0, {
        "weight": a_log,
        "n_heads": N_HEADS,
        "head_dim": HEAD_DIM,
        "d_state": D_STATE,
        "n_groups": N_GROUPS,
        "chunk_size": CHUNK_SIZE,
    })

    # Gated RMSNorm: RMSNorm(Y * SiLU(Z))
    z_act = b.add_tensor(f"{prefix}.z_silu", [T, D_INNER], "activation", "SiLU(Z)")
    b.node(f"{prefix}.z_silu_op", "silu", "Gate SiLU", [z], z_act, "ssm", 0, {})
    gated = b.add_tensor(f"{prefix}.gated", [T, D_INNER], "activation", "Y × SiLU(Z)")
    b.node(f"{prefix}.gate_mul", "multiply", "Gated Y × Z", [y_ssm, z_act], gated, "ssm", 0, {})
    normed_y = b.rmsnorm(f"{prefix}.gated_norm", "Gated RMSNorm", gated, D_INNER,
                         "backbone.layers.0.mixer.norm.weight", "ssm", 0, f"{prefix}.gated_norm_out")

    # Output projection + residual add
    ssm_out = b.linear(f"{prefix}.out_proj", "SSM out projection", normed_y, HIDDEN, D_INNER,
                       "backbone.layers.0.mixer.out_proj.weight", "ssm", 0, f"{prefix}.out")
    res_out = b.add_tensor(f"{prefix}.residual", [T, HIDDEN], "activation", "SSM block residual")
    b.node(f"{prefix}.residual_add", "residual_add", "SSM residual", [embed, ssm_out], res_out, "ssm", 0, {})

    # Output head
    final_norm = b.rmsnorm("final.norm", "Final RMSNorm", res_out, HIDDEN,
                           "backbone.norm_f.weight", "output", -1, "final.norm_out")
    b.linear("final.lm_head", "LM head", final_norm, VOCAB, HIDDEN,
             "lm_head.weight", "output", -1, "final.logits")

    layer_schedule = [
        {"layer": i, "attention": "ssm", "kv": "none", "engram": False}
        for i in range(LAYERS)
    ]

    skeleton = {
        "schema_version": "0.1.0",
        "format": "llm-dataflow-skeleton",
        "mode": "structure",
        "model": {
            "id": "mamba-2",
            "name": "Mamba-2 SSM",
            "architecture": "mamba2",
            "config": {
                "model_type": "mamba2",
                "hidden_size": HIDDEN,
                "num_hidden_layers": LAYERS,
                "state_size": D_STATE,
                "expand": EXPAND,
                "num_heads": N_HEADS,
                "head_dim": HEAD_DIM,
                "n_groups": N_GROUPS,
                "conv_kernel": D_CONV,
                "chunk_size": CHUNK_SIZE,
                "vocab_size": VOCAB,
            },
            "layer_mode": "representative",
            "layer_labels": {
                "0": "Mamba-2 SSM",
            },
            "layer_schedule": layer_schedule,
            "layer_details": {
                "0": {"attention": "ssm", "kv": "none", "engram": False},
            },
            "layer_map_title": "24-layer forward order",
            "layer_map_subtitle": "Pure State Space Duality (SSD) · O(T) linear recurrence · no attention or KV cache",
            "card_lines": [
                "24 SSM layers · hidden 2,048 · expand 2× (4,096)",
                "64 SSD heads × 64 dim · state size N = 128",
                "Causal Conv1D (k=4) → SSD scan → Gated RMSNorm",
                "O(T) sequence scaling · constant-size recurrent state",
            ],
            "precision": "float32",
            "batch_size": 1,
            "sequence_length": T,
            "source": {
                "architecture": "mamba2",
                "note": "Static representative Mamba-2 State Space Duality (SSD) skeleton; 24 identical SSM layers.",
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
            "desc": "Representative Mamba-2 SSM architecture: parallel in_proj (Z, X/B/C, Δt), causal depthwise Conv1D, SiLU, Selective State Space Duality (SSD) scan, gated RMSNorm, and output projection across 24 layers.",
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
