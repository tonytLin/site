#!/usr/bin/env python3
"""Generate a static Amazon Ergo (1.1T / 55B MoE) data-flow skeleton."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "tools/llm/assets/skeletons/amazon-ergo.json"

T = 12
HIDDEN = 8192
LAYERS = 64
Q_HEADS = 64
KV_HEADS = 8
HEAD_DIM = 128
DENSE_FF = 32768
MOE_EXPERTS = 256
ACTIVE_EXPERTS = 8
SHARED_EXPERTS = 1
EXPERT_FF = 4096
VOCAB = 262144
SLIDING_WINDOW = 512
GLOBAL_EVERY_N = 4


class Builder:
    def __init__(self):
        self.tensors: dict[str, dict] = {}
        self.nodes: list[dict] = []
        self.edges: list[dict] = []
        self.producers: dict[str, str] = {}

    def tensor(self, tid: str, shape: list[int], role: str = "activation", label: str | None = None):
        self.tensors[tid] = {"id": tid, "label": label or tid, "shape": shape, "dtype": "bfloat16", "role": role}
        return tid

    def param(self, name: str, shape: list[int], dtype: str = "bfloat16"):
        tid = "param." + name
        if tid not in self.tensors:
            self.tensors[tid] = {"id": tid, "label": name, "shape": shape, "dtype": dtype, "role": "parameter"}
        return tid

    def node(self, nid: str, op: str, label: str, inputs: list[str], output: str,
             section: str, layer: int, attrs: dict | None = None):
        for tid in inputs:
            if tid in self.producers:
                self.edges.append({"from": self.producers[tid], "to": nid, "tensor": tid, "kind": "data"})
        self.nodes.append({
            "id": nid, "op": op, "label": label, "section": section, "layer": layer,
            "inputs": inputs, "output": output, "attrs": attrs or {},
        })
        self.producers[output] = nid
        return output

    def rmsnorm(self, nid: str, label: str, inp: str, dim: int, weight_name: str,
                section: str, layer: int, out_id: str, **extra):
        w = self.param(weight_name, [dim], dtype="float32")
        out = self.tensor(out_id, list(self.tensors[inp]["shape"]), "activation", label)
        return self.node(nid, "rmsnorm", label, [inp], out, section, layer, {"weight": w, "eps": 1e-6, **extra})

    def linear(self, nid: str, label: str, inp: str, out_shape: list[int], w_shape: list[int],
               weight_name: str, section: str, layer: int, out_id: str, dtype: str = "bfloat16", **extra):
        w = self.param(weight_name, w_shape, dtype=dtype)
        out = self.tensor(out_id, out_shape, "activation", label)
        return self.node(nid, "linear", label, [inp], out, section, layer, {"weight": w, "bias": False, **extra})


def build_layer(b: Builder, layer: int, residual: str, is_global: bool, is_dense: bool, label: str) -> str:
    prefix = f"L{layer}"
    if layer > 0:
        in_res = b.tensor(f"{prefix}.input", [T, HIDDEN], "input", f"{label} input")
        in_id = b.node(f"{prefix}.input_node", "input", f"{label} residual in", [], in_res, "attention", layer, {})
        b.edges.append({"from": b.producers[residual], "to": f"{prefix}.input_node", "tensor": residual, "kind": "residual"})
        residual = in_id

    attn_norm = b.rmsnorm(f"{prefix}.pre_attn", "Pre-attn RMSNorm", residual, HIDDEN,
                          f"model.layers.{layer}.input_layernorm.weight", "attention", layer, f"{prefix}.attn_norm")

    q = b.linear(f"{prefix}.q_proj", "Q projection", attn_norm, [T, Q_HEADS * HEAD_DIM], [Q_HEADS * HEAD_DIM, HIDDEN],
                 f"model.layers.{layer}.self_attn.q_proj.weight", "attention", layer, f"{prefix}.q")
    k = b.linear(f"{prefix}.k_proj", "K projection", attn_norm, [T, KV_HEADS * HEAD_DIM], [KV_HEADS * HEAD_DIM, HIDDEN],
                 f"model.layers.{layer}.self_attn.k_proj.weight", "attention", layer, f"{prefix}.k")
    v = b.linear(f"{prefix}.v_proj", "V projection", attn_norm, [T, KV_HEADS * HEAD_DIM], [KV_HEADS * HEAD_DIM, HIDDEN],
                 f"model.layers.{layer}.self_attn.v_proj.weight", "attention", layer, f"{prefix}.v")

    qh = b.tensor(f"{prefix}.q_heads", [Q_HEADS, T, HEAD_DIM], "activation", "Q heads")
    b.node(f"{prefix}.q_reshape", "reshape_heads", "Q heads", [q], qh, "attention", layer, {"heads": Q_HEADS, "head_dim": HEAD_DIM})
    kh = b.tensor(f"{prefix}.k_heads", [KV_HEADS, T, HEAD_DIM], "activation", "K heads")
    b.node(f"{prefix}.k_reshape", "reshape_heads", "K heads", [k], kh, "attention", layer, {"heads": KV_HEADS, "head_dim": HEAD_DIM})
    vh = b.tensor(f"{prefix}.v_heads", [KV_HEADS, T, HEAD_DIM], "activation", "V heads")
    b.node(f"{prefix}.v_reshape", "reshape_heads", "V heads", [v], vh, "attention", layer, {"heads": KV_HEADS, "head_dim": HEAD_DIM})

    qh_n = b.rmsnorm(f"{prefix}.q_norm", "Q RMSNorm", qh, HEAD_DIM,
                     f"model.layers.{layer}.self_attn.q_norm.weight", "attention", layer, f"{prefix}.qh_norm", heads=Q_HEADS, head_dim=HEAD_DIM)
    kh_n = b.rmsnorm(f"{prefix}.k_norm", "K RMSNorm", kh, HEAD_DIM,
                     f"model.layers.{layer}.self_attn.k_norm.weight", "attention", layer, f"{prefix}.kh_norm", heads=KV_HEADS, head_dim=HEAD_DIM)

    if not is_global:
        q_pos = b.tensor(f"{prefix}.q_rope", [Q_HEADS, T, HEAD_DIM], "activation", "Q RoPE")
        b.node(f"{prefix}.q_rope_op", "rope", "Q RoPE", [qh_n], q_pos, "attention", layer, {"heads": Q_HEADS, "head_dim": HEAD_DIM, "theta": 10000})
        k_pos = b.tensor(f"{prefix}.k_rope", [KV_HEADS, T, HEAD_DIM], "activation", "K RoPE")
        b.node(f"{prefix}.k_rope_op", "rope", "K RoPE", [kh_n], k_pos, "attention", layer, {"heads": KV_HEADS, "head_dim": HEAD_DIM, "theta": 10000})
    else:
        q_pos, k_pos = qh_n, kh_n

    k_rep = b.tensor(f"{prefix}.k_rep", [Q_HEADS, T, HEAD_DIM], "activation", "Repeat K heads")
    b.node(f"{prefix}.k_repeat", "repeat_kv", "Repeat K heads", [k_pos], k_rep, "attention", layer, {"heads": Q_HEADS, "kv_heads": KV_HEADS})
    v_rep = b.tensor(f"{prefix}.v_rep", [Q_HEADS, T, HEAD_DIM], "activation", "Repeat V heads")
    b.node(f"{prefix}.v_repeat", "repeat_kv", "Repeat V heads", [vh], v_rep, "attention", layer, {"heads": Q_HEADS, "kv_heads": KV_HEADS})

    scores = b.tensor(f"{prefix}.qk", [Q_HEADS, T, T], "activation", "QKᵀ dot products")
    b.node(f"{prefix}.qk_dot", "qk_dot", "QKᵀ dot products", [q_pos, k_rep], scores, "attention", layer, {"heads": Q_HEADS})
    scaled = b.tensor(f"{prefix}.scale", [Q_HEADS, T, T], "activation", "Scale 1/√d")
    b.node(f"{prefix}.scale_op", "scale", "Scale 1/√d", [scores], scaled, "attention", layer, {"scale": HEAD_DIM ** -0.5, "heads": Q_HEADS})
    masked = b.tensor(f"{prefix}.mask", [Q_HEADS, T, T], "activation", "Mask")
    b.node(f"{prefix}.mask_op", "causal_mask", "Causal mask" if is_global else f"Sliding mask ({SLIDING_WINDOW})",
           [scaled], masked, "attention", layer, {"sliding_window": None if is_global else SLIDING_WINDOW, "heads": Q_HEADS})
    probs = b.tensor(f"{prefix}.probs", [Q_HEADS, T, T], "activation", "Attention softmax")
    b.node(f"{prefix}.softmax_op", "softmax", "Attention softmax", [masked], probs, "attention", layer, {"heads": Q_HEADS})
    ctx = b.tensor(f"{prefix}.av", [Q_HEADS, T, HEAD_DIM], "activation", "A · V")
    b.node(f"{prefix}.av_op", "weighted_values", "A · V", [probs, v_rep], ctx, "attention", layer, {"heads": Q_HEADS})
    concat = b.tensor(f"{prefix}.concat", [T, Q_HEADS * HEAD_DIM], "activation", "Concat heads")
    b.node(f"{prefix}.concat_op", "concat_heads", "Concat heads", [ctx], concat, "attention", layer, {"heads": Q_HEADS, "head_dim": HEAD_DIM})
    o_proj = b.linear(f"{prefix}.o_proj", "Attn output", concat, [T, HIDDEN], [HIDDEN, Q_HEADS * HEAD_DIM],
                      f"model.layers.{layer}.self_attn.o_proj.weight", "attention", layer, f"{prefix}.attn_out")
    attn_res = b.tensor(f"{prefix}.attn_res", [T, HIDDEN], "activation", "Gated residual (attn)")
    b.node(f"{prefix}.attn_res_op", "gated_residual", "Gated residual", [residual, o_proj], attn_res, "attention", layer, {})

    ffn_norm = b.rmsnorm(f"{prefix}.pre_ffn", "Pre-FFN RMSNorm", attn_res, HIDDEN,
                         f"model.layers.{layer}.post_attention_layernorm.weight", "mlp", layer, f"{prefix}.ffn_norm")

    if is_dense:
        gate = b.linear(f"{prefix}.gate_proj", "Gate projection", ffn_norm, [T, DENSE_FF], [DENSE_FF, HIDDEN],
                        f"model.layers.{layer}.mlp.gate_proj.weight", "mlp", layer, f"{prefix}.gate")
        up = b.linear(f"{prefix}.up_proj", "Up projection", ffn_norm, [T, DENSE_FF], [DENSE_FF, HIDDEN],
                      f"model.layers.{layer}.mlp.up_proj.weight", "mlp", layer, f"{prefix}.up")
        act = b.tensor(f"{prefix}.relu2", [T, DENSE_FF], "activation", "ReLU²")
        b.node(f"{prefix}.relu2_op", "relu2", "ReLU²", [gate], act, "mlp", layer, {})
        fused = b.tensor(f"{prefix}.fused", [T, DENSE_FF], "activation", "Gate × Up")
        b.node(f"{prefix}.mul_op", "multiply", "Gate × Up", [act, up], fused, "mlp", layer, {})
        down = b.linear(f"{prefix}.down_proj", "Down projection", fused, [T, HIDDEN], [HIDDEN, DENSE_FF],
                        f"model.layers.{layer}.mlp.down_proj.weight", "mlp", layer, f"{prefix}.mlp_out")
        ffn_out = down
    else:
        router = b.linear(f"{prefix}.moe_router", "MoE router", ffn_norm, [T, MOE_EXPERTS], [MOE_EXPERTS, HIDDEN],
                          f"model.layers.{layer}.mlp.router.weight", "mlp", layer, f"{prefix}.router", dtype="float32")
        topk = b.tensor(f"{prefix}.topk", [T, ACTIVE_EXPERTS], "activation", f"Top-{ACTIVE_EXPERTS}")
        b.node(f"{prefix}.topk_op", "topk", f"Top-{ACTIVE_EXPERTS}", [router], topk, "mlp", layer, {"top_k": ACTIVE_EXPERTS, "experts": MOE_EXPERTS})
        w_exp = b.param(f"model.layers.{layer}.mlp.experts.weight", [MOE_EXPERTS, HIDDEN, EXPERT_FF])
        routed = b.tensor(f"{prefix}.routed_out", [T, HIDDEN], "activation", "ReLU² MoE experts")
        b.node(f"{prefix}.experts_op", "moe_experts", f"{MOE_EXPERTS} ReLU² experts · top-{ACTIVE_EXPERTS}",
               [ffn_norm, topk], routed, "mlp", layer, {
                   "weight": w_exp, "experts": MOE_EXPERTS, "active": ACTIVE_EXPERTS,
                   "expert_dim": EXPERT_FF, "activation": "relu2",
               })
        sh_up = b.linear(f"{prefix}.shared_up", "Shared expert up", ffn_norm, [T, EXPERT_FF], [EXPERT_FF, HIDDEN],
                         f"model.layers.{layer}.mlp.shared_expert.up_proj.weight", "mlp", layer, f"{prefix}.sh_up")
        sh_act = b.tensor(f"{prefix}.shared_act", [T, EXPERT_FF], "activation", "ReLU²")
        b.node(f"{prefix}.shared_relu2", "relu2", "ReLU²", [sh_up], sh_act, "mlp", layer, {})
        sh_down = b.linear(f"{prefix}.shared_down", "Shared expert down", sh_act, [T, HIDDEN], [HIDDEN, EXPERT_FF],
                           f"model.layers.{layer}.mlp.shared_expert.down_proj.weight", "mlp", layer, f"{prefix}.sh_down")
        ffn_out = b.tensor(f"{prefix}.moe_sum", [T, HIDDEN], "activation", "Routed + shared")
        b.node(f"{prefix}.moe_add", "add", "Routed + shared", [routed, sh_down], ffn_out, "mlp", layer, {})

    ffn_res = b.tensor(f"{prefix}.ffn_res", [T, HIDDEN], "activation", "Gated residual (MLP)")
    b.node(f"{prefix}.ffn_res_op", "gated_residual", "Gated residual", [attn_res, ffn_out], ffn_res, "mlp", layer, {})
    return ffn_res


def main():
    b = Builder()
    tokens = b.tensor("input.tokens", [T], "input", "Token ids")
    tok_w = b.param("model.embed_tokens.weight", [VOCAB, HIDDEN], dtype="float32")
    embed = b.tensor("embed.output", [T, HIDDEN], "activation", "Token embedding")
    b.node("embed.lookup", "embedding_lookup", "Token embedding", [tokens], embed, "embedding", -1,
           {"weight": tok_w, "vocab_size": VOCAB, "embedding_dim": HIDDEN})

    out0 = build_layer(b, 0, embed, is_global=False, is_dense=True, label="L1 Dense SWA")
    out1 = build_layer(b, 1, out0, is_global=False, is_dense=False, label="Local SWA + MoE")
    out3 = build_layer(b, 3, out1, is_global=True, is_dense=False, label="Global NoPE + MoE")

    final_norm = b.rmsnorm("final.norm", "Final RMSNorm", out3, HIDDEN, "model.norm.weight", "output", -1, "final.norm_out")
    b.linear("final.lm_head", "LM head", final_norm, [T, VOCAB], [VOCAB, HIDDEN],
             "lm_head.weight", "output", -1, "final.logits", dtype="float32")

    schedule = [
        {
            "layer": i,
            "attention": "full" if (i + 1) % GLOBAL_EVERY_N == 0 else "sliding",
            "kv": "none",
            "dense": i == 0,
            "engram": False,
        }
        for i in range(LAYERS)
    ]

    skeleton = {
        "schema_version": "0.1.0",
        "format": "llm-dataflow-skeleton",
        "mode": "structure",
        "model": {
            "id": "amazon-ergo",
            "name": "Amazon Ergo (1.1T / 55B MoE)",
            "architecture": "ergo",
            "config": {
                "model_type": "ergo",
                "hidden_size": HIDDEN,
                "intermediate_size": EXPERT_FF,
                "first_dense_intermediate_size": DENSE_FF,
                "num_hidden_layers": LAYERS,
                "num_attention_heads": Q_HEADS,
                "num_key_value_heads": KV_HEADS,
                "head_dim": HEAD_DIM,
                "num_experts": MOE_EXPERTS,
                "num_experts_per_tok": ACTIVE_EXPERTS,
                "n_shared_experts": SHARED_EXPERTS,
                "local_attention_window": SLIDING_WINDOW,
                "global_attention_every_n_layers": GLOBAL_EVERY_N,
                "max_position_embeddings": 1048576,
                "vocab_size": VOCAB,
            },
            "layer_mode": "representative",
            "layer_labels": {
                "0": "L1 · Dense\nSWA-512 RoPE",
                "1": "SWA-512\n256 ReLU² MoE",
                "3": "Global NoPE\n256 ReLU² MoE",
            },
            "layer_schedule": schedule,
            "layer_details": {
                "0": {"attention": "sliding", "kv": "none", "dense": True, "engram": False},
                "1": {"attention": "sliding", "kv": "none", "dense": False, "engram": False},
                "3": {"attention": "full", "kv": "none", "dense": False, "engram": False},
            },
            "layer_map_title": "64-layer forward order (3:1 SWA + Global NoPE)",
            "card_lines": [
                "64 layers (3:1 SWA-512 RoPE + Global NoPE) · 64 Q / 8 KV heads",
                "hidden 8,192 · L1 Dense 32,768 · L2–64 MoE: 256 ReLU² experts (top-8 + 1 shared)",
                "Gated residuals · QK RMSNorm · 1M context · ~1.1T total / 55B active",
            ],
            "precision": "bfloat16",
            "batch_size": 1,
            "sequence_length": T,
        },
        "input": {"prompt": "", "tokens": [0] * T, "positions": list(range(T)), "batch_size": 1, "sequence_length": T},
        "graph": {"nodes": b.nodes, "edges": b.edges},
        "tensors": b.tensors,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(skeleton, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} (nodes={len(b.nodes)}, edges={len(b.edges)}, tensors={len(b.tensors)})")


if __name__ == "__main__":
    main()
