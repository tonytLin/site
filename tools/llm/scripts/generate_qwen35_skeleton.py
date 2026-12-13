#!/usr/bin/env python3
"""Generate a static Qwen 3.5 (397B-A17B 3:1 Gated DeltaNet + Full Attention) skeleton."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "tools/llm/assets/skeletons/qwen-3.5.json"

T_TEXT = 8
VISION_IMG = 56
VISION_PATCH = 14
VISION_GRID = VISION_IMG // VISION_PATCH
T_VISION = (VISION_GRID * VISION_GRID) // 4
T = T_TEXT + T_VISION  # 12

HIDDEN = 4096
LAYERS = 60  # 45 Gated DeltaNet + 15 Gated Full Attention
Q_HEADS = 32
KV_HEADS = 4
HEAD_DIM = 128
MOE_EXPERTS = 512
ACTIVE_EXPERTS = 10
SHARED_EXPERTS = 1
EXPERT_FF = 1024
VOCAB = 248320

VISION_DIM = 1152
VISION_HEADS = 16
VISION_HEAD_DIM = 72


class Builder:
    def __init__(self):
        self.tensors: dict[str, dict] = {}
        self.nodes: list[dict] = []
        self.edges: list[dict] = []
        self.producers: dict[str, str] = {}

    def tensor(self, tid: str, shape: list[int], role: str = "activation", label: str | None = None):
        self.tensors[tid] = {"id": tid, "label": label or tid, "shape": shape, "dtype": "bfloat16", "role": role}
        return tid

    def param(self, name: str, shape: list[int]):
        tid = "param." + name
        if tid not in self.tensors:
            self.tensor(tid, shape, "parameter", name)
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
        w = self.param(weight_name, [dim])
        out = self.tensor(out_id, list(self.tensors[inp]["shape"]), "activation", label)
        return self.node(nid, "rmsnorm", label, [inp], out, section, layer, {"weight": w, "eps": 1e-6, **extra})

    def linear(self, nid: str, label: str, inp: str, out_shape: list[int], w_shape: list[int],
               weight_name: str, section: str, layer: int, out_id: str, **extra):
        w = self.param(weight_name, w_shape)
        out = self.tensor(out_id, out_shape, "activation", label)
        return self.node(nid, "linear", label, [inp], out, section, layer, {"weight": w, "bias": False, **extra})


def build_vision_branch(b: Builder) -> str:
    img = b.tensor("input.image", [3, VISION_IMG, VISION_IMG], "input", "RGB image")
    pw = b.param("visual.patch_embed.weight", [VISION_DIM, 3, VISION_PATCH, VISION_PATCH])
    patches = b.tensor("vision.patches", [VISION_GRID * VISION_GRID, VISION_DIM], "activation", "Vision patches")
    b.node("vision.patch_embed", "patch_embed", "Patch embedding", [img], patches, "vision", -1,
           {"weight": pw, "patch_size": VISION_PATCH, "stride": VISION_PATCH, "grid_h": VISION_GRID, "grid_w": VISION_GRID})
    ln1 = b.rmsnorm("vision.pre_attn", "ViT pre-attn norm", patches, VISION_DIM, "visual.layers.0.norm1.weight", "vision", -1, "vision.ln1")
    vq = b.linear("vision.q_proj", "ViT Q projection", ln1, [VISION_GRID * VISION_GRID, VISION_DIM], [VISION_DIM, VISION_DIM], "visual.layers.0.q.weight", "vision", -1, "vision.q")
    vk = b.linear("vision.k_proj", "ViT K projection", ln1, [VISION_GRID * VISION_GRID, VISION_DIM], [VISION_DIM, VISION_DIM], "visual.layers.0.k.weight", "vision", -1, "vision.k")
    vv = b.linear("vision.v_proj", "ViT V projection", ln1, [VISION_GRID * VISION_GRID, VISION_DIM], [VISION_DIM, VISION_DIM], "visual.layers.0.v.weight", "vision", -1, "vision.v")
    qh = b.tensor("vision.qh", [VISION_HEADS, VISION_GRID * VISION_GRID, VISION_HEAD_DIM], "activation", "ViT Q heads")
    kh = b.tensor("vision.kh", [VISION_HEADS, VISION_GRID * VISION_GRID, VISION_HEAD_DIM], "activation", "ViT K heads")
    vh = b.tensor("vision.vh", [VISION_HEADS, VISION_GRID * VISION_GRID, VISION_HEAD_DIM], "activation", "ViT V heads")
    b.node("vision.q_r", "reshape_heads", "ViT Q heads", [vq], qh, "vision", -1, {"heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})
    b.node("vision.k_r", "reshape_heads", "ViT K heads", [vk], kh, "vision", -1, {"heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})
    b.node("vision.v_r", "reshape_heads", "ViT V heads", [vv], vh, "vision", -1, {"heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})
    sc = b.tensor("vision.qk", [VISION_HEADS, VISION_GRID * VISION_GRID, VISION_GRID * VISION_GRID], "activation", "ViT QKᵀ")
    b.node("vision.qk_op", "qk_dot", "ViT QKᵀ", [qh, kh], sc, "vision", -1, {"heads": VISION_HEADS})
    pr = b.tensor("vision.probs", [VISION_HEADS, VISION_GRID * VISION_GRID, VISION_GRID * VISION_GRID], "activation", "ViT softmax")
    b.node("vision.sm", "softmax", "ViT softmax", [sc], pr, "vision", -1, {"heads": VISION_HEADS})
    av = b.tensor("vision.av", [VISION_HEADS, VISION_GRID * VISION_GRID, VISION_HEAD_DIM], "activation", "ViT A·V")
    b.node("vision.av_op", "weighted_values", "ViT A · V", [pr, vh], av, "vision", -1, {"heads": VISION_HEADS})
    cc = b.tensor("vision.concat", [VISION_GRID * VISION_GRID, VISION_DIM], "activation", "ViT concat")
    b.node("vision.cc_op", "concat_heads", "Concat heads", [av], cc, "vision", -1, {"heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})
    vo = b.linear("vision.o_proj", "ViT attn output", cc, [VISION_GRID * VISION_GRID, VISION_DIM], [VISION_DIM, VISION_DIM], "visual.layers.0.o.weight", "vision", -1, "vision.attn_out")
    vr1 = b.tensor("vision.res1", [VISION_GRID * VISION_GRID, VISION_DIM], "activation", "ViT attn +")
    b.node("vision.res1_op", "residual_add", "ViT attn residual", [patches, vo], vr1, "vision", -1, {})
    pooled = b.tensor("vision.pooled", [T_VISION, VISION_DIM], "activation", "2D spatial pool")
    b.node("vision.pool_op", "pool2d", "2D spatial pool", [vr1], pooled, "vision", -1, {"kernel_size": 2, "stride": 2, "grid_h": VISION_GRID, "grid_w": VISION_GRID, "pool_type": "avg"})
    vnorm = b.rmsnorm("vision.norm", "Vision RMSNorm", pooled, VISION_DIM, "visual.norm.weight", "vision", -1, "vision.norm_out")
    return b.linear("vision.projector", "Vision projector", vnorm, [T_VISION, HIDDEN], [HIDDEN, VISION_DIM], "visual.merger.mlp.weight", "vision", -1, "vision.projected")


def build_layer(b: Builder, layer: int, residual: str, is_full: bool, label: str) -> str:
    prefix = f"L{layer}"
    if layer > 0:
        in_t = b.tensor(f"{prefix}.input", [T, HIDDEN], "input", f"{label} input")
        b.node(f"{prefix}.input_node", "input", f"{label} residual in", [], in_t, "attention", layer, {})
        b.edges.append({"from": b.producers[residual], "to": f"{prefix}.input_node", "tensor": residual, "kind": "residual"})
        residual = in_t

    norm = b.rmsnorm(f"{prefix}.attn_norm", "Pre-attn RMSNorm", residual, HIDDEN, f"model.layers.{layer}.input_layernorm.weight", "attention", layer, f"{prefix}.attn_norm")

    if not is_full:
        d_inner = Q_HEADS * HEAD_DIM
        q = b.linear(f"{prefix}.q_proj", "Q projection", norm, [T, d_inner], [d_inner, HIDDEN], f"model.layers.{layer}.deltanet.q.weight", "attention", layer, f"{prefix}.q")
        k = b.linear(f"{prefix}.k_proj", "K projection", norm, [T, d_inner], [d_inner, HIDDEN], f"model.layers.{layer}.deltanet.k.weight", "attention", layer, f"{prefix}.k")
        v = b.linear(f"{prefix}.v_proj", "V projection", norm, [T, d_inner], [d_inner, HIDDEN], f"model.layers.{layer}.deltanet.v.weight", "attention", layer, f"{prefix}.v")
        alpha = b.linear(f"{prefix}.decay_proj", "Decay α gate", norm, [T, Q_HEADS], [Q_HEADS, HIDDEN], f"model.layers.{layer}.deltanet.alpha.weight", "attention", layer, f"{prefix}.alpha")
        beta = b.linear(f"{prefix}.beta_proj", "Write β gate", norm, [T, Q_HEADS], [Q_HEADS, HIDDEN], f"model.layers.{layer}.deltanet.beta.weight", "attention", layer, f"{prefix}.beta")

        qh = b.tensor(f"{prefix}.q_h", [Q_HEADS, T, HEAD_DIM], "activation", "Q heads")
        kh = b.tensor(f"{prefix}.k_h", [Q_HEADS, T, HEAD_DIM], "activation", "K heads")
        vh = b.tensor(f"{prefix}.v_h", [Q_HEADS, T, HEAD_DIM], "activation", "V heads")
        b.node(f"{prefix}.q_r", "reshape_heads", "Q heads", [q], qh, "attention", layer, {"heads": Q_HEADS, "head_dim": HEAD_DIM})
        b.node(f"{prefix}.k_r", "reshape_heads", "K heads", [k], kh, "attention", layer, {"heads": Q_HEADS, "head_dim": HEAD_DIM})
        b.node(f"{prefix}.v_r", "reshape_heads", "V heads", [v], vh, "attention", layer, {"heads": Q_HEADS, "head_dim": HEAD_DIM})

        scan = b.tensor(f"{prefix}.delta_out", [Q_HEADS, T, HEAD_DIM], "activation", "Gated Delta scan")
        b.node(f"{prefix}.delta_scan", "delta_scan", "Gated Delta scan", [qh, kh, vh, alpha, beta], scan, "attention", layer, {"heads": Q_HEADS, "head_dim": HEAD_DIM})
        cc = b.tensor(f"{prefix}.concat", [T, d_inner], "activation", "Concat heads")
        b.node(f"{prefix}.cc_op", "concat_heads", "Concat heads", [scan], cc, "attention", layer, {"heads": Q_HEADS, "head_dim": HEAD_DIM})
        o_proj = b.linear(f"{prefix}.o_proj", "Attn output", cc, [T, HIDDEN], [HIDDEN, d_inner], f"model.layers.{layer}.deltanet.o.weight", "attention", layer, f"{prefix}.attn_out")
    else:
        q = b.linear(f"{prefix}.q_proj", "Q projection", norm, [T, Q_HEADS * HEAD_DIM], [Q_HEADS * HEAD_DIM, HIDDEN], f"model.layers.{layer}.self_attn.q_proj.weight", "attention", layer, f"{prefix}.q")
        k = b.linear(f"{prefix}.k_proj", "K projection", norm, [T, KV_HEADS * HEAD_DIM], [KV_HEADS * HEAD_DIM, HIDDEN], f"model.layers.{layer}.self_attn.k_proj.weight", "attention", layer, f"{prefix}.k")
        v = b.linear(f"{prefix}.v_proj", "V projection", norm, [T, KV_HEADS * HEAD_DIM], [KV_HEADS * HEAD_DIM, HIDDEN], f"model.layers.{layer}.self_attn.v_proj.weight", "attention", layer, f"{prefix}.v")
        qh = b.tensor(f"{prefix}.q_h", [Q_HEADS, T, HEAD_DIM], "activation", "Q heads")
        kh = b.tensor(f"{prefix}.k_h", [KV_HEADS, T, HEAD_DIM], "activation", "K heads")
        vh = b.tensor(f"{prefix}.v_h", [KV_HEADS, T, HEAD_DIM], "activation", "V heads")
        b.node(f"{prefix}.q_r", "reshape_heads", "Q heads", [q], qh, "attention", layer, {"heads": Q_HEADS, "head_dim": HEAD_DIM})
        b.node(f"{prefix}.k_r", "reshape_heads", "K heads", [k], kh, "attention", layer, {"heads": KV_HEADS, "head_dim": HEAD_DIM})
        b.node(f"{prefix}.v_r", "reshape_heads", "V heads", [v], vh, "attention", layer, {"heads": KV_HEADS, "head_dim": HEAD_DIM})
        k_rep = b.tensor(f"{prefix}.k_rep", [Q_HEADS, T, HEAD_DIM], "activation", "Repeat K heads")
        v_rep = b.tensor(f"{prefix}.v_rep", [Q_HEADS, T, HEAD_DIM], "activation", "Repeat V heads")
        b.node(f"{prefix}.k_rep_op", "repeat_kv", "Repeat K heads", [kh], k_rep, "attention", layer, {"heads": Q_HEADS, "kv_heads": KV_HEADS})
        b.node(f"{prefix}.v_rep_op", "repeat_kv", "Repeat V heads", [vh], v_rep, "attention", layer, {"heads": Q_HEADS, "kv_heads": KV_HEADS})
        sc = b.tensor(f"{prefix}.qk", [Q_HEADS, T, T], "activation", "QKᵀ dot products")
        b.node(f"{prefix}.qk_dot", "qk_dot", "QKᵀ dot products", [qh, k_rep], sc, "attention", layer, {"heads": Q_HEADS})
        ms = b.tensor(f"{prefix}.mask", [Q_HEADS, T, T], "activation", "Causal mask")
        b.node(f"{prefix}.mask_op", "causal_mask", "Causal mask", [sc], ms, "attention", layer, {"heads": Q_HEADS})
        pr = b.tensor(f"{prefix}.probs", [Q_HEADS, T, T], "activation", "Attention softmax")
        b.node(f"{prefix}.sm_op", "softmax", "Attention softmax", [ms], pr, "attention", layer, {"heads": Q_HEADS})
        av = b.tensor(f"{prefix}.av", [Q_HEADS, T, HEAD_DIM], "activation", "A · V")
        b.node(f"{prefix}.av_op", "weighted_values", "A · V", [pr, v_rep], av, "attention", layer, {"heads": Q_HEADS})
        cc = b.tensor(f"{prefix}.concat", [T, Q_HEADS * HEAD_DIM], "activation", "Concat heads")
        b.node(f"{prefix}.cc_op", "concat_heads", "Concat heads", [av], cc, "attention", layer, {"heads": Q_HEADS, "head_dim": HEAD_DIM})
        o_proj = b.linear(f"{prefix}.o_proj", "Attn output", cc, [T, HIDDEN], [HIDDEN, Q_HEADS * HEAD_DIM], f"model.layers.{layer}.self_attn.o_proj.weight", "attention", layer, f"{prefix}.attn_out")

    attn_res = b.tensor(f"{prefix}.attn_res", [T, HIDDEN], "activation", "Gated residual")
    b.node(f"{prefix}.attn_res_op", "gated_residual", "Gated residual", [residual, o_proj], attn_res, "attention", layer, {})

    ffn_norm = b.rmsnorm(f"{prefix}.ffn_norm", "Pre-FFN RMSNorm", attn_res, HIDDEN, f"model.layers.{layer}.post_attention_layernorm.weight", "mlp", layer, f"{prefix}.ffn_norm")
    router = b.linear(f"{prefix}.moe_router", "MoE router", ffn_norm, [T, MOE_EXPERTS], [MOE_EXPERTS, HIDDEN], f"model.layers.{layer}.mlp.gate.weight", "mlp", layer, f"{prefix}.router")
    topk = b.tensor(f"{prefix}.topk", [T, ACTIVE_EXPERTS], "activation", f"Top-{ACTIVE_EXPERTS}")
    b.node(f"{prefix}.topk_op", "topk", f"Top-{ACTIVE_EXPERTS}", [router], topk, "mlp", layer, {"top_k": ACTIVE_EXPERTS, "experts": MOE_EXPERTS})
    w_exp = b.param(f"model.layers.{layer}.mlp.experts.weight", [MOE_EXPERTS, HIDDEN, EXPERT_FF])
    routed = b.tensor(f"{prefix}.routed_out", [T, HIDDEN], "activation", "MoE experts")
    b.node(f"{prefix}.experts_op", "moe_experts", f"{MOE_EXPERTS} experts · top-{ACTIVE_EXPERTS}",
           [ffn_norm, topk], routed, "mlp", layer, {"weight": w_exp, "experts": MOE_EXPERTS, "active": ACTIVE_EXPERTS, "expert_dim": EXPERT_FF})
    sh_up = b.linear(f"{prefix}.shared_up", "Shared expert up", ffn_norm, [T, EXPERT_FF], [EXPERT_FF, HIDDEN], f"model.layers.{layer}.mlp.shared_expert.up_proj.weight", "mlp", layer, f"{prefix}.sh_up")
    sh_down = b.linear(f"{prefix}.shared_down", "Shared expert down", sh_up, [T, HIDDEN], [HIDDEN, EXPERT_FF], f"model.layers.{layer}.mlp.shared_expert.down_proj.weight", "mlp", layer, f"{prefix}.sh_down")
    moe_sum = b.tensor(f"{prefix}.moe_sum", [T, HIDDEN], "activation", "Routed + shared")
    b.node(f"{prefix}.moe_add", "add", "Routed + shared", [routed, sh_down], moe_sum, "mlp", layer, {})
    ffn_res = b.tensor(f"{prefix}.ffn_res", [T, HIDDEN], "activation", "MLP residual")
    b.node(f"{prefix}.ffn_res_op", "residual_add", "MLP residual", [attn_res, moe_sum], ffn_res, "mlp", layer, {})
    return ffn_res


def main():
    b = Builder()
    vision_proj = build_vision_branch(b)
    tokens = b.tensor("input.tokens", [T_TEXT], "input", "Token ids")
    tok_w = b.param("model.embed_tokens.weight", [VOCAB, HIDDEN])
    embed = b.tensor("embed.output", [T_TEXT, HIDDEN], "activation", "Token embedding")
    b.node("embed.lookup", "embedding_lookup", "Token embedding", [tokens], embed, "embedding", -1,
           {"weight": tok_w, "vocab_size": VOCAB, "embedding_dim": HIDDEN})
    merged = b.tensor("embed.merged", [T, HIDDEN], "activation", "Modality merge")
    b.node("embed.modality_merge", "modality_merge", "Modality merge", [embed, vision_proj], merged, "embedding", -1,
           {"mode": "concat", "modalities": ["text", "vision"], "token_counts": [T_TEXT, T_VISION]})

    out0 = build_layer(b, 0, merged, is_full=False, label="Gated DeltaNet + MoE")
    out3 = build_layer(b, 3, out0, is_full=True, label="Gated Full Attn + MoE")

    final_norm = b.rmsnorm("final.norm", "Final RMSNorm", out3, HIDDEN, "model.norm.weight", "output", -1, "final.norm_out")
    b.linear("final.lm_head", "LM head", final_norm, [T, VOCAB], [VOCAB, HIDDEN], "lm_head.weight", "output", -1, "final.logits")

    schedule = [
        {"layer": i, "attention": "full" if (i + 1) % 4 == 0 else "deltanet", "kv": "none", "engram": False}
        for i in range(LAYERS)
    ]

    skeleton = {
        "schema_version": "0.1.0",
        "format": "llm-dataflow-skeleton",
        "mode": "structure",
        "model": {
            "id": "qwen-3.5",
            "name": "Qwen 3.5 (397B-A17B)",
            "architecture": "qwen3_5",
            "config": {
                "model_type": "qwen3_5",
                "hidden_size": HIDDEN,
                "num_hidden_layers": LAYERS,
                "num_attention_heads": Q_HEADS,
                "num_key_value_heads": KV_HEADS,
                "head_dim": HEAD_DIM,
                "num_experts": MOE_EXPERTS,
                "num_experts_per_tok": ACTIVE_EXPERTS,
                "n_shared_experts": SHARED_EXPERTS,
                "expert_hidden_size": EXPERT_FF,
                "max_position_embeddings": 1048576,
                "vocab_size": VOCAB,
            },
            "layer_mode": "representative",
            "layer_labels": {
                "0": "Gated DeltaNet\n512 MoE Experts",
                "3": "Gated Full Attn\n512 MoE Experts",
            },
            "layer_schedule": schedule,
            "layer_details": {
                "0": {"attention": "deltanet", "kv": "none", "engram": False},
                "3": {"attention": "full", "kv": "none", "engram": False},
            },
            "layer_map_title": "60-layer forward order (45 Gated DeltaNet + 15 Gated Full)",
            "card_lines": [
                "60 layers (3:1 Gated DeltaNet + Full Attention) · 32 Q / 4 KV heads",
                "Early-fusion Vision (1,152) + 512 MoE experts (top-10 + 1 shared)",
                "hidden 4,096 · 1M context · 397B total / ~17B active",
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
