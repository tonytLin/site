#!/usr/bin/env python3
"""Generate a static MiniMax M4 (2.74T / 66B MSA2 MQA 128Q/1KV MoE) data-flow skeleton."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "tools/llm/assets/skeletons/minimax-m4.json"

T_TEXT = 8
VISION_IMG = 56
VISION_PATCH = 14
VISION_GRID = VISION_IMG // VISION_PATCH
T_VISION = (VISION_GRID * VISION_GRID) // 4
T = T_TEXT + T_VISION  # 12

HIDDEN = 7168
LAYERS = 68
Q_HEADS = 128
KV_HEADS = 1  # MQA 128Q / 1KV
HEAD_DIM = 256
IDX_HEADS = 32
IDX_DIM = 64
SPARSE_TOPK = 8
MOE_EXPERTS = 384
ACTIVE_EXPERTS = 4
SHARED_EXPERTS = 1
EXPERT_FF = 5120
VOCAB = 200064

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
    pw = b.param("vision.patch_embed.weight", [VISION_DIM, 3, VISION_PATCH, VISION_PATCH])
    patches = b.tensor("vision.patches", [VISION_GRID * VISION_GRID, VISION_DIM], "activation", "Vision patches")
    b.node("vision.patch_embed", "patch_embed", "Patch embedding", [img], patches, "vision", -1,
           {"weight": pw, "patch_size": VISION_PATCH, "stride": VISION_PATCH, "grid_h": VISION_GRID, "grid_w": VISION_GRID})
    ln1 = b.rmsnorm("vision.pre_attn", "ViT pre-attn norm", patches, VISION_DIM, "vision.layers.0.norm1.weight", "vision", -1, "vision.ln1")
    vq = b.linear("vision.q_proj", "ViT Q projection", ln1, [VISION_GRID * VISION_GRID, VISION_DIM], [VISION_DIM, VISION_DIM], "vision.layers.0.q.weight", "vision", -1, "vision.q")
    vk = b.linear("vision.k_proj", "ViT K projection", ln1, [VISION_GRID * VISION_GRID, VISION_DIM], [VISION_DIM, VISION_DIM], "vision.layers.0.k.weight", "vision", -1, "vision.k")
    vv = b.linear("vision.v_proj", "ViT V projection", ln1, [VISION_GRID * VISION_GRID, VISION_DIM], [VISION_DIM, VISION_DIM], "vision.layers.0.v.weight", "vision", -1, "vision.v")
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
    vo = b.linear("vision.o_proj", "ViT attn output", cc, [VISION_GRID * VISION_GRID, VISION_DIM], [VISION_DIM, VISION_DIM], "vision.layers.0.o.weight", "vision", -1, "vision.attn_out")
    vr1 = b.tensor("vision.res1", [VISION_GRID * VISION_GRID, VISION_DIM], "activation", "ViT attn +")
    b.node("vision.res1_op", "residual_add", "ViT attn residual", [patches, vo], vr1, "vision", -1, {})
    pooled = b.tensor("vision.pooled", [T_VISION, VISION_DIM], "activation", "2D spatial pool")
    b.node("vision.pool_op", "pool2d", "2D spatial pool", [vr1], pooled, "vision", -1, {"kernel_size": 2, "stride": 2, "grid_h": VISION_GRID, "grid_w": VISION_GRID, "pool_type": "avg"})
    vnorm = b.rmsnorm("vision.norm", "Vision RMSNorm", pooled, VISION_DIM, "vision.norm.weight", "vision", -1, "vision.norm_out")
    return b.linear("vision.projector", "Vision projector", vnorm, [T_VISION, HIDDEN], [HIDDEN, VISION_DIM], "vision.projector.weight", "vision", -1, "vision.projected")


def build_layer(b: Builder, layer: int, residual: str, is_index_producer: bool, is_dense: bool,
                shared_idx_src: str | None, label: str) -> tuple[str, str]:
    prefix = f"L{layer}"
    if layer > 0:
        in_t = b.tensor(f"{prefix}.input", [T, HIDDEN], "input", f"{label} input")
        b.node(f"{prefix}.input_node", "input", f"{label} residual in", [], in_t, "attention", layer, {})
        b.edges.append({"from": b.producers[residual], "to": f"{prefix}.input_node", "tensor": residual, "kind": "residual"})
        residual = in_t

    norm = b.rmsnorm(f"{prefix}.attn_norm", "Pre-attn RMSNorm", residual, HIDDEN, f"model.layers.{layer}.input_layernorm.weight", "attention", layer, f"{prefix}.attn_norm")

    if is_index_producer:
        idx_q = b.linear(f"{prefix}.idx_q", "Index Q", norm, [T, IDX_HEADS * IDX_DIM], [IDX_HEADS * IDX_DIM, HIDDEN], f"model.layers.{layer}.msa2.idx_q.weight", "attention", layer, f"{prefix}.idx_q")
        idx_k = b.linear(f"{prefix}.idx_k", "Index K", norm, [T, IDX_DIM], [IDX_DIM, HIDDEN], f"model.layers.{layer}.msa2.idx_k.weight", "attention", layer, f"{prefix}.idx_k")
        idx_qh = b.tensor(f"{prefix}.idx_qh", [IDX_HEADS, T, IDX_DIM], "activation", "Index Q heads")
        b.node(f"{prefix}.idx_q_r", "reshape_heads", "Index Q heads", [idx_q], idx_qh, "attention", layer, {"heads": IDX_HEADS, "head_dim": IDX_DIM})
        idx_sc = b.tensor(f"{prefix}.idx_sc", [IDX_HEADS, T, T], "activation", "Index QKᵀ")
        b.node(f"{prefix}.idx_qk", "sparse_attention", "Index QKᵀ", [idx_qh, idx_k], idx_sc, "attention", layer, {"heads": IDX_HEADS})
        idx_out = b.tensor(f"{prefix}.idx_topk", [T, SPARSE_TOPK], "activation", "Lookahead Index top-k")
        b.node(f"{prefix}.lookahead", "lookahead_index", "Lookahead Index top-k", [idx_sc], idx_out, "attention", layer, {"top_k": SPARSE_TOPK, "lookahead": 2})
        produced_idx = idx_out
    else:
        idx_read = b.tensor(f"{prefix}.idx_shared", [T, SPARSE_TOPK], "activation", "Shared index top-k")
        b.node(f"{prefix}.idx_read_op", "cache_read", "Shared index top-k", [], idx_read, "attention", layer, {})
        b.edges.append({"from": b.producers[shared_idx_src], "to": f"{prefix}.idx_read_op", "tensor": shared_idx_src, "kind": "shared_kv"})
        produced_idx = idx_read

    q = b.linear(f"{prefix}.q_proj", "Q projection", norm, [T, Q_HEADS * HEAD_DIM], [Q_HEADS * HEAD_DIM, HIDDEN], f"model.layers.{layer}.self_attn.q_proj.weight", "attention", layer, f"{prefix}.q")
    k = b.linear(f"{prefix}.k_proj", "K projection", norm, [T, KV_HEADS * HEAD_DIM], [KV_HEADS * HEAD_DIM, HIDDEN], f"model.layers.{layer}.self_attn.k_proj.weight", "attention", layer, f"{prefix}.k")
    v = b.linear(f"{prefix}.v_proj", "V projection", norm, [T, KV_HEADS * HEAD_DIM], [KV_HEADS * HEAD_DIM, HIDDEN], f"model.layers.{layer}.self_attn.v_proj.weight", "attention", layer, f"{prefix}.v")

    qh = b.tensor(f"{prefix}.q_h", [Q_HEADS, T, HEAD_DIM], "activation", "Q heads")
    kh = b.tensor(f"{prefix}.k_h", [KV_HEADS, T, HEAD_DIM], "activation", "K heads")
    vh = b.tensor(f"{prefix}.v_h", [KV_HEADS, T, HEAD_DIM], "activation", "V heads")
    b.node(f"{prefix}.q_r", "reshape_heads", "Q heads", [q], qh, "attention", layer, {"heads": Q_HEADS, "head_dim": HEAD_DIM})
    b.node(f"{prefix}.k_r", "reshape_heads", "K heads", [k], kh, "attention", layer, {"heads": KV_HEADS, "head_dim": HEAD_DIM})
    b.node(f"{prefix}.v_r", "reshape_heads", "V heads", [v], vh, "attention", layer, {"heads": KV_HEADS, "head_dim": HEAD_DIM})

    k_rep = b.tensor(f"{prefix}.k_rep", [Q_HEADS, T, HEAD_DIM], "activation", "Repeat MQA KV")
    v_rep = b.tensor(f"{prefix}.v_rep", [Q_HEADS, T, HEAD_DIM], "activation", "Repeat V heads")
    b.node(f"{prefix}.k_rep_op", "repeat_kv", "Repeat MQA KV", [kh], k_rep, "attention", layer, {"heads": Q_HEADS, "kv_heads": KV_HEADS})
    b.node(f"{prefix}.v_rep_op", "repeat_kv", "Repeat V heads", [vh], v_rep, "attention", layer, {"heads": Q_HEADS, "kv_heads": KV_HEADS})

    sc = b.tensor(f"{prefix}.qk", [Q_HEADS, T, T], "activation", "Sparse attention QKᵀ")
    b.node(f"{prefix}.sparse_qk", "sparse_attention", "Sparse attention QKᵀ", [qh, k_rep, produced_idx], sc, "attention", layer, {"heads": Q_HEADS, "top_k": SPARSE_TOPK})
    pr = b.tensor(f"{prefix}.probs", [Q_HEADS, T, T], "activation", "Attention softmax")
    b.node(f"{prefix}.sm_op", "softmax", "Attention softmax", [sc], pr, "attention", layer, {"heads": Q_HEADS})
    av = b.tensor(f"{prefix}.av", [Q_HEADS, T, HEAD_DIM], "activation", "A · V")
    b.node(f"{prefix}.av_op", "weighted_values", "A · V", [pr, v_rep], av, "attention", layer, {"heads": Q_HEADS})
    cc = b.tensor(f"{prefix}.concat", [T, Q_HEADS * HEAD_DIM], "activation", "Concat heads")
    b.node(f"{prefix}.cc_op", "concat_heads", "Concat heads", [av], cc, "attention", layer, {"heads": Q_HEADS, "head_dim": HEAD_DIM})
    o_proj = b.linear(f"{prefix}.o_proj", "Attn output", cc, [T, HIDDEN], [HIDDEN, Q_HEADS * HEAD_DIM], f"model.layers.{layer}.self_attn.o_proj.weight", "attention", layer, f"{prefix}.attn_out")
    attn_res = b.tensor(f"{prefix}.attn_res", [T, HIDDEN], "activation", "Attn residual")
    b.node(f"{prefix}.attn_res_op", "residual_add", "Attention residual", [residual, o_proj], attn_res, "attention", layer, {})

    ffn_norm = b.rmsnorm(f"{prefix}.ffn_norm", "Pre-FFN RMSNorm", attn_res, HIDDEN, f"model.layers.{layer}.post_attention_layernorm.weight", "mlp", layer, f"{prefix}.ffn_norm")
    if is_dense:
        gate = b.linear(f"{prefix}.gate", "Gate projection", ffn_norm, [T, EXPERT_FF * 2], [EXPERT_FF * 2, HIDDEN], f"model.layers.{layer}.mlp.gate.weight", "mlp", layer, f"{prefix}.gate")
        up = b.linear(f"{prefix}.up", "Up projection", ffn_norm, [T, EXPERT_FF * 2], [EXPERT_FF * 2, HIDDEN], f"model.layers.{layer}.mlp.up.weight", "mlp", layer, f"{prefix}.up")
        act = b.tensor(f"{prefix}.silu", [T, EXPERT_FF * 2], "activation", "SiLU")
        b.node(f"{prefix}.silu_op", "silu", "SiLU", [gate], act, "mlp", layer, {})
        fused = b.tensor(f"{prefix}.fused", [T, EXPERT_FF * 2], "activation", "Gate × Up")
        b.node(f"{prefix}.mul_op", "multiply", "Gate × Up", [act, up], fused, "mlp", layer, {})
        ffn_out = b.linear(f"{prefix}.down", "Down projection", fused, [T, HIDDEN], [HIDDEN, EXPERT_FF * 2], f"model.layers.{layer}.mlp.down.weight", "mlp", layer, f"{prefix}.mlp_out")
    else:
        router = b.linear(f"{prefix}.moe_router", "MoE router", ffn_norm, [T, MOE_EXPERTS], [MOE_EXPERTS, HIDDEN], f"model.layers.{layer}.mlp.router.weight", "mlp", layer, f"{prefix}.router")
        topk = b.tensor(f"{prefix}.topk", [T, ACTIVE_EXPERTS], "activation", f"Top-{ACTIVE_EXPERTS}")
        b.node(f"{prefix}.topk_op", "topk", f"Top-{ACTIVE_EXPERTS}", [router], topk, "mlp", layer, {"top_k": ACTIVE_EXPERTS, "experts": MOE_EXPERTS})
        w_exp = b.param(f"model.layers.{layer}.mlp.experts.fp4_weight", [MOE_EXPERTS, HIDDEN, EXPERT_FF])
        routed = b.tensor(f"{prefix}.routed_out", [T, HIDDEN], "activation", "384 FP4 experts")
        b.node(f"{prefix}.experts_op", "moe_experts", f"{MOE_EXPERTS} FP4 experts · top-{ACTIVE_EXPERTS}",
               [ffn_norm, topk], routed, "mlp", layer, {
                   "weight": w_exp, "experts": MOE_EXPERTS, "active": ACTIVE_EXPERTS,
                   "expert_dim": EXPERT_FF, "precision": "FP4 / FP8",
               })
        sh_up = b.linear(f"{prefix}.shared_up", "Shared expert up", ffn_norm, [T, EXPERT_FF], [EXPERT_FF, HIDDEN], f"model.layers.{layer}.mlp.shared.up.weight", "mlp", layer, f"{prefix}.sh_up")
        sh_down = b.linear(f"{prefix}.shared_down", "Shared expert down", sh_up, [T, HIDDEN], [HIDDEN, EXPERT_FF], f"model.layers.{layer}.mlp.shared.down.weight", "mlp", layer, f"{prefix}.sh_down")
        ffn_out = b.tensor(f"{prefix}.moe_sum", [T, HIDDEN], "activation", "Routed + shared")
        b.node(f"{prefix}.moe_add", "add", "Routed + shared", [routed, sh_down], ffn_out, "mlp", layer, {})

    ffn_res = b.tensor(f"{prefix}.ffn_res", [T, HIDDEN], "activation", "MLP residual")
    b.node(f"{prefix}.ffn_res_op", "residual_add", "MLP residual", [attn_res, ffn_out], ffn_res, "mlp", layer, {})
    return ffn_res, produced_idx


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

    out0, idx0 = build_layer(b, 0, merged, is_index_producer=True, is_dense=True, shared_idx_src=None, label="L1 Dense · MSA2 Index")
    out1, _ = build_layer(b, 1, out0, is_index_producer=False, is_dense=False, shared_idx_src=idx0, label="MSA2 MQA + FP4 MoE")

    final_norm = b.rmsnorm("final.norm", "Final RMSNorm", out1, HIDDEN, "model.norm.weight", "output", -1, "final.norm_out")
    b.linear("final.lm_head", "LM head", final_norm, [T, VOCAB], [VOCAB, HIDDEN], "lm_head.weight", "output", -1, "final.logits")

    schedule = [
        {"layer": i, "attention": "msa2", "kv": "none", "index_source": (i % 2 == 0), "dense": i == 0, "engram": False}
        for i in range(LAYERS)
    ]

    skeleton = {
        "schema_version": "0.1.0",
        "format": "llm-dataflow-skeleton",
        "mode": "structure",
        "model": {
            "id": "minimax-m4",
            "name": "MiniMax M4 (2.74T / 66B MSA2)",
            "architecture": "minimax_m4",
            "config": {
                "model_type": "minimax_m4",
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
                "0": "L1 · MSA2 Indexer\n128Q/1KV MQA · Dense",
                "1": "MSA2 Lookahead\n384 FP4 Experts",
            },
            "layer_schedule": schedule,
            "layer_details": {
                "0": {"attention": "msa2", "kv": "none", "dense": True, "engram": False},
                "1": {"attention": "msa2", "kv": "none", "dense": False, "engram": False},
            },
            "layer_map_title": "68-layer forward order (MSA2 two-layer lookahead index + 128Q/1KV MQA)",
            "card_lines": [
                "68 MSA2 layers · 128 Q / 1 KV MQA (dim 256) · hidden 7,168",
                "Vision + 384 FP4 routed experts (top-4 + 1 FP8 shared, dim 5,120)",
                "MFlashKV offload · 1M context · 2.74T total / 66B active",
            ],
            "precision": "fp4 / fp8",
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
