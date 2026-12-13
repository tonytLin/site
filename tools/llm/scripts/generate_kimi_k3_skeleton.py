#!/usr/bin/env python3
"""Generate a static Kimi K3 (2.8T / 104B LatentMoE multimodal) data-flow skeleton."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "tools/llm/assets/skeletons/kimi-k3.json"

T_TEXT = 8
VISION_IMG = 56
VISION_PATCH = 14
VISION_GRID = VISION_IMG // VISION_PATCH  # 4x4
T_VISION = (VISION_GRID * VISION_GRID) // 4  # 4 after 2x2 pool
T = T_TEXT + T_VISION  # 12

HIDDEN = 7168
LAYERS = 93  # 69 KDA + 24 Gated MLA
HEADS = 96
HEAD_DIM = 128
Q_LORA = 1536
KV_LORA = 512
LATENT_DIM = 3584
MOE_EXPERTS = 896
ACTIVE_EXPERTS = 16
SHARED_EXPERTS = 2
EXPERT_FF = 3072
VOCAB = 163840

VISION_DIM = 1152
VISION_HEADS = 16
VISION_HEAD_DIM = 72
VISION_INTER = 4304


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
    pw = b.param("moonvit.patch_embed.weight", [VISION_DIM, 3, VISION_PATCH, VISION_PATCH])
    patches = b.tensor("vision.patches", [VISION_GRID * VISION_GRID, VISION_DIM], "activation", "MoonViT patches")
    b.node("vision.patch_embed", "patch_embed", "Patch embedding", [img], patches, "vision", -1,
           {"weight": pw, "patch_size": VISION_PATCH, "stride": VISION_PATCH, "grid_h": VISION_GRID, "grid_w": VISION_GRID})
    ln1 = b.rmsnorm("vision.pre_attn", "ViT pre-attn norm", patches, VISION_DIM, "moonvit.layers.0.norm1.weight", "vision", -1, "vision.ln1")
    vq = b.linear("vision.q_proj", "ViT Q projection", ln1, [VISION_GRID * VISION_GRID, VISION_DIM], [VISION_DIM, VISION_DIM], "moonvit.layers.0.q.weight", "vision", -1, "vision.q")
    vk = b.linear("vision.k_proj", "ViT K projection", ln1, [VISION_GRID * VISION_GRID, VISION_DIM], [VISION_DIM, VISION_DIM], "moonvit.layers.0.k.weight", "vision", -1, "vision.k")
    vv = b.linear("vision.v_proj", "ViT V projection", ln1, [VISION_GRID * VISION_GRID, VISION_DIM], [VISION_DIM, VISION_DIM], "moonvit.layers.0.v.weight", "vision", -1, "vision.v")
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
    vo = b.linear("vision.o_proj", "ViT attn output", cc, [VISION_GRID * VISION_GRID, VISION_DIM], [VISION_DIM, VISION_DIM], "moonvit.layers.0.o.weight", "vision", -1, "vision.attn_out")
    vr1 = b.tensor("vision.res1", [VISION_GRID * VISION_GRID, VISION_DIM], "activation", "ViT attn +")
    b.node("vision.res1_op", "residual_add", "ViT attn residual", [patches, vo], vr1, "vision", -1, {})
    pooled = b.tensor("vision.pooled", [T_VISION, VISION_DIM], "activation", "2D spatial pool")
    b.node("vision.pool_op", "pool2d", "2D spatial pool", [vr1], pooled, "vision", -1, {"kernel_size": 2, "stride": 2, "grid_h": VISION_GRID, "grid_w": VISION_GRID, "pool_type": "avg"})
    vnorm = b.rmsnorm("vision.norm", "Vision RMSNorm", pooled, VISION_DIM, "moonvit.norm.weight", "vision", -1, "vision.norm_out")
    return b.linear("vision.projector", "Vision projector", vnorm, [T_VISION, HIDDEN], [HIDDEN, VISION_DIM], "moonvit.projector.weight", "vision", -1, "vision.projected")


def build_ffn(b: Builder, prefix: str, layer: int, attn_res: str, is_dense: bool) -> str:
    ffn_norm = b.rmsnorm(f"{prefix}.ffn_norm", "FFN RMSNorm", attn_res, HIDDEN,
                         f"model.layers.{layer}.post_attention_layernorm.weight", "mlp", layer, f"{prefix}.ffn_norm")
    if is_dense:
        gate = b.linear(f"{prefix}.gate", "Gate projection", ffn_norm, [T, EXPERT_FF * 2], [EXPERT_FF * 2, HIDDEN],
                        f"model.layers.{layer}.mlp.gate_proj.weight", "mlp", layer, f"{prefix}.gate")
        up = b.linear(f"{prefix}.up", "Up projection", ffn_norm, [T, EXPERT_FF * 2], [EXPERT_FF * 2, HIDDEN],
                      f"model.layers.{layer}.mlp.up_proj.weight", "mlp", layer, f"{prefix}.up")
        act = b.tensor(f"{prefix}.situ", [T, EXPERT_FF * 2], "activation", "SiTU-GLU")
        b.node(f"{prefix}.situ_op", "silu", "SiTU-GLU", [gate], act, "mlp", layer, {})
        fused = b.tensor(f"{prefix}.fused", [T, EXPERT_FF * 2], "activation", "Gate × Up")
        b.node(f"{prefix}.mul_op", "multiply", "Gate × Up", [act, up], fused, "mlp", layer, {})
        ffn_out = b.linear(f"{prefix}.down", "Down projection", fused, [T, HIDDEN], [HIDDEN, EXPERT_FF * 2],
                           f"model.layers.{layer}.mlp.down_proj.weight", "mlp", layer, f"{prefix}.mlp_out")
    else:
        router = b.linear(f"{prefix}.moe_router", "MoE router", ffn_norm, [T, MOE_EXPERTS], [MOE_EXPERTS, HIDDEN],
                          f"model.layers.{layer}.mlp.router.weight", "mlp", layer, f"{prefix}.router")
        topk = b.tensor(f"{prefix}.topk", [T, ACTIVE_EXPERTS], "activation", f"Top-{ACTIVE_EXPERTS}")
        b.node(f"{prefix}.topk_op", "topk", f"Top-{ACTIVE_EXPERTS}", [router], topk, "mlp", layer, {"top_k": ACTIVE_EXPERTS, "experts": MOE_EXPERTS})
        lat_in = b.linear(f"{prefix}.latent_down", "Latent MoE down", ffn_norm, [T, LATENT_DIM], [LATENT_DIM, HIDDEN],
                          f"model.layers.{layer}.mlp.latent_down.weight", "mlp", layer, f"{prefix}.lat_in")
        w_exp = b.param(f"model.layers.{layer}.mlp.experts.weight", [MOE_EXPERTS, LATENT_DIM, EXPERT_FF])
        routed_lat = b.tensor(f"{prefix}.routed_lat", [T, LATENT_DIM], "activation", "LatentMoE experts")
        b.node(f"{prefix}.experts_op", "moe_experts", f"{MOE_EXPERTS} LatentMoE experts · top-{ACTIVE_EXPERTS}",
               [lat_in, topk], routed_lat, "mlp", layer, {
                   "weight": w_exp, "experts": MOE_EXPERTS, "active": ACTIVE_EXPERTS,
                   "expert_dim": EXPERT_FF, "activation": "situ_glu",
               })
        routed = b.linear(f"{prefix}.latent_up", "Latent MoE up", routed_lat, [T, HIDDEN], [HIDDEN, LATENT_DIM],
                          f"model.layers.{layer}.mlp.latent_up.weight", "mlp", layer, f"{prefix}.routed")
        sh_up = b.linear(f"{prefix}.shared_up", "Shared expert up", ffn_norm, [T, EXPERT_FF * SHARED_EXPERTS], [EXPERT_FF * SHARED_EXPERTS, HIDDEN],
                         f"model.layers.{layer}.mlp.shared_experts.up.weight", "mlp", layer, f"{prefix}.sh_up")
        sh_down = b.linear(f"{prefix}.shared_down", "Shared expert down", sh_up, [T, HIDDEN], [HIDDEN, EXPERT_FF * SHARED_EXPERTS],
                           f"model.layers.{layer}.mlp.shared_experts.down.weight", "mlp", layer, f"{prefix}.sh_down")
        ffn_out = b.tensor(f"{prefix}.moe_add", [T, HIDDEN], "activation", "Routed + shared")
        b.node(f"{prefix}.moe_sum_op", "add", "Routed + shared", [routed, sh_down], ffn_out, "mlp", layer, {})

    res_out = b.tensor(f"{prefix}.ffn_res", [T, HIDDEN], "activation", "AttnRes residual")
    b.node(f"{prefix}.ffn_res_op", "residual_add", "MLP residual", [attn_res, ffn_out], res_out, "mlp", layer, {})
    return res_out


def build_kda_layer(b: Builder, layer: int, residual: str, is_dense: bool, label: str) -> str:
    prefix = f"L{layer}"
    if layer > 0:
        in_t = b.tensor(f"{prefix}.input", [T, HIDDEN], "input", f"{label} input")
        b.node(f"{prefix}.input_node", "input", f"{label} residual in", [], in_t, "attention", layer, {})
        b.edges.append({"from": b.producers[residual], "to": f"{prefix}.input_node", "tensor": residual, "kind": "residual"})
        residual = in_t

    norm = b.rmsnorm(f"{prefix}.attn_norm", "Attention RMSNorm", residual, HIDDEN, f"model.layers.{layer}.norm.weight", "attention", layer, f"{prefix}.attn_norm")
    d_inner = HEADS * HEAD_DIM
    q = b.linear(f"{prefix}.q_proj", "Q projection", norm, [T, d_inner], [d_inner, HIDDEN], f"model.layers.{layer}.kda.q.weight", "attention", layer, f"{prefix}.q")
    k = b.linear(f"{prefix}.k_proj", "K projection", norm, [T, d_inner], [d_inner, HIDDEN], f"model.layers.{layer}.kda.k.weight", "attention", layer, f"{prefix}.k")
    v = b.linear(f"{prefix}.v_proj", "V projection", norm, [T, d_inner], [d_inner, HIDDEN], f"model.layers.{layer}.kda.v.weight", "attention", layer, f"{prefix}.v")
    alpha = b.linear(f"{prefix}.decay_proj", "Decay α gate", norm, [T, HEADS], [HEADS, HIDDEN], f"model.layers.{layer}.kda.alpha.weight", "attention", layer, f"{prefix}.alpha")
    beta = b.linear(f"{prefix}.beta_proj", "Write β gate", norm, [T, HEADS], [HEADS, HIDDEN], f"model.layers.{layer}.kda.beta.weight", "attention", layer, f"{prefix}.beta")

    qh = b.tensor(f"{prefix}.q_heads", [HEADS, T, HEAD_DIM], "activation", "Q heads")
    kh = b.tensor(f"{prefix}.k_heads", [HEADS, T, HEAD_DIM], "activation", "K heads")
    vh = b.tensor(f"{prefix}.v_heads", [HEADS, T, HEAD_DIM], "activation", "V heads")
    b.node(f"{prefix}.q_r", "reshape_heads", "Q heads", [q], qh, "attention", layer, {"heads": HEADS, "head_dim": HEAD_DIM})
    b.node(f"{prefix}.k_r", "reshape_heads", "K heads", [k], kh, "attention", layer, {"heads": HEADS, "head_dim": HEAD_DIM})
    b.node(f"{prefix}.v_r", "reshape_heads", "V heads", [v], vh, "attention", layer, {"heads": HEADS, "head_dim": HEAD_DIM})

    scan = b.tensor(f"{prefix}.kda_out", [HEADS, T, HEAD_DIM], "activation", "KDA Delta scan")
    b.node(f"{prefix}.kda_scan", "delta_scan", "KDA Delta scan", [qh, kh, vh, alpha, beta], scan, "attention", layer, {"heads": HEADS, "head_dim": HEAD_DIM})
    flat = b.tensor(f"{prefix}.flat", [T, d_inner], "activation", "Concat heads")
    b.node(f"{prefix}.concat", "concat_heads", "Concat heads", [scan], flat, "attention", layer, {"heads": HEADS, "head_dim": HEAD_DIM})
    o_proj = b.linear(f"{prefix}.o_proj", "Attn output", flat, [T, HIDDEN], [HIDDEN, d_inner], f"model.layers.{layer}.kda.o.weight", "attention", layer, f"{prefix}.attn_out")
    attn_res = b.tensor(f"{prefix}.attn_res", [T, HIDDEN], "activation", "AttnRes residual")
    b.node(f"{prefix}.attn_res_op", "residual_add", "Attention residual", [residual, o_proj], attn_res, "attention", layer, {})
    return build_ffn(b, prefix, layer, attn_res, is_dense)


def build_mla_layer(b: Builder, layer: int, residual: str, label: str) -> str:
    prefix = f"L{layer}"
    in_t = b.tensor(f"{prefix}.input", [T, HIDDEN], "input", f"{label} input")
    b.node(f"{prefix}.input_node", "input", f"{label} residual in", [], in_t, "attention", layer, {})
    b.edges.append({"from": b.producers[residual], "to": f"{prefix}.input_node", "tensor": residual, "kind": "residual"})
    norm = b.rmsnorm(f"{prefix}.attn_norm", "Attention RMSNorm", in_t, HIDDEN, f"model.layers.{layer}.norm.weight", "attention", layer, f"{prefix}.attn_norm")

    q_a = b.linear(f"{prefix}.wq_a", "Q down-projection", norm, [T, Q_LORA], [Q_LORA, HIDDEN], f"model.layers.{layer}.mla.q_a.weight", "attention", layer, f"{prefix}.q_a")
    q_an = b.rmsnorm(f"{prefix}.q_norm", "Q RMSNorm", q_a, Q_LORA, f"model.layers.{layer}.mla.q_norm.weight", "attention", layer, f"{prefix}.q_norm")
    q_b = b.linear(f"{prefix}.wq_b", "Q up-projection", q_an, [T, HEADS * HEAD_DIM], [HEADS * HEAD_DIM, Q_LORA], f"model.layers.{layer}.mla.q_b.weight", "attention", layer, f"{prefix}.q")

    kv_a = b.linear(f"{prefix}.wkv_a", "KV latent projection", norm, [T, KV_LORA], [KV_LORA, HIDDEN], f"model.layers.{layer}.mla.kv_a.weight", "attention", layer, f"{prefix}.kv_a")
    kv_an = b.rmsnorm(f"{prefix}.kv_norm", "KV RMSNorm", kv_a, KV_LORA, f"model.layers.{layer}.mla.kv_norm.weight", "attention", layer, f"{prefix}.kv_norm")
    k_b = b.linear(f"{prefix}.wk_b", "K projection", kv_an, [T, HEADS * HEAD_DIM], [HEADS * HEAD_DIM, KV_LORA], f"model.layers.{layer}.mla.k_b.weight", "attention", layer, f"{prefix}.k")
    v_b = b.linear(f"{prefix}.wv_b", "V projection", kv_an, [T, HEADS * HEAD_DIM], [HEADS * HEAD_DIM, KV_LORA], f"model.layers.{layer}.mla.v_b.weight", "attention", layer, f"{prefix}.v")

    qh = b.tensor(f"{prefix}.q_h", [HEADS, T, HEAD_DIM], "activation", "Q heads")
    kh = b.tensor(f"{prefix}.k_h", [HEADS, T, HEAD_DIM], "activation", "K heads")
    vh = b.tensor(f"{prefix}.v_h", [HEADS, T, HEAD_DIM], "activation", "V heads")
    b.node(f"{prefix}.q_r", "reshape_heads", "Q heads", [q_b], qh, "attention", layer, {"heads": HEADS, "head_dim": HEAD_DIM})
    b.node(f"{prefix}.k_r", "reshape_heads", "K heads", [k_b], kh, "attention", layer, {"heads": HEADS, "head_dim": HEAD_DIM})
    b.node(f"{prefix}.v_r", "reshape_heads", "V heads", [v_b], vh, "attention", layer, {"heads": HEADS, "head_dim": HEAD_DIM})

    sc = b.tensor(f"{prefix}.qk", [HEADS, T, T], "activation", "QKᵀ dot products")
    b.node(f"{prefix}.qk_dot", "qk_dot", "QKᵀ dot products", [qh, kh], sc, "attention", layer, {"heads": HEADS})
    ms = b.tensor(f"{prefix}.mask", [HEADS, T, T], "activation", "Causal mask")
    b.node(f"{prefix}.mask_op", "causal_mask", "Causal mask", [sc], ms, "attention", layer, {"heads": HEADS})
    pr = b.tensor(f"{prefix}.probs", [HEADS, T, T], "activation", "Attention softmax")
    b.node(f"{prefix}.sm_op", "softmax", "Attention softmax", [ms], pr, "attention", layer, {"heads": HEADS})
    av = b.tensor(f"{prefix}.av", [HEADS, T, HEAD_DIM], "activation", "A · V")
    b.node(f"{prefix}.av_op", "weighted_values", "A · V", [pr, vh], av, "attention", layer, {"heads": HEADS})
    cc = b.tensor(f"{prefix}.concat", [T, HEADS * HEAD_DIM], "activation", "Concat heads")
    b.node(f"{prefix}.cc_op", "concat_heads", "Concat heads", [av], cc, "attention", layer, {"heads": HEADS, "head_dim": HEAD_DIM})
    o_proj = b.linear(f"{prefix}.o_proj", "Attn output", cc, [T, HIDDEN], [HIDDEN, HEADS * HEAD_DIM], f"model.layers.{layer}.mla.o.weight", "attention", layer, f"{prefix}.attn_out")
    attn_res = b.tensor(f"{prefix}.attn_res", [T, HIDDEN], "activation", "Gated MLA residual")
    b.node(f"{prefix}.attn_res_op", "gated_residual", "Gated residual", [in_t, o_proj], attn_res, "attention", layer, {})
    return build_ffn(b, prefix, layer, attn_res, is_dense=False)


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

    out0 = build_kda_layer(b, 0, merged, is_dense=True, label="L1 Dense KDA")
    out1 = build_kda_layer(b, 1, out0, is_dense=False, label="KDA + LatentMoE")
    out3 = build_mla_layer(b, 3, out1, label="Gated MLA + LatentMoE")

    final_norm = b.rmsnorm("final.norm", "Final RMSNorm", out3, HIDDEN, "model.norm.weight", "output", -1, "final.norm_out")
    b.linear("final.lm_head", "LM head", final_norm, [T, VOCAB], [VOCAB, HIDDEN], "lm_head.weight", "output", -1, "final.logits")

    mla_layers = {i for i in range(3, 88, 4)} | {90, 92}  # 22 + 2 = 24 Gated MLA, 69 KDA
    schedule = [
        {"layer": i, "attention": "full" if i in mla_layers else "kda", "kv": "none", "dense": i == 0, "engram": False}
        for i in range(LAYERS)
    ]

    skeleton = {
        "schema_version": "0.1.0",
        "format": "llm-dataflow-skeleton",
        "mode": "structure",
        "model": {
            "id": "kimi-k3",
            "name": "Kimi K3 (2.8T / 104B LatentMoE)",
            "architecture": "kimi_k3",
            "config": {
                "model_type": "kimi_k3",
                "hidden_size": HIDDEN,
                "num_hidden_layers": LAYERS,
                "num_attention_heads": HEADS,
                "head_dim": HEAD_DIM,
                "q_lora_rank": Q_LORA,
                "kv_lora_rank": KV_LORA,
                "num_experts": MOE_EXPERTS,
                "num_experts_per_tok": ACTIVE_EXPERTS,
                "n_shared_experts": SHARED_EXPERTS,
                "latent_moe_dim": LATENT_DIM,
                "expert_hidden_size": EXPERT_FF,
                "max_position_embeddings": 1048576,
                "vocab_size": VOCAB,
            },
            "layer_mode": "representative",
            "layer_labels": {
                "0": "L1 · Dense\nKDA Linear",
                "1": "KDA Linear\n896 LatentMoE",
                "3": "Gated MLA\n896 LatentMoE",
            },
            "layer_schedule": schedule,
            "layer_details": {
                "0": {"attention": "kda", "kv": "none", "dense": True, "engram": False},
                "1": {"attention": "kda", "kv": "none", "dense": False, "engram": False},
                "3": {"attention": "full", "kv": "none", "dense": False, "engram": False},
            },
            "layer_map_title": "93-layer forward order (69 KDA linear + 24 Gated MLA)",
            "card_lines": [
                "93 layers (69 KDA linear + 24 Gated MLA q=1536/kv=512) · 96 heads × 128",
                "MoonViT-V2 (1,152) + LatentMoE (896 experts, top-16 + 2 shared, dim 3,072)",
                "AttnRes + SiTU-GLU · 1M context · 2.8T total / 104B active",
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
