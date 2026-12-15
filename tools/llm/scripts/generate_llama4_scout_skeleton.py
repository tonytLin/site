#!/usr/bin/env python3
"""Generate a static Meta Llama 4 Scout (109B / 17B MoE) multimodal data-flow skeleton."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "tools/llm/assets/skeletons/llama-4-scout.json"

# Sequence lengths (representative): 8 text + 4 pooled vision = 12 merged multimodal tokens
T_TEXT = 8
VISION_PATCH = 14
VISION_GRID = 4
VISION_IMG = VISION_GRID * VISION_PATCH  # 56x56 -> 4x4 = 16 patches
T_VISION_RAW = VISION_GRID * VISION_GRID  # 16
VISION_POOL = 2
T_VISION = T_VISION_RAW // (VISION_POOL * VISION_POOL)  # 4 pooled vision tokens
T = T_TEXT + T_VISION  # 12

# Decoder (Meta Llama 4 Scout 109B total / 17B active)
HIDDEN = 5120
LAYERS = 48
Q_HEADS = 40
KV_HEADS = 8
HEAD_DIM = 128
EXPERT_FF = 8192
MOE_EXPERTS = 16
ACTIVE_EXPERTS = 1
SHARED_EXPERTS = 1
CHUNK_WINDOW = 8192
GLOBAL_EVERY_N = 4
VOCAB = 202048
MAX_POS = 10485760  # 10M context

# Early-fusion MetaCLIP Vision Encoder (ViT-L/14)
VISION_DIM = 1408
VISION_HEADS = 16
VISION_HEAD_DIM = 88  # 16 * 88 = 1408
VISION_INTER = 5632
VISION_LAYERS = 34


class Builder:
    def __init__(self):
        self.tensors: dict[str, dict] = {}
        self.nodes: list[dict] = []
        self.edges: list[dict] = []
        self.producers: dict[str, str] = {}

    def tensor(self, tid: str, shape: list[int], role: str = "activation", label: str | None = None, dtype: str = "bfloat16"):
        self.tensors[tid] = {
            "id": tid,
            "label": label or tid,
            "shape": [int(x) for x in shape],
            "dtype": dtype,
            "role": role,
        }
        return tid

    def param(self, name: str, shape: list[int], dtype: str = "bfloat16"):
        tid = "param." + name
        if tid not in self.tensors:
            self.tensors[tid] = {
                "id": tid,
                "label": name,
                "shape": [int(x) for x in shape],
                "dtype": dtype,
                "role": "parameter",
            }
        return tid

    def node(self, nid: str, op: str, label: str, inputs: list[str], output: str,
             section: str, layer: int, attrs: dict | None = None):
        for tid in inputs:
            if tid in self.producers:
                self.edges.append({"from": self.producers[tid], "to": nid, "tensor": tid, "kind": "data"})
        self.nodes.append({
            "id": nid,
            "op": op,
            "label": label,
            "section": section,
            "layer": layer,
            "inputs": list(inputs),
            "output": output,
            "attrs": attrs or {},
        })
        self.producers[output] = nid
        return output

    def rmsnorm(self, nid: str, label: str, inp: str, dim: int, weight_name: str | None,
                section: str, layer: int, out_id: str, **extra):
        out = self.tensor(out_id, list(self.tensors[inp]["shape"]), "activation", label)
        attrs: dict = {
            "epsilon": 1e-5,
            "operation": "x / rms(x) * γ" if weight_name else "x / rms(x)",
            **extra,
        }
        if weight_name:
            attrs["weight"] = self.param(weight_name, [dim], dtype="float32")
        return self.node(nid, "rmsnorm", label, [inp], out, section, layer, attrs)

    def layernorm(self, nid: str, label: str, inp: str, dim: int, weight_name: str,
                  section: str, layer: int, out_id: str, **extra):
        w = self.param(weight_name, [dim], dtype="float32")
        out = self.tensor(out_id, list(self.tensors[inp]["shape"]), "activation", label)
        return self.node(nid, "layernorm", label, [inp], out, section, layer, {
            "weight": w,
            "epsilon": 1e-5,
            "operation": "(x - μ) / √(σ² + ε) * γ + β",
            **extra,
        })

    def linear(self, nid: str, label: str, inp: str, out_features: int, in_features: int,
               weight_name: str, section: str, layer: int, out_id: str, dtype: str = "bfloat16", **extra):
        in_shape = list(self.tensors[inp]["shape"])
        out_shape = in_shape[:-1] + [int(out_features)]
        w = self.param(weight_name, [int(out_features), int(in_features)], dtype=dtype)
        out = self.tensor(out_id, out_shape, "activation", label)
        return self.node(nid, "linear", label, [inp], out, section, layer, {
            "weight": w,
            "input_features": int(in_features),
            "output_features": int(out_features),
            "operation": "X @ Wᵀ",
            **extra,
        })


def build_vision_branch(b: Builder) -> str:
    """Build representative MetaCLIP ViT vision encoder + 2D pixel-shuffle pool + early-fusion projector."""
    img = b.tensor("input.image", [3, VISION_IMG, VISION_IMG], "input", "Input RGB image")
    pe_w = b.param("vision_model.patch_embedding.weight", [VISION_DIM, 3, VISION_PATCH, VISION_PATCH])
    patches = b.tensor("vision.patches", [T_VISION_RAW, VISION_DIM], "activation", "MetaCLIP patch tokens")
    b.node("vision.patch_embed", "patch_embed", "MetaCLIP patch embed", [img], patches, "vision", -1, {
        "weight": pe_w,
        "patch_size": VISION_PATCH,
        "stride": VISION_PATCH,
        "grid_h": VISION_GRID,
        "grid_w": VISION_GRID,
        "vision_layers": VISION_LAYERS,
    })

    v_norm1 = b.layernorm("vision.pre_attn_norm", "ViT pre-attn norm", patches, VISION_DIM,
                          "vision_model.model.layers.0.input_layernorm.weight", "vision", -1, "vision.pre_attn")
    vq = b.linear("vision.q_proj", "ViT Q projection", v_norm1, VISION_DIM, VISION_DIM,
                  "vision_model.model.layers.0.self_attn.q_proj.weight", "vision", -1, "vision.q")
    vk = b.linear("vision.k_proj", "ViT K projection", v_norm1, VISION_DIM, VISION_DIM,
                  "vision_model.model.layers.0.self_attn.k_proj.weight", "vision", -1, "vision.k")
    vv = b.linear("vision.v_proj", "ViT V projection", v_norm1, VISION_DIM, VISION_DIM,
                  "vision_model.model.layers.0.self_attn.v_proj.weight", "vision", -1, "vision.v")

    vq_h = b.tensor("vision.q_heads", [VISION_HEADS, T_VISION_RAW, VISION_HEAD_DIM], "activation", "ViT Q heads")
    vk_h = b.tensor("vision.k_heads", [VISION_HEADS, T_VISION_RAW, VISION_HEAD_DIM], "activation", "ViT K heads")
    vv_h = b.tensor("vision.v_heads", [VISION_HEADS, T_VISION_RAW, VISION_HEAD_DIM], "activation", "ViT V heads")
    b.node("vision.q_reshape", "reshape_heads", "ViT Q heads", [vq], vq_h, "vision", -1,
           {"heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})
    b.node("vision.k_reshape", "reshape_heads", "ViT K heads", [vk], vk_h, "vision", -1,
           {"heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})
    b.node("vision.v_reshape", "reshape_heads", "ViT V heads", [vv], vv_h, "vision", -1,
           {"heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})

    v_scores = b.tensor("vision.scores", [VISION_HEADS, T_VISION_RAW, T_VISION_RAW], "activation", "ViT QK scores")
    b.node("vision.qk_dot", "qk_dot", "ViT QKᵀ", [vq_h, vk_h], v_scores, "vision", -1,
           {"heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})
    v_scaled = b.tensor("vision.scores_scaled", [VISION_HEADS, T_VISION_RAW, T_VISION_RAW], "activation", "ViT scaled scores")
    b.node("vision.scale", "scale", "Scale 1/√d", [v_scores], v_scaled, "vision", -1,
           {"factor": 1.0 / (VISION_HEAD_DIM ** 0.5), "heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})
    v_probs = b.tensor("vision.probs", [VISION_HEADS, T_VISION_RAW, T_VISION_RAW], "activation", "ViT attn probs")
    b.node("vision.softmax", "softmax", "ViT softmax", [v_scaled], v_probs, "vision", -1,
           {"axis": -1, "heads": VISION_HEADS})
    v_weighted = b.tensor("vision.weighted", [VISION_HEADS, T_VISION_RAW, VISION_HEAD_DIM], "activation", "ViT weighted V")
    b.node("vision.weighted_values", "weighted_values", "ViT A · V", [v_probs, vv_h], v_weighted, "vision", -1,
           {"heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})
    v_concat = b.tensor("vision.concat", [T_VISION_RAW, VISION_DIM], "activation", "ViT concat heads")
    b.node("vision.concat_heads", "concat_heads", "Concat heads", [v_weighted], v_concat, "vision", -1,
           {"heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})
    v_attn_out = b.linear("vision.o_proj", "ViT attn output", v_concat, VISION_DIM, VISION_DIM,
                          "vision_model.model.layers.0.self_attn.o_proj.weight", "vision", -1, "vision.attn_out")
    v_attn_res = b.tensor("vision.attn_residual", [T_VISION_RAW, VISION_DIM], "activation", "ViT attn residual")
    b.node("vision.attn_residual_add", "residual_add", "ViT attn residual", [patches, v_attn_out], v_attn_res, "vision", -1, {})

    v_norm2 = b.layernorm("vision.pre_ffn_norm", "ViT pre-MLP norm", v_attn_res, VISION_DIM,
                          "vision_model.model.layers.0.post_attention_layernorm.weight", "vision", -1, "vision.pre_ffn")
    v_up = b.linear("vision.mlp_up", "ViT MLP up", v_norm2, VISION_INTER, VISION_DIM,
                    "vision_model.model.layers.0.mlp.fc1.weight", "vision", -1, "vision.mlp_up")
    v_gelu = b.tensor("vision.mlp_gelu", [T_VISION_RAW, VISION_INTER], "activation", "ViT GELU")
    b.node("vision.mlp_gelu_op", "gelu", "GELU", [v_up], v_gelu, "vision", -1, {})
    v_down = b.linear("vision.mlp_down", "ViT MLP down", v_gelu, VISION_DIM, VISION_INTER,
                      "vision_model.model.layers.0.mlp.fc2.weight", "vision", -1, "vision.mlp_down")
    v_ffn_res = b.tensor("vision.ffn_residual", [T_VISION_RAW, VISION_DIM], "activation", "ViT block output")
    b.node("vision.ffn_residual_add", "residual_add", "ViT MLP residual", [v_attn_res, v_down], v_ffn_res, "vision", -1, {})

    # 2x2 pixel-shuffle spatial downsample + early-fusion projector into 5120-d decoder space
    v_pooled = b.tensor("vision.pooled", [T_VISION, VISION_DIM], "activation", "2×2 pixel-shuffle tokens")
    b.node("vision.pool2d", "pool2d", "2×2 spatial pool", [v_ffn_res], v_pooled, "vision", -1, {
        "kernel_size": VISION_POOL,
        "stride": VISION_POOL,
        "grid_h": VISION_GRID,
        "grid_w": VISION_GRID,
        "pool_type": "pixel_shuffle",
    })
    v_proj = b.linear("vision.projector", "Multi-modal projector", v_pooled, HIDDEN, VISION_DIM,
                      "multi_modal_projector.linear_1.weight", "vision", -1, "vision.projected")
    return v_proj


def build_decoder_layer(b: Builder, layer: int, residual: str, is_global_nope: bool, label: str) -> str:
    prefix = f"L{layer}"
    if layer > 0:
        in_res = b.tensor(f"{prefix}.input", [T, HIDDEN], "input", f"{label} input")
        b.node(f"{prefix}.input_node", "input", f"{label} residual in", [], in_res, "attention", layer, {})
        b.edges.append({
            "from": b.producers[residual],
            "to": f"{prefix}.input_node",
            "tensor": residual,
            "kind": "residual",
            "representative": True,
        })
        residual = in_res

    pre_attn = b.rmsnorm(
        f"{prefix}.pre_attn_norm", "Pre-attn RMSNorm", residual, HIDDEN,
        f"language_model.model.layers.{layer}.input_layernorm.weight", "attention", layer, f"{prefix}.pre_attn",
    )

    q_dim = Q_HEADS * HEAD_DIM
    kv_dim = KV_HEADS * HEAD_DIM
    q = b.linear(
        f"{prefix}.q_proj", "Q projection", pre_attn, q_dim, HIDDEN,
        f"language_model.model.layers.{layer}.self_attn.q_proj.weight", "attention", layer, f"{prefix}.q",
    )
    k = b.linear(
        f"{prefix}.k_proj", "K projection", pre_attn, kv_dim, HIDDEN,
        f"language_model.model.layers.{layer}.self_attn.k_proj.weight", "attention", layer, f"{prefix}.k",
    )
    v = b.linear(
        f"{prefix}.v_proj", "V projection", pre_attn, kv_dim, HIDDEN,
        f"language_model.model.layers.{layer}.self_attn.v_proj.weight", "attention", layer, f"{prefix}.v",
    )

    qh = b.tensor(f"{prefix}.q_heads", [Q_HEADS, T, HEAD_DIM], "activation", "Q heads")
    kh = b.tensor(f"{prefix}.k_heads", [KV_HEADS, T, HEAD_DIM], "activation", "K heads")
    vh = b.tensor(f"{prefix}.v_heads", [KV_HEADS, T, HEAD_DIM], "activation", "V heads")
    b.node(f"{prefix}.q_reshape", "reshape_heads", "Q heads", [q], qh, "attention", layer,
           {"heads": Q_HEADS, "head_dim": HEAD_DIM})
    b.node(f"{prefix}.k_reshape", "reshape_heads", "K heads", [k], kh, "attention", layer,
           {"heads": KV_HEADS, "head_dim": HEAD_DIM})
    b.node(f"{prefix}.v_reshape", "reshape_heads", "V heads", [v], vh, "attention", layer,
           {"heads": KV_HEADS, "head_dim": HEAD_DIM})

    if not is_global_nope:
        # Chunked RoPE layer: RoPE -> QK RMSNorm (Llama 4 iRoPE local layer)
        q_rot = b.tensor(f"{prefix}.q_rope", [Q_HEADS, T, HEAD_DIM], "activation", "Q RoPE")
        b.node(f"{prefix}.q_rope_op", "rope", "Q RoPE", [qh], q_rot, "attention", layer,
               {"heads": Q_HEADS, "head_dim": HEAD_DIM, "theta": 500000.0})
        k_rot = b.tensor(f"{prefix}.k_rope", [KV_HEADS, T, HEAD_DIM], "activation", "K RoPE")
        b.node(f"{prefix}.k_rope_op", "rope", "K RoPE", [kh], k_rot, "attention", layer,
               {"heads": KV_HEADS, "head_dim": HEAD_DIM, "theta": 500000.0})
        q_ready = b.rmsnorm(
            f"{prefix}.q_norm", "Q RMSNorm", q_rot, HEAD_DIM, None,
            "attention", layer, f"{prefix}.q_norm", heads=Q_HEADS, head_dim=HEAD_DIM,
        )
        k_ready = b.rmsnorm(
            f"{prefix}.k_norm", "K RMSNorm", k_rot, HEAD_DIM, None,
            "attention", layer, f"{prefix}.k_norm", heads=KV_HEADS, head_dim=HEAD_DIM,
        )
    else:
        # Global NoPE layer: No RoPE + QK-Norm + dynamic log-position temperature tuning for 10M context
        q_n = b.rmsnorm(
            f"{prefix}.q_norm", "Q RMSNorm", qh, HEAD_DIM, None,
            "attention", layer, f"{prefix}.q_norm", heads=Q_HEADS, head_dim=HEAD_DIM,
        )
        k_ready = b.rmsnorm(
            f"{prefix}.k_norm", "K RMSNorm", kh, HEAD_DIM, None,
            "attention", layer, f"{prefix}.k_norm", heads=KV_HEADS, head_dim=HEAD_DIM,
        )
        q_ready = b.tensor(f"{prefix}.q_temp", [Q_HEADS, T, HEAD_DIM], "activation", "Temperature-tuned Q")
        b.node(f"{prefix}.q_norm_temp", "scale", "NoPE temp tune", [q_n], q_ready, "attention", layer, {
            "temperature_tuning": True,
            "floor_scale": CHUNK_WINDOW,
            "attn_scale": 0.1,
            "formula": "1 + 0.1 * log(floor(pos / 8192) + 1)",
            "heads": Q_HEADS,
            "head_dim": HEAD_DIM,
        })

    groups = Q_HEADS // KV_HEADS
    k_rep = b.tensor(f"{prefix}.k_expanded", [Q_HEADS, T, HEAD_DIM], "activation", "K repeated for GQA")
    v_rep = b.tensor(f"{prefix}.v_expanded", [Q_HEADS, T, HEAD_DIM], "activation", "V repeated for GQA")
    b.node(f"{prefix}.k_repeat", "repeat_kv", "Repeat K heads", [k_ready], k_rep, "attention", layer,
           {"groups": groups, "heads": Q_HEADS, "head_dim": HEAD_DIM})
    b.node(f"{prefix}.v_repeat", "repeat_kv", "Repeat V heads", [vh], v_rep, "attention", layer,
           {"groups": groups, "heads": Q_HEADS, "head_dim": HEAD_DIM})

    scores = b.tensor(f"{prefix}.scores", [Q_HEADS, T, T], "activation", "QK scores")
    b.node(f"{prefix}.qk_dot", "qk_dot", "QKᵀ", [q_ready, k_rep], scores, "attention", layer,
           {"heads": Q_HEADS, "head_dim": HEAD_DIM})
    scaled = b.tensor(f"{prefix}.scores_scaled", [Q_HEADS, T, T], "activation", "Scaled scores")
    b.node(f"{prefix}.scale", "scale", "Scale 1/√d", [scores], scaled, "attention", layer,
           {"factor": 1.0 / (HEAD_DIM ** 0.5), "heads": Q_HEADS, "head_dim": HEAD_DIM})
    masked = b.tensor(f"{prefix}.scores_masked", [Q_HEADS, T, T], "activation", "Masked scores")
    b.node(
        f"{prefix}.mask", "causal_mask",
        "Causal mask" if is_global_nope else f"Sliding mask ({CHUNK_WINDOW})",
        [scaled], masked, "attention", layer,
        {"sliding_window": None if is_global_nope else CHUNK_WINDOW, "heads": Q_HEADS},
    )
    probs = b.tensor(f"{prefix}.probs", [Q_HEADS, T, T], "activation", "Attention probabilities")
    b.node(f"{prefix}.softmax", "softmax", "Attention softmax", [masked], probs, "attention", layer,
           {"axis": -1, "heads": Q_HEADS})
    weighted = b.tensor(f"{prefix}.weighted", [Q_HEADS, T, HEAD_DIM], "activation", "Weighted values")
    b.node(f"{prefix}.weighted_values", "weighted_values", "A · V", [probs, v_rep], weighted, "attention", layer,
           {"heads": Q_HEADS, "head_dim": HEAD_DIM})
    concat = b.tensor(f"{prefix}.concat", [T, q_dim], "activation", "Concatenated heads")
    b.node(f"{prefix}.concat_heads", "concat_heads", "Concat heads", [weighted], concat, "attention", layer,
           {"heads": Q_HEADS, "head_dim": HEAD_DIM})
    attn_out = b.linear(
        f"{prefix}.o_proj", "Attn output", concat, HIDDEN, q_dim,
        f"language_model.model.layers.{layer}.self_attn.o_proj.weight", "attention", layer, f"{prefix}.attn_out",
    )
    attn_res = b.tensor(f"{prefix}.attn_residual", [T, HIDDEN], "activation", "Attention residual")
    b.node(f"{prefix}.attn_residual_add", "residual_add", "Attn residual", [residual, attn_out],
           attn_res, "attention", layer, {})

    # Pre-FFN RMSNorm + 16-expert SwiGLU MoE (top-1 routed + 1 shared expert)
    pre_ffn = b.rmsnorm(
        f"{prefix}.pre_ffn_norm", "Pre-FFN RMSNorm", attn_res, HIDDEN,
        f"language_model.model.layers.{layer}.post_attention_layernorm.weight", "mlp", layer, f"{prefix}.pre_ffn",
    )
    router_logits = b.linear(
        f"{prefix}.moe_gate", "MoE router", pre_ffn, MOE_EXPERTS, HIDDEN,
        f"language_model.model.layers.{layer}.feed_forward.router.weight", "mlp", layer, f"{prefix}.moe_logits",
        dtype="float32",
    )
    route = b.tensor(f"{prefix}.moe_route", [T, ACTIVE_EXPERTS], "activation", "Top-1 sigmoid gate")
    b.node(f"{prefix}.route", "topk", "Top-1 router", [router_logits], route, "mlp", layer, {
        "experts": MOE_EXPERTS, "top_k": ACTIVE_EXPERTS, "scoring": "sigmoid",
    })
    w_exp = b.param(f"language_model.model.layers.{layer}.feed_forward.experts.gate_up_proj", [MOE_EXPERTS, HIDDEN, EXPERT_FF * 2])
    routed = b.tensor(f"{prefix}.moe_routed", [T, HIDDEN], "activation", "Routed SwiGLU expert output")
    b.node(f"{prefix}.experts", "moe_experts", f"{MOE_EXPERTS} SwiGLU experts · top-{ACTIVE_EXPERTS}",
           [pre_ffn, route], routed, "mlp", layer, {
               "weight": w_exp,
               "experts": MOE_EXPERTS,
               "active": ACTIVE_EXPERTS,
               "expert_dim": EXPERT_FF,
               "activation": "SwiGLU",
           })

    # Always-active shared SwiGLU expert
    sg = b.linear(
        f"{prefix}.shared_gate", "Shared expert gate", pre_ffn, EXPERT_FF, HIDDEN,
        f"language_model.model.layers.{layer}.feed_forward.shared_expert.gate_proj.weight", "mlp", layer, f"{prefix}.shared_gate",
    )
    su = b.linear(
        f"{prefix}.shared_up", "Shared expert up", pre_ffn, EXPERT_FF, HIDDEN,
        f"language_model.model.layers.{layer}.feed_forward.shared_expert.up_proj.weight", "mlp", layer, f"{prefix}.shared_up",
    )
    sa = b.tensor(f"{prefix}.shared_act", [T, EXPERT_FF], "activation", "SiLU(gate) × up")
    b.node(f"{prefix}.shared_act", "swiglu", "SiLU(gate) × up", [sg, su], sa, "mlp", layer, {})
    sd = b.linear(
        f"{prefix}.shared_down", "Shared expert down", sa, HIDDEN, EXPERT_FF,
        f"language_model.model.layers.{layer}.feed_forward.shared_expert.down_proj.weight", "mlp", layer, f"{prefix}.shared_down",
    )

    ffn_out = b.tensor(f"{prefix}.moe_out", [T, HIDDEN], "activation", "Routed + shared")
    b.node(f"{prefix}.moe_add", "add", "Routed + shared", [routed, sd], ffn_out, "mlp", layer, {})

    ffn_res = b.tensor(f"{prefix}.ffn_residual", [T, HIDDEN], "activation", "FFN residual")
    b.node(f"{prefix}.ffn_residual_add", "residual_add", "FFN residual", [attn_res, ffn_out],
           ffn_res, "mlp", layer, {})
    return ffn_res


def main() -> None:
    b = Builder()

    # Early-fusion MetaCLIP Vision Encoder
    vision_proj = build_vision_branch(b)

    # Text token embedding + early-fusion modality merge
    tok_w = b.param("language_model.model.embed_tokens.weight", [VOCAB, HIDDEN])
    tokens = b.tensor("input.tokens", [T_TEXT], "input", "Token ids")
    embed = b.tensor("embed.output", [T_TEXT, HIDDEN], "activation", "Token embedding")
    b.node("embed.lookup", "embedding_lookup", "Token embedding", [tokens], embed, "embedding", -1, {
        "weight": tok_w,
        "vocab_size": VOCAB,
        "embedding_dim": HIDDEN,
    })

    merged = b.tensor("embed.merged", [T, HIDDEN], "activation", "Early-fusion text+vision stream")
    b.node("embed.modality_merge", "modality_merge", "Modality merge", [embed, vision_proj], merged, "embedding", -1, {
        "mode": "concat",
        "modalities": ["text", "vision"],
        "token_counts": [T_TEXT, T_VISION],
    })

    # Representative decoder columns: L0 (Chunked RoPE + MoE) -> L3 (Global NoPE + Temp Tune + MoE)
    out0 = build_decoder_layer(b, 0, merged, is_global_nope=False, label="Chunked RoPE + MoE")
    out3 = build_decoder_layer(b, 3, out0, is_global_nope=True, label="Global NoPE + MoE")

    # Output head
    final_norm = b.rmsnorm("final.norm", "Final RMSNorm", out3, HIDDEN,
                           "language_model.model.norm.weight", "output", -1, "final.norm_out")
    b.linear("final.lm_head", "LM head", final_norm, VOCAB, HIDDEN,
             "language_model.lm_head.weight", "output", -1, "final.logits", dtype="float32")

    schedule = [
        {
            "layer": i,
            "attention": "full" if (i + 1) % GLOBAL_EVERY_N == 0 else "sliding",
            "kv": "none",
            "ffn": "moe",
            "engram": False,
        }
        for i in range(LAYERS)
    ]

    skeleton = {
        "schema_version": "0.1.0",
        "format": "llm-dataflow-skeleton",
        "mode": "structure",
        "model": {
            "id": "llama-4-scout",
            "name": "Llama 4 Scout (109B / 17B MoE)",
            "architecture": "llama4",
            "config": {
                "model_type": "llama4",
                "hidden_size": HIDDEN,
                "num_hidden_layers": LAYERS,
                "num_attention_heads": Q_HEADS,
                "num_key_value_heads": KV_HEADS,
                "head_dim": HEAD_DIM,
                "intermediate_size": EXPERT_FF,
                "moe_intermediate_size": EXPERT_FF,
                "num_local_experts": MOE_EXPERTS,
                "num_experts": MOE_EXPERTS,
                "num_experts_per_tok": ACTIVE_EXPERTS,
                "n_shared_experts": SHARED_EXPERTS,
                "attention_chunk_size": CHUNK_WINDOW,
                "sliding_window": CHUNK_WINDOW,
                "global_attention_every_n_layers": GLOBAL_EVERY_N,
                "global_nope": True,
                "temperature_tuning": True,
                "qk_norm": True,
                "rope_theta": 500000.0,
                "vocab_size": VOCAB,
                "max_position_embeddings": MAX_POS,
                "vision_hidden_size": VISION_DIM,
                "vision_num_layers": VISION_LAYERS,
                "vision_num_heads": VISION_HEADS,
                "vision_intermediate_size": VISION_INTER,
                "vision_patch_size": VISION_PATCH,
            },
            "layer_mode": "representative",
            "layer_labels": {
                "0": "Chunked RoPE\n16 MoE (top-1)",
                "3": "Global NoPE\nTemp Tune + MoE",
            },
            "layer_schedule": schedule,
            "layer_details": {
                "0": {"attention": "sliding", "kv": "none", "ffn": "moe", "engram": False},
                "3": {"attention": "full", "kv": "none", "ffn": "moe", "engram": False},
            },
            "layer_map_title": "48-layer forward order (3:1 iRoPE + Global NoPE)",
            "layer_map_subtitle": "Early-fusion MetaCLIP Vision · 3:1 Chunked-8K RoPE + Global NoPE · 16 SwiGLU MoE (top-1 + shared)",
            "card_lines": [
                "48 layers (3:1 Chunked-8K RoPE + Global NoPE iRoPE) · 40 Q / 8 KV heads",
                "hidden 5,120 · 16 SwiGLU experts (top-1 + 1 shared, width 8,192)",
                "Early-fusion MetaCLIP Vision · QK-Norm · NoPE temp tuning",
                "10M context window · vocab 202,048 · 109B total / 17B active",
            ],
            "precision": "bfloat16",
            "batch_size": 1,
            "sequence_length": T,
            "source": {
                "huggingface_repo": "meta-llama/Llama-4-Scout-17B-16E-Instruct",
                "huggingface_url": "https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct",
                "architecture": "llama4",
                "generated_by": "generate_llama4_scout_skeleton.py",
            },
        },
        "input": {
            "prompt": "",
            "tokens": [0] * T_TEXT,
            "positions": list(range(T)),
            "batch_size": 1,
            "sequence_length": T,
        },
        "graph": {"nodes": b.nodes, "edges": b.edges},
        "tensors": b.tensors,
        "notes": {
            "mode": "structure-only",
            "desc": "Meta Llama 4 Scout (109B total / 17B active): early-fusion MetaCLIP ViT encoder + 48-layer iRoPE MoE decoder (3:1 Chunked-8K RoPE with QK-Norm and Global NoPE with dynamic temperature tuning, 16 SwiGLU experts top-1 + 1 shared expert, 10M context).",
            "layer_count": LAYERS,
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(skeleton, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} (nodes={len(b.nodes)}, edges={len(b.edges)}, tensors={len(b.tensors)})")


if __name__ == "__main__":
    main()
