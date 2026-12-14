#!/usr/bin/env python3
"""Generate a static DeepSeek-V4.1-Flash-1017 data-flow skeleton.

No weights or tokenizer are loaded. The file contains operation shapes, parameter
shapes, and the 40-layer schedule only.
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "tools/llm/assets/skeletons/deepseek-v41-flash-1017.json"

T_TEXT = 8
VISION_IMG = 56
VISION_PATCH = 14
VISION_GRID = VISION_IMG // VISION_PATCH  # 4x4 = 16 patches
T_VISION_RAW = VISION_GRID * VISION_GRID  # 16
VISION_POOL = 2
T_VISION = T_VISION_RAW // (VISION_POOL * VISION_POOL)  # 4 pooled vision tokens
T = T_TEXT + T_VISION  # 12 merged multimodal tokens (divisible by compress_ratio=2)

VISION_DIM = 1152
VISION_HEADS = 16
VISION_HEAD_DIM = 72
VISION_INTER = 4304
VISION_LAYERS = 27

VOCAB = 129280
DIM = 5120
LAYERS = 40
HEADS = 64
HEAD_DIM = 512
ROPE_DIM = 64
KV_DIM = 512
Q_LORA = 1280
O_GROUPS = 8
O_LORA = 1024
O_GROUP_IN = (HEADS // O_GROUPS) * HEAD_DIM
O_FLAT = O_GROUPS * O_LORA
MOE_INTER = 2304
N_ROUTED = 384
N_ACTIVE = 6
HC = 4
WINDOW = 128
INDEX_HEADS = 32
INDEX_DIM = 128
INDEX_TOPK = 512
COMPRESS_ROPE_THETA = 160000.0
ENG_RAM_DIM = 256
ENG_RAM_HEADS = 8
ENG_RAM_MAX_NGRAM = 4
ENG_RAM_TABLES = [384006168, 384016682]

KV_SOURCES = {2, 8, 14, 20}
INDEX_SOURCES = {2, 8, 14, 20, 24, 28, 32, 36}
ENGRAM_LAYERS = {1, 14}
CANDIDATE_SOURCE = 20

COMPRESS_RATIOS = []
for layer in range(LAYERS):
    if layer < 2:
        COMPRESS_RATIOS.append(0)
    elif layer < 20:
        COMPRESS_RATIOS.append(2)
    else:
        COMPRESS_RATIOS.append(1)


class Builder:
    def __init__(self):
        self.tensors = {}
        self.nodes = []
        self.edges = []
        self.producers = {}

    def tensor(self, tid, shape, role="activation", label=None):
        self.tensors[tid] = {
            "id": tid,
            "label": label or tid,
            "shape": shape,
            "dtype": "float32",
            "role": role,
        }
        return tid

    def param(self, name, shape):
        tid = "param." + name
        if tid not in self.tensors:
            self.tensor(tid, shape, "parameter", name)
        return tid

    def node(self, nid, op, label, inputs, output, section, layer, attrs=None):
        for inp in inputs:
            if inp in self.producers:
                self.edges.append({"from": self.producers[inp], "to": nid, "tensor": inp, "kind": "data"})
        self.nodes.append({
            "id": nid,
            "op": op,
            "label": label,
            "section": section,
            "layer": layer,
            "inputs": inputs,
            "output": output,
            "attrs": attrs or {},
        })
        self.producers[output] = nid
        return output

    def linear(self, nid, label, x_id, out_shape, weight_shape, weight_name, section, layer, out_id, extra_attrs=None):
        weight = self.param(weight_name, weight_shape)
        out = self.tensor(out_id, out_shape, label=label)
        attrs = {
            "weight": weight,
            "input_features": weight_shape[1],
            "output_features": weight_shape[0],
            "operation": "X @ Wᵀ",
        }
        if extra_attrs:
            attrs.update(extra_attrs)
        self.node(nid, "linear", label, [x_id], out, section, layer, attrs)
        return out

    def rmsnorm(self, nid, label, x_id, dim, weight_name, section, layer, out_id):
        weight = self.param(weight_name, [dim])
        in_shape = list(self.tensors[x_id]["shape"])
        out = self.tensor(out_id, in_shape, label=label)
        self.node(nid, "rmsnorm", label, [x_id], out, section, layer, {
            "weight": weight,
            "epsilon": 1e-20,
            "operation": "x / rms(x) * weight",
        })
        return out


def build_vision_branch(b: Builder) -> str:
    """Build representative ViT vision encoder + 2D spatial pool + multimodal projector."""
    img = b.tensor("input.image", [3, VISION_IMG, VISION_IMG], "input", "Input RGB image")
    pe_weight = b.param("vision_encoder.patch_embed.weight", [VISION_DIM, 3, VISION_PATCH, VISION_PATCH])
    patches = b.tensor("vision.patches", [T_VISION_RAW, VISION_DIM], "activation", "Vision patch tokens")
    b.node("vision.patch_embed", "patch_embed", "Patch embed", [img], patches, "vision", -1, {
        "weight": pe_weight,
        "patch_size": VISION_PATCH,
        "stride": VISION_PATCH,
        "grid_h": VISION_GRID,
        "grid_w": VISION_GRID,
        "vision_layers": VISION_LAYERS,
    })

    v_norm1 = b.rmsnorm("vision.pre_attn_norm", "ViT pre-attn norm", patches, VISION_DIM,
                        "vision_encoder.layers.0.attn_norm.weight", "vision", -1, "vision.pre_attn")
    vq = b.linear("vision.q_proj", "ViT Q projection", v_norm1, [T_VISION_RAW, VISION_DIM],
                  [VISION_DIM, VISION_DIM], "vision_encoder.layers.0.attn.q_proj.weight", "vision", -1, "vision.q")
    vk = b.linear("vision.k_proj", "ViT K projection", v_norm1, [T_VISION_RAW, VISION_DIM],
                  [VISION_DIM, VISION_DIM], "vision_encoder.layers.0.attn.k_proj.weight", "vision", -1, "vision.k")
    vv = b.linear("vision.v_proj", "ViT V projection", v_norm1, [T_VISION_RAW, VISION_DIM],
                  [VISION_DIM, VISION_DIM], "vision_encoder.layers.0.attn.v_proj.weight", "vision", -1, "vision.v")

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
    v_attn_out = b.linear("vision.o_proj", "ViT attn output", v_concat, [T_VISION_RAW, VISION_DIM],
                          [VISION_DIM, VISION_DIM], "vision_encoder.layers.0.attn.o_proj.weight", "vision", -1, "vision.attn_out")
    v_attn_res = b.tensor("vision.attn_residual", [T_VISION_RAW, VISION_DIM], "activation", "ViT attn residual")
    b.node("vision.attn_residual_add", "residual_add", "ViT attn residual", [patches, v_attn_out], v_attn_res, "vision", -1, {})

    v_norm2 = b.rmsnorm("vision.pre_ffn_norm", "ViT pre-MLP norm", v_attn_res, VISION_DIM,
                        "vision_encoder.layers.0.ffn_norm.weight", "vision", -1, "vision.pre_ffn")
    v_up = b.linear("vision.mlp_up", "ViT MLP up", v_norm2, [T_VISION_RAW, VISION_INTER],
                    [VISION_INTER, VISION_DIM], "vision_encoder.layers.0.mlp.w1.weight", "vision", -1, "vision.mlp_up")
    v_gelu = b.tensor("vision.mlp_gelu", [T_VISION_RAW, VISION_INTER], "activation", "ViT GELU")
    b.node("vision.mlp_gelu_op", "gelu", "GELU", [v_up], v_gelu, "vision", -1, {"approximation": "gelu_pytorch_tanh"})
    v_down = b.linear("vision.mlp_down", "ViT MLP down", v_gelu, [T_VISION_RAW, VISION_DIM],
                      [VISION_DIM, VISION_INTER], "vision_encoder.layers.0.mlp.w2.weight", "vision", -1, "vision.mlp_down")
    v_ffn_res = b.tensor("vision.ffn_residual", [T_VISION_RAW, VISION_DIM], "activation", "ViT block output")
    b.node("vision.ffn_residual_add", "residual_add", "ViT MLP residual", [v_attn_res, v_down], v_ffn_res, "vision", -1, {})

    v_pooled = b.tensor("vision.pooled", [T_VISION, VISION_DIM], "activation", "2D pooled vision tokens")
    b.node("vision.pool2d", "pool2d", "2D spatial pool", [v_ffn_res], v_pooled, "vision", -1, {
        "kernel_size": VISION_POOL,
        "stride": VISION_POOL,
        "grid_h": VISION_GRID,
        "grid_w": VISION_GRID,
        "pool_type": "avg",
    })
    v_norm_out = b.rmsnorm("vision.post_norm", "Vision RMSNorm", v_pooled, VISION_DIM,
                           "vision_projector.norm.weight", "vision", -1, "vision.norm_out")
    v_proj = b.linear("vision.projector", "Vision projector", v_norm_out, [T_VISION, DIM],
                      [DIM, VISION_DIM], "vision_projector.linear.weight", "vision", -1, "vision.projected")
    return v_proj


def main():
    b = Builder()

    # Model + layer schedule
    schedule = []
    for layer in range(LAYERS):
        ratio = COMPRESS_RATIOS[layer]
        if ratio == 0:
            attention = "sliding"
            kv = "none"
        else:
            attention = "compressed"
            kv = "producer" if layer in KV_SOURCES else "shared"
        schedule.append({
            "layer": layer,
            "attention": attention,
            "kv": kv,
            "compress_ratio": ratio,
            "index_source": layer in INDEX_SOURCES,
            "engram": layer in ENGRAM_LAYERS,
            "candidate_source": layer == CANDIDATE_SOURCE,
        })

    # Vision encoder -> projected into decoder hidden dimension
    vision_proj = build_vision_branch(b)

    # Embedding + multimodal merge before HC expand
    tok_weight = b.param("model.embed.weight", [VOCAB, DIM])
    tokens = b.tensor("input.tokens", [T_TEXT], "input", "Token ids")
    embed = b.tensor("embed.output", [T_TEXT, DIM], "activation", "Token embedding")
    b.node("embed.lookup", "embedding_lookup", "Token embedding", [tokens], embed, "embedding", -1, {
        "weight": tok_weight,
        "vocab_size": VOCAB,
        "embedding_dim": DIM,
    })
    merged = b.tensor("embed.merged", [T, DIM], "activation", "Merged text+vision stream")
    b.node("embed.modality_merge", "modality_merge", "Modality merge", [embed, vision_proj], merged, "embedding", -1, {
        "mode": "concat",
        "modalities": ["text", "vision"],
        "token_counts": [T_TEXT, T_VISION],
    })
    hc_embed = b.tensor("embed.hc", [T, HC, DIM], "activation", "Hyper-connection copies")
    b.node("embed.hc_expand", "expand_copies", "HC copies ×4", [merged], hc_embed, "embedding", -1, {"copies": HC})

    variants = [
        ("sliding", "Sliding layer", 0, False, False, False),
        ("engram", "Sliding + Engram", 1, False, False, True),
        ("source", "Compressed source + indexer", 2, True, True, False),
        ("consumer", "Compressed consumer", 3, False, False, False),
    ]

    for kind, label, layer, is_source, has_indexer, has_engram in variants:
        prefix = f"L{layer}"
        ratio = COMPRESS_RATIOS[layer]
        if layer == 0:
            residual = hc_embed
        else:
            residual = b.tensor(f"{prefix}.input", [T, HC, DIM], "input", f"{label} residual input")
            b.node(f"{prefix}.input_node", "input", f"{label} residual in", [], residual, "attention", layer, {})

        if has_engram:
            engram_weight = b.param(f"engram.{layer}.table", [ENG_RAM_TABLES[0], ENG_RAM_DIM])
            engram = b.tensor(f"{prefix}.engram", [T, DIM], "activation", "Engram n-gram value")
            b.node(f"{prefix}.engram_lookup", "engram_lookup", "Engram n-gram lookup", [residual], engram, "embedding", layer, {
                "weight": engram_weight,
                "n_heads": ENG_RAM_HEADS,
                "head_dim": ENG_RAM_DIM,
                "max_ngram_size": ENG_RAM_MAX_NGRAM,
            })
            residual_in = residual
            residual = b.tensor(f"{prefix}.residual_engram", [T, HC, DIM], "activation", "Residual after Engram")
            b.node(f"{prefix}.engram_add", "engram_add", "Engram gate + add", [residual_in, engram], residual, "embedding", layer, {
                "copies": HC,
            })

        # Hyper-connection pre-attention
        pre_attn = b.tensor(f"{prefix}.hc_pre_attn", [T, DIM], "activation", "HC pre (attention)")
        b.node(f"{prefix}.hc_pre_attn_op", "hc_pre", "HC pre", [residual], pre_attn, "attention", layer, {
            "copies": HC,
            "operation": "collapse 4 residual copies into one sublayer input",
        })
        attn_norm = b.rmsnorm(f"{prefix}.attn_norm", "Attention RMSNorm", pre_attn, DIM,
                              f"model.layers.{layer}.attn_norm.weight", "attention", layer,
                              f"{prefix}.attn_norm")

        # Q low-rank path
        qr = b.linear(f"{prefix}.wq_a", "Q down-projection", attn_norm, [T, Q_LORA],
                      [Q_LORA, DIM], f"model.layers.{layer}.attn.wq_a.weight", "attention", layer,
                      f"{prefix}.qr")
        qr_norm = b.rmsnorm(f"{prefix}.q_norm", "Q RMSNorm", qr, Q_LORA,
                            f"model.layers.{layer}.attn.q_norm.weight", "attention", layer,
                            f"{prefix}.q_norm")
        q = b.linear(f"{prefix}.wq_b", "Q up-projection", qr_norm, [T, HEADS * HEAD_DIM],
                     [HEADS * HEAD_DIM, Q_LORA], f"model.layers.{layer}.attn.wq_b.weight", "attention", layer,
                     f"{prefix}.q")
        q_heads = b.tensor(f"{prefix}.q_heads", [HEADS, T, HEAD_DIM], "activation", "Q heads")
        b.node(f"{prefix}.q_reshape", "reshape_heads", "Q heads", [q], q_heads, "attention", layer, {
            "heads": HEADS, "head_dim": HEAD_DIM,
        })
        q_rope = b.tensor(f"{prefix}.q_rope", [HEADS, T, HEAD_DIM], "activation", "Q after RoPE")
        b.node(f"{prefix}.q_rope_op", "rope", "Q RoPE (64 dims)", [q_heads], q_rope, "attention", layer, {
            "theta": 10000.0, "partial_rotary_factor": ROPE_DIM / HEAD_DIM,
        })

        # Sliding-window KV path
        kv = b.linear(f"{prefix}.wkv", "KV latent projection", attn_norm, [T, KV_DIM],
                      [KV_DIM, DIM], f"model.layers.{layer}.attn.wkv.weight", "attention", layer,
                      f"{prefix}.kv")
        kv_norm = b.rmsnorm(f"{prefix}.kv_norm", "KV RMSNorm", kv, KV_DIM,
                            f"model.layers.{layer}.attn.kv_norm.weight", "attention", layer,
                            f"{prefix}.kv_norm")
        window_kv = b.tensor(f"{prefix}.window_kv", [T, KV_DIM], "activation", "Sliding-window KV")
        b.node(f"{prefix}.window_rope", "rope", "Window K RoPE", [kv_norm], window_kv, "attention", layer, {
            "theta": 10000.0, "partial_rotary_factor": ROPE_DIM / HEAD_DIM,
            "window": WINDOW,
        })

        # Compressed KV + indexer
        if ratio > 0:
            if is_source:
                ckv = b.linear(f"{prefix}.wkv_c", "Compressor value", attn_norm, [T, KV_DIM],
                               [KV_DIM, DIM], f"model.layers.{layer}.attn.compressor.wkv.weight", "attention", layer,
                               f"{prefix}.ckv")
                cscore = b.linear(f"{prefix}.wgate_c", "Compressor gate", attn_norm, [T, KV_DIM],
                                  [KV_DIM, DIM], f"model.layers.{layer}.attn.compressor.wgate.weight", "attention", layer,
                                  f"{prefix}.cscore")
                pooled = b.tensor(f"{prefix}.compressed_raw", [T // ratio, KV_DIM], "activation", "Pooled compressed KV")
                b.node(f"{prefix}.compress_pool", "compress_pool", "Softmax pool", [ckv, cscore], pooled, "attention", layer, {
                    "compress_ratio": ratio,
                    "operation": "softmax(score) weighted sum over groups of consecutive tokens",
                })
                compressed = b.rmsnorm(f"{prefix}.compress_norm", "Compressed RMSNorm", pooled, KV_DIM,
                                       f"model.layers.{layer}.attn.compressor.norm.weight", "attention", layer,
                                       f"{prefix}.compressed_norm")
                compressed_rope = b.tensor(f"{prefix}.compressed_rope", [T // ratio, KV_DIM], "activation", "Compressed K RoPE")
                b.node(f"{prefix}.compressed_rope_op", "rope", "Compressed K RoPE", [compressed], compressed_rope, "attention", layer, {
                    "theta": COMPRESS_ROPE_THETA,
                    "partial_rotary_factor": ROPE_DIM / HEAD_DIM,
                })
            else:
                compressed_rope = b.tensor(f"{prefix}.compressed_cache", [T // ratio, KV_DIM], "input", "Shared compressed KV")
                b.node(f"{prefix}.compressed_read", "cache_read", "Shared compressed KV", [], compressed_rope, "attention", layer, {})

            if has_indexer:
                iq = b.linear(f"{prefix}.index_wq", "Index Q", qr_norm, [T, INDEX_HEADS * INDEX_DIM],
                              [INDEX_HEADS * INDEX_DIM, Q_LORA], f"model.layers.{layer}.attn.indexer.wq_b.weight", "attention", layer,
                              f"{prefix}.index_q")
                iq_heads = b.tensor(f"{prefix}.index_q_heads", [INDEX_HEADS, T, INDEX_DIM], "activation", "Index Q heads")
                b.node(f"{prefix}.index_q_reshape", "reshape_heads", "Index Q heads", [iq], iq_heads, "attention", layer, {
                    "heads": INDEX_HEADS, "head_dim": INDEX_DIM,
                })
                ik = b.linear(f"{prefix}.index_wk", "Index K", compressed_rope, [T // ratio, INDEX_DIM],
                               [INDEX_DIM, KV_DIM], f"model.layers.{layer}.attn.indexer.wk.weight", "attention", layer,
                               f"{prefix}.index_k")
                ik_norm = b.rmsnorm(f"{prefix}.index_k_norm", "Index K RMSNorm", ik, INDEX_DIM,
                                    f"model.layers.{layer}.attn.indexer.k_norm.weight", "attention", layer,
                                    f"{prefix}.index_k_norm")
                idx_scores = b.tensor(f"{prefix}.index_scores", [INDEX_HEADS, T, T // ratio], "activation", "Index scores")
                b.node(f"{prefix}.index_score", "qk_dot", "Index QKᵀ", [iq_heads, ik_norm], idx_scores, "attention", layer, {
                    "head_dim": INDEX_DIM, "operation": "relu(QKᵀ) · head weights",
                })
                idx_topk = b.tensor(f"{prefix}.index_topk", [T, INDEX_TOPK], "activation", "Top-k compressed positions")
                b.node(f"{prefix}.index_topk", "topk", "Index top-k", [idx_scores], idx_topk, "attention", layer, {
                    "topk": INDEX_TOPK, "operation": "select compressed KV positions per query",
                })
            else:
                idx_topk = b.tensor(f"{prefix}.index_topk", [T, INDEX_TOPK], "input", "Shared index top-k")
                b.node(f"{prefix}.index_topk_read", "cache_read", "Shared index top-k", [], idx_topk, "attention", layer, {})
        else:
            compressed_rope = None
            idx_topk = None

        # Sparse attention: window + optional compressed KV
        kv_parts = [window_kv] + ([compressed_rope] if compressed_rope else [])
        attn_kv = b.tensor(f"{prefix}.attention_kv", [T + (T // ratio if ratio else 0), KV_DIM], "activation", "Attention KV")
        b.node(f"{prefix}.kv_concat", "concat_kv", "Window + compressed KV", kv_parts, attn_kv, "attention", layer, {
            "window": WINDOW, "compress_ratio": ratio,
        })
        scores = b.tensor(f"{prefix}.scores", [HEADS, T, T + (T // ratio if ratio else 0)], "activation", "Attention scores")
        sparse_inputs = [q_rope, attn_kv] + ([idx_topk] if idx_topk else [])
        b.node(f"{prefix}.sparse_attn", "sparse_attention", "Sparse attention QKᵀ", sparse_inputs, scores, "attention", layer, {
            "heads": HEADS, "head_dim": HEAD_DIM, "window": WINDOW, "index_topk": INDEX_TOPK,
        })
        probs = b.tensor(f"{prefix}.probs", [HEADS, T, T + (T // ratio if ratio else 0)], "activation", "Attention probabilities")
        b.node(f"{prefix}.softmax", "softmax", "Attention softmax", [scores], probs, "attention", layer, {})
        weighted = b.tensor(f"{prefix}.weighted", [HEADS, T, HEAD_DIM], "activation", "Weighted values")
        b.node(f"{prefix}.weighted_values", "weighted_values", "A · V", [probs, attn_kv], weighted, "attention", layer, {})
        o_concat = b.tensor(f"{prefix}.o_concat", [T, HEADS * HEAD_DIM], "activation", "Heads concatenated")
        b.node(f"{prefix}.o_concat", "concat_heads", "Concat heads", [weighted], o_concat, "attention", layer, {
            "heads": HEADS, "head_dim": HEAD_DIM,
        })
        o_rope = b.tensor(f"{prefix}.o_rope", [T, HEADS * HEAD_DIM], "activation", "Output RoPE inverse")
        b.node(f"{prefix}.o_rope_op", "rope", "Output RoPE inverse", [o_concat], o_rope, "attention", layer, {
            "theta": 10000.0, "inverse": True,
        })
        o_group = b.tensor(f"{prefix}.o_group", [T, O_GROUPS, O_GROUP_IN], "activation", "Grouped attention output")
        b.node(f"{prefix}.o_group", "reshape_groups", "Group into 8", [o_rope], o_group, "attention", layer, {
            "groups": O_GROUPS, "group_input": O_GROUP_IN,
        })
        o_a = b.linear(f"{prefix}.wo_a", "Grouped output A", o_group, [T, O_GROUPS, O_LORA],
                       [O_GROUPS * O_LORA, O_GROUP_IN], f"model.layers.{layer}.attn.wo_a.weight", "attention", layer,
                       f"{prefix}.o_a", extra_attrs={"groups": O_GROUPS, "group_output": O_LORA})
        o_flat = b.tensor(f"{prefix}.o_flat", [T, O_FLAT], "activation", "Grouped output flattened")
        b.node(f"{prefix}.o_flatten", "concat_heads", "Flatten groups", [o_a], o_flat, "attention", layer, {})
        attn_out = b.linear(f"{prefix}.wo_b", "Output up-projection", o_flat, [T, DIM],
                            [DIM, O_FLAT], f"model.layers.{layer}.attn.wo_b.weight", "attention", layer,
                            f"{prefix}.attn_out")

        # HC post-attention
        hc_post_attn = b.tensor(f"{prefix}.hc_post_attn", [T, HC, DIM], "activation", "HC post (attention)")
        b.node(f"{prefix}.hc_post_attn_op", "hc_post", "HC post", [attn_out, residual], hc_post_attn, "attention", layer, {
            "copies": HC, "operation": "expand and mix back into 4 residual copies",
        })

        # FFN / MoE
        pre_ffn = b.tensor(f"{prefix}.hc_pre_ffn", [T, DIM], "activation", "HC pre (FFN)")
        b.node(f"{prefix}.hc_pre_ffn_op", "hc_pre", "HC pre", [hc_post_attn], pre_ffn, "mlp", layer, {"copies": HC})
        ffn_norm = b.rmsnorm(f"{prefix}.ffn_norm", "FFN RMSNorm", pre_ffn, DIM,
                             f"model.layers.{layer}.ffn_norm.weight", "mlp", layer, f"{prefix}.ffn_norm")
        gate = b.linear(f"{prefix}.moe_gate", "MoE router", ffn_norm, [T, N_ROUTED],
                        [N_ROUTED, DIM], f"model.layers.{layer}.ffn.gate.weight", "mlp", layer, f"{prefix}.moe_logits")
        route = b.tensor(f"{prefix}.moe_route", [T, N_ACTIVE], "activation", "Top-6 expert weights")
        b.node(f"{prefix}.route", "topk", "sqrtsoftplus + top-6", [gate], route, "mlp", layer, {
            "experts": N_ROUTED, "top_k": N_ACTIVE, "score_func": "sqrtsoftplus",
            "route_scale": 1.5, "norm_topk_prob": True,
        })
        routed = b.tensor(f"{prefix}.moe_routed", [T, DIM], "activation", "Routed experts output")
        b.node(f"{prefix}.experts", "moe_experts", "384 routed experts · top-6", [ffn_norm, route], routed, "mlp", layer, {
            "experts": N_ROUTED, "active": N_ACTIVE, "expert_dim": MOE_INTER,
            "activation": "SwiGLU", "swiglu_limit": 10.0,
        })
        shared_gate = b.linear(f"{prefix}.shared_gate", "Shared expert gate", ffn_norm, [T, MOE_INTER],
                                [MOE_INTER, DIM], f"model.layers.{layer}.ffn.shared_experts.w1.weight", "mlp", layer,
                                f"{prefix}.shared_gate")
        shared_up = b.linear(f"{prefix}.shared_up", "Shared expert up", ffn_norm, [T, MOE_INTER],
                              [MOE_INTER, DIM], f"model.layers.{layer}.ffn.shared_experts.w3.weight", "mlp", layer,
                              f"{prefix}.shared_up")
        shared_act = b.tensor(f"{prefix}.shared_act", [T, MOE_INTER], "activation", "SiLU(gate) × up")
        b.node(f"{prefix}.shared_act", "swiglu", "SiLU(gate) × up", [shared_gate, shared_up], shared_act, "mlp", layer, {
            "clamp": 10.0,
        })
        shared_down = b.linear(f"{prefix}.shared_down", "Shared expert down", shared_act, [T, DIM],
                               [DIM, MOE_INTER], f"model.layers.{layer}.ffn.shared_experts.w2.weight", "mlp", layer,
                               f"{prefix}.shared_down")
        moe_out = b.tensor(f"{prefix}.moe_out", [T, DIM], "activation", "MoE output")
        b.node(f"{prefix}.moe_add", "residual_add", "Routed + shared expert", [routed, shared_down], moe_out, "mlp", layer, {})
        hc_post_ffn = b.tensor(f"{prefix}.hc_post_ffn", [T, HC, DIM], "activation", "HC post (FFN)")
        b.node(f"{prefix}.hc_post_ffn_op", "hc_post", "HC post", [moe_out, hc_post_attn], hc_post_ffn, "mlp", layer, {"copies": HC})

    # Collapse hyper-connections and produce logits (no softmax/sampling)
    final_hc = b.tensor("final.hc", [T, HC, DIM], "input", "Final residual stream")
    b.node("final.hc_input", "input", "Final residual in", [], final_hc, "output", -1, {})
    final_flat = b.tensor("final.hc_flat", [T, DIM], "activation", "Collapsed residual")
    b.node("final.hc_collapse", "hc_pre", "HC collapse", [final_hc], final_flat, "output", -1, {"copies": HC})
    final_norm = b.rmsnorm("final.norm", "Final RMSNorm", final_flat, DIM,
                           "model.norm.weight", "output", -1, "final.norm_out")
    logits = b.linear("final.lm_head", "LM head", final_norm, [T, VOCAB],
                      [VOCAB, DIM], "model.head.weight", "output", -1, "final.logits")
    b.tensor("final.logits", [T, VOCAB], "activation", "Logits")

    for source, target, tensor in [
        ("L0.hc_post_ffn_op", "L1.input_node", "L0.hc_post_ffn"),
        ("L1.hc_post_ffn_op", "L2.input_node", "L1.hc_post_ffn"),
        ("L2.hc_post_ffn_op", "L3.input_node", "L2.hc_post_ffn"),
        ("L3.hc_post_ffn_op", "final.hc_input", "L3.hc_post_ffn"),
    ]:
        b.edges.append({
            "from": source, "to": target, "tensor": tensor,
            "kind": "residual", "representative": True,
        })
    for source, target, tensor in [
        ("L2.compressed_rope_op", "L3.compressed_read", "L2.compressed_rope"),
        ("L2.index_topk", "L3.index_topk_read", "L2.index_topk"),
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
            "id": "deepseek-v41-flash-1017",
            "name": "DeepSeek V4.1 Flash 1017",
            "architecture": "deepseek_v41",
            "config": {
                "hidden_size": DIM,
                "num_hidden_layers": LAYERS,
                "num_attention_heads": HEADS,
                "num_key_value_heads": 1,
                "head_dim": HEAD_DIM,
                "q_lora_rank": Q_LORA,
                "o_lora_rank": O_LORA,
                "o_groups": O_GROUPS,
                "moe_intermediate_size": MOE_INTER,
                "n_routed_experts": N_ROUTED,
                "num_experts_per_tok": N_ACTIVE,
                "hidden_size_per_layer_input": 0,
                "vocab_size": VOCAB,
                "max_position_embeddings": 1048576,
                "sliding_window": WINDOW,
                "num_nextn_predict_layers": 3,
                "hc_mult": HC,
                "compress_ratios": COMPRESS_RATIOS,
                "kv_source_layers": sorted(KV_SOURCES),
                "index_source_layers": sorted(INDEX_SOURCES),
                "vision_hidden_size": VISION_DIM,
                "vision_num_layers": VISION_LAYERS,
                "vision_patch_size": VISION_PATCH,
            },
            "layer_mode": "representative",
            "layer_labels": {
                "0": "Sliding",
                "1": "Sliding + Engram",
                "2": "Compressed\nsource",
                "3": "Compressed\nconsumer",
            },
            "layer_schedule": schedule,
            "layer_details": {
                "0": {"attention": "sliding", "kv": "none", "engram": False},
                "1": {"attention": "sliding", "kv": "none", "engram": True},
                "2": {"attention": "compressed", "kv": "producer", "engram": False, "index_source": True},
                "3": {"attention": "compressed", "kv": "shared", "engram": False},
            },
            "layer_map_title": "40-layer forward order",
            "layer_map_subtitle": "Vision ViT encoder · sliding window 128 · compressed KV layers 3–40 · Engram at layers 2 & 15",
            "card_lines": [
                "40 layers · 64 heads · 384 experts",
                "6 active experts/token · HC×4 · FP8/FP4",
                "Vision ViT (1,152) + projector → modality merge",
                "4 operation variants · 40-layer order above",
            ],
            "precision": "float8/fp4",
            "batch_size": 1,
            "sequence_length": T,
            "source": {
                "upstream": "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017",
                "implementation": "inference/model.py",
                "note": "Static representative multimodal skeleton: ViT vision encoder + projector, 40-layer sparse/compressed backbone, Engram memory, and 384 routed MoE experts (MTP draft layers omitted).",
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
            "desc": "Representative DeepSeek V4.1 multimodal skeleton: ViT vision encoder + projector, modality merge, Hyper-Connections, sliding, sliding + Engram, compressed KV source + indexer, and compressed KV consumer.",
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
