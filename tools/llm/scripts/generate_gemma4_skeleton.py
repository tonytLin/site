#!/usr/bin/env python3
"""Generate a static Gemma 4 E4B multimodal data-flow skeleton (no weights, no values)."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "tools/llm/assets/skeletons/gemma-4-e4b.json"

# Sequence lengths (representative): 8 text + 4 pooled vision + 4 subsampled audio = 16
T_TEXT = 8
VISION_IMG = 64
VISION_PATCH = 16
VISION_GRID = VISION_IMG // VISION_PATCH  # 4x4 = 16 patches
T_VISION_RAW = VISION_GRID * VISION_GRID  # 16
VISION_POOL = 2
T_VISION = T_VISION_RAW // (VISION_POOL * VISION_POOL)  # 4 pooled vision tokens

AUDIO_FRAMES = 16
AUDIO_MELS = 128
T_AUDIO = AUDIO_FRAMES // 4  # 4 frames after two stride-2 Conv2D subsampling layers

T = T_TEXT + T_VISION + T_AUDIO  # 16 merged multimodal tokens

# Decoder (Gemma 4 E4B text backbone)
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

# Vision encoder (SigLIP-style ViT)
VISION_DIM = 768
VISION_HEADS = 12
VISION_HEAD_DIM = 64
VISION_INTER = 3072
VISION_LAYERS = 16

# Audio encoder (Conformer)
AUDIO_DIM = 1536
AUDIO_HEADS = 8
AUDIO_HEAD_DIM = 192
AUDIO_INTER = 6144
AUDIO_LAYERS = 12
AUDIO_CONV_KERNEL = 5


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
               name: str, section: str, layer: int, out_id: str, batch: int | None = None):
        in_shape = list(self.tensors[x_id]["shape"])
        out_shape = ([batch] if batch is not None else in_shape[:-1]) + [out_features]
        weight = self.param(name, [out_features, in_features])
        out = self.add_tensor(out_id, out_shape, label=label)
        self.node(node_id, "linear", label, [x_id], out, section, layer, {
            "weight": weight,
            "input_features": in_features,
            "output_features": out_features,
            "operation": "X @ Wᵀ",
        })
        return out

    def rmsnorm(self, node_id: str, label: str, x_id: str, dim: int, name: str | None,
                section: str, layer: int, out_id: str, extra_attrs: dict | None = None):
        in_shape = list(self.tensors[x_id]["shape"])
        out = self.add_tensor(out_id, in_shape, label=label)
        attrs: dict = {
            "epsilon": 1e-6,
            "operation": "x / rms(x) * weight" if name else "x / rms(x)",
        }
        if name:
            attrs["weight"] = self.param(name, [dim])
        if extra_attrs:
            attrs.update(extra_attrs)
        self.node(node_id, "rmsnorm", label, [x_id], out, section, layer, attrs)
        return out


def build_vision_branch(b: Builder) -> str:
    """Build representative SigLIP ViT vision encoder + 2D spatial pool + multimodal projector."""
    img = b.add_tensor("input.image", [3, VISION_IMG, VISION_IMG], "input", "Input RGB image")
    pe_weight = b.param("vision_tower.patch_embed.weight", [VISION_DIM, 3, VISION_PATCH, VISION_PATCH])
    patches = b.add_tensor("vision.patches", [T_VISION_RAW, VISION_DIM], "activation", "Vision patch tokens")
    b.node("vision.patch_embed", "patch_embed", "Patch embed", [img], patches, "vision", -1, {
        "weight": pe_weight,
        "patch_size": VISION_PATCH,
        "stride": VISION_PATCH,
        "grid_h": VISION_GRID,
        "grid_w": VISION_GRID,
        "vision_layers": VISION_LAYERS,
    })

    # Representative ViT encoder block
    v_norm1 = b.rmsnorm("vision.pre_attn_norm", "ViT pre-attn norm", patches, VISION_DIM,
                        "vision_tower.layers.0.input_layernorm.weight", "vision", -1, "vision.pre_attn")
    vq = b.linear("vision.q_proj", "ViT Q projection", v_norm1, VISION_DIM, VISION_DIM,
                  "vision_tower.layers.0.self_attn.q_proj.weight", "vision", -1, "vision.q")
    vk = b.linear("vision.k_proj", "ViT K projection", v_norm1, VISION_DIM, VISION_DIM,
                  "vision_tower.layers.0.self_attn.k_proj.weight", "vision", -1, "vision.k")
    vv = b.linear("vision.v_proj", "ViT V projection", v_norm1, VISION_DIM, VISION_DIM,
                  "vision_tower.layers.0.self_attn.v_proj.weight", "vision", -1, "vision.v")

    vq_h = b.add_tensor("vision.q_heads", [VISION_HEADS, T_VISION_RAW, VISION_HEAD_DIM], "activation", "ViT Q heads")
    vk_h = b.add_tensor("vision.k_heads", [VISION_HEADS, T_VISION_RAW, VISION_HEAD_DIM], "activation", "ViT K heads")
    vv_h = b.add_tensor("vision.v_heads", [VISION_HEADS, T_VISION_RAW, VISION_HEAD_DIM], "activation", "ViT V heads")
    b.node("vision.q_reshape", "reshape_heads", "ViT Q heads", [vq], vq_h, "vision", -1,
           {"heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})
    b.node("vision.k_reshape", "reshape_heads", "ViT K heads", [vk], vk_h, "vision", -1,
           {"heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})
    b.node("vision.v_reshape", "reshape_heads", "ViT V heads", [vv], vv_h, "vision", -1,
           {"heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})

    v_scores = b.add_tensor("vision.scores", [VISION_HEADS, T_VISION_RAW, T_VISION_RAW], "activation", "ViT QK scores")
    b.node("vision.qk_dot", "qk_dot", "ViT QKᵀ", [vq_h, vk_h], v_scores, "vision", -1,
           {"heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})
    v_scaled = b.add_tensor("vision.scores_scaled", [VISION_HEADS, T_VISION_RAW, T_VISION_RAW], "activation", "ViT scaled scores")
    b.node("vision.scale", "scale", "Scale 1/√d", [v_scores], v_scaled, "vision", -1,
           {"factor": 1.0 / (VISION_HEAD_DIM ** 0.5), "heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})
    v_probs = b.add_tensor("vision.probs", [VISION_HEADS, T_VISION_RAW, T_VISION_RAW], "activation", "ViT attn probs")
    b.node("vision.softmax", "softmax", "ViT softmax", [v_scaled], v_probs, "vision", -1,
           {"axis": -1, "heads": VISION_HEADS})
    v_weighted = b.add_tensor("vision.weighted", [VISION_HEADS, T_VISION_RAW, VISION_HEAD_DIM], "activation", "ViT weighted V")
    b.node("vision.weighted_values", "weighted_values", "ViT A · V", [v_probs, vv_h], v_weighted, "vision", -1,
           {"heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})
    v_concat = b.add_tensor("vision.concat", [T_VISION_RAW, VISION_DIM], "activation", "ViT concat heads")
    b.node("vision.concat_heads", "concat_heads", "Concat heads", [v_weighted], v_concat, "vision", -1,
           {"heads": VISION_HEADS, "head_dim": VISION_HEAD_DIM})
    v_attn_out = b.linear("vision.o_proj", "ViT attn output", v_concat, VISION_DIM, VISION_DIM,
                          "vision_tower.layers.0.self_attn.out_proj.weight", "vision", -1, "vision.attn_out")
    v_attn_res = b.add_tensor("vision.attn_residual", [T_VISION_RAW, VISION_DIM], "activation", "ViT attn residual")
    b.node("vision.attn_residual_add", "residual_add", "ViT attn residual", [patches, v_attn_out], v_attn_res, "vision", -1, {})

    v_norm2 = b.rmsnorm("vision.pre_ffn_norm", "ViT pre-MLP norm", v_attn_res, VISION_DIM,
                        "vision_tower.layers.0.post_attention_layernorm.weight", "vision", -1, "vision.pre_ffn")
    v_up = b.linear("vision.mlp_up", "ViT MLP up", v_norm2, VISION_INTER, VISION_DIM,
                    "vision_tower.layers.0.mlp.fc1.weight", "vision", -1, "vision.mlp_up")
    v_gelu = b.add_tensor("vision.mlp_gelu", [T_VISION_RAW, VISION_INTER], "activation", "ViT GELU")
    b.node("vision.mlp_gelu_op", "gelu", "GELU", [v_up], v_gelu, "vision", -1, {"approximation": "gelu_pytorch_tanh"})
    v_down = b.linear("vision.mlp_down", "ViT MLP down", v_gelu, VISION_DIM, VISION_INTER,
                      "vision_tower.layers.0.mlp.fc2.weight", "vision", -1, "vision.mlp_down")
    v_ffn_res = b.add_tensor("vision.ffn_residual", [T_VISION_RAW, VISION_DIM], "activation", "ViT block output")
    b.node("vision.ffn_residual_add", "residual_add", "ViT MLP residual", [v_attn_res, v_down], v_ffn_res, "vision", -1, {})

    # 2D spatial average pooling + multimodal linear projector into decoder hidden dim
    v_pooled = b.add_tensor("vision.pooled", [T_VISION, VISION_DIM], "activation", "2D pooled vision tokens")
    b.node("vision.pool2d", "pool2d", "2D spatial pool", [v_ffn_res], v_pooled, "vision", -1, {
        "kernel_size": VISION_POOL,
        "stride": VISION_POOL,
        "grid_h": VISION_GRID,
        "grid_w": VISION_GRID,
        "pool_type": "avg",
    })
    v_final_norm = b.rmsnorm("vision.post_norm", "Vision RMSNorm", v_pooled, VISION_DIM,
                             "multi_modal_projector.vision_soft_emb_norm.weight", "vision", -1, "vision.norm_out")
    v_proj = b.linear("vision.projector", "Vision projector", v_final_norm, HIDDEN, VISION_DIM,
                      "multi_modal_projector.vision_input_projection.weight", "vision", -1, "vision.projected")
    return v_proj


def build_audio_branch(b: Builder) -> str:
    """Build representative Conformer audio encoder + Conv2D subsampling + multimodal projector."""
    mel = b.add_tensor("input.mel", [1, AUDIO_FRAMES, AUDIO_MELS], "input", "Log-Mel spectrogram")

    # 4x Conv2D time-frequency subsampling: [1, 16, 128] -> [128, 8, 64] -> [32, 4, 32]
    c1_w = b.param("audio_tower.subsample.conv1.weight", [128, 1, 3, 3])
    c1_out = b.add_tensor("audio.sub1", [128, 8, 64], "activation", "Subsample conv 1")
    b.node("audio.subsample_conv1", "conv2d", "Conv2D subsample 1", [mel], c1_out, "audio", -1, {
        "weight": c1_w, "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1],
    })
    c2_w = b.param("audio_tower.subsample.conv2.weight", [32, 128, 3, 3])
    c2_out = b.add_tensor("audio.sub2", [32, T_AUDIO, 32], "activation", "Subsample conv 2")
    b.node("audio.subsample_conv2", "conv2d", "Conv2D subsample 2", [c1_out], c2_out, "audio", -1, {
        "weight": c2_w, "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1],
    })
    flat_frames = b.add_tensor("audio.frames_flat", [T_AUDIO, 32 * 32], "activation", "Flattened audio frames")
    b.node("audio.flatten", "reshape_groups", "Flatten freq×ch", [c2_out], flat_frames, "audio", -1, {
        "groups": T_AUDIO, "group_input": 32 * 32,
    })
    a_in = b.linear("audio.in_proj", "Audio input proj", flat_frames, AUDIO_DIM, 32 * 32,
                    "audio_tower.subsample.out_proj.weight", "audio", -1, "audio.in")

    # Representative Conformer block: Self-Attention -> Depthwise Conv1D -> FFN
    a_norm1 = b.rmsnorm("audio.pre_attn_norm", "Conformer attn norm", a_in, AUDIO_DIM,
                        "audio_tower.layers.0.self_attn_norm.weight", "audio", -1, "audio.pre_attn")
    aq = b.linear("audio.q_proj", "Audio Q proj", a_norm1, AUDIO_DIM, AUDIO_DIM,
                  "audio_tower.layers.0.self_attn.q_proj.weight", "audio", -1, "audio.q")
    ak = b.linear("audio.k_proj", "Audio K proj", a_norm1, AUDIO_DIM, AUDIO_DIM,
                  "audio_tower.layers.0.self_attn.k_proj.weight", "audio", -1, "audio.k")
    av = b.linear("audio.v_proj", "Audio V proj", a_norm1, AUDIO_DIM, AUDIO_DIM,
                  "audio_tower.layers.0.self_attn.v_proj.weight", "audio", -1, "audio.v")

    aq_h = b.add_tensor("audio.q_heads", [AUDIO_HEADS, T_AUDIO, AUDIO_HEAD_DIM], "activation", "Audio Q heads")
    ak_h = b.add_tensor("audio.k_heads", [AUDIO_HEADS, T_AUDIO, AUDIO_HEAD_DIM], "activation", "Audio K heads")
    av_h = b.add_tensor("audio.v_heads", [AUDIO_HEADS, T_AUDIO, AUDIO_HEAD_DIM], "activation", "Audio V heads")
    b.node("audio.q_reshape", "reshape_heads", "Audio Q heads", [aq], aq_h, "audio", -1,
           {"heads": AUDIO_HEADS, "head_dim": AUDIO_HEAD_DIM})
    b.node("audio.k_reshape", "reshape_heads", "Audio K heads", [ak], ak_h, "audio", -1,
           {"heads": AUDIO_HEADS, "head_dim": AUDIO_HEAD_DIM})
    b.node("audio.v_reshape", "reshape_heads", "Audio V heads", [av], av_h, "audio", -1,
           {"heads": AUDIO_HEADS, "head_dim": AUDIO_HEAD_DIM})

    a_scores = b.add_tensor("audio.scores", [AUDIO_HEADS, T_AUDIO, T_AUDIO], "activation", "Audio QK scores")
    b.node("audio.qk_dot", "qk_dot", "Audio QKᵀ", [aq_h, ak_h], a_scores, "audio", -1,
           {"heads": AUDIO_HEADS, "head_dim": AUDIO_HEAD_DIM})
    a_scaled = b.add_tensor("audio.scores_scaled", [AUDIO_HEADS, T_AUDIO, T_AUDIO], "activation", "Audio scaled scores")
    b.node("audio.scale", "scale", "Scale 1/√d", [a_scores], a_scaled, "audio", -1,
           {"factor": 1.0 / (AUDIO_HEAD_DIM ** 0.5), "heads": AUDIO_HEADS, "head_dim": AUDIO_HEAD_DIM})
    a_probs = b.add_tensor("audio.probs", [AUDIO_HEADS, T_AUDIO, T_AUDIO], "activation", "Audio attn probs")
    b.node("audio.softmax", "softmax", "Audio softmax", [a_scaled], a_probs, "audio", -1,
           {"axis": -1, "heads": AUDIO_HEADS})
    a_weighted = b.add_tensor("audio.weighted", [AUDIO_HEADS, T_AUDIO, AUDIO_HEAD_DIM], "activation", "Audio weighted V")
    b.node("audio.weighted_values", "weighted_values", "Audio A · V", [a_probs, av_h], a_weighted, "audio", -1,
           {"heads": AUDIO_HEADS, "head_dim": AUDIO_HEAD_DIM})
    a_concat = b.add_tensor("audio.concat", [T_AUDIO, AUDIO_DIM], "activation", "Audio concat heads")
    b.node("audio.concat_heads", "concat_heads", "Concat heads", [a_weighted], a_concat, "audio", -1,
           {"heads": AUDIO_HEADS, "head_dim": AUDIO_HEAD_DIM})
    a_attn_out = b.linear("audio.o_proj", "Audio attn output", a_concat, AUDIO_DIM, AUDIO_DIM,
                          "audio_tower.layers.0.self_attn.out_proj.weight", "audio", -1, "audio.attn_out")
    a_attn_res = b.add_tensor("audio.attn_residual", [T_AUDIO, AUDIO_DIM], "activation", "Audio attn residual")
    b.node("audio.attn_residual_add", "residual_add", "Audio attn residual", [a_in, a_attn_out], a_attn_res, "audio", -1, {})

    # Conformer depthwise Conv1D module
    a_conv_norm = b.rmsnorm("audio.conv_norm", "Conformer conv norm", a_attn_res, AUDIO_DIM,
                            "audio_tower.layers.0.conv_module.norm.weight", "audio", -1, "audio.conv_norm_out")
    dw_w = b.param("audio_tower.layers.0.conv_module.depthwise_conv.weight", [AUDIO_DIM, 1, AUDIO_CONV_KERNEL])
    a_dw = b.add_tensor("audio.dw_conv_out", [T_AUDIO, AUDIO_DIM], "activation", "Depthwise Conv1D")
    b.node("audio.dw_conv", "depthwise_conv", "Depthwise Conv1D", [a_conv_norm], a_dw, "audio", -1, {
        "weight": dw_w, "kernel_size": AUDIO_CONV_KERNEL, "groups": AUDIO_DIM, "stride": 1, "padding": AUDIO_CONV_KERNEL // 2,
    })
    a_conv_act = b.add_tensor("audio.conv_silu", [T_AUDIO, AUDIO_DIM], "activation", "Conformer SiLU")
    b.node("audio.conv_silu_op", "silu", "SiLU", [a_dw], a_conv_act, "audio", -1, {})
    a_pw = b.linear("audio.conv_pw", "Pointwise Conv1D", a_conv_act, AUDIO_DIM, AUDIO_DIM,
                    "audio_tower.layers.0.conv_module.pointwise_conv.weight", "audio", -1, "audio.conv_pw_out")
    a_conv_res = b.add_tensor("audio.conv_residual", [T_AUDIO, AUDIO_DIM], "activation", "Conformer conv residual")
    b.node("audio.conv_residual_add", "residual_add", "Conv residual", [a_attn_res, a_pw], a_conv_res, "audio", -1, {})

    # Conformer FFN
    a_ffn_norm = b.rmsnorm("audio.ffn_norm", "Conformer FFN norm", a_conv_res, AUDIO_DIM,
                           "audio_tower.layers.0.ffn.norm.weight", "audio", -1, "audio.ffn_norm_out")
    a_up = b.linear("audio.ffn_up", "Conformer FFN up", a_ffn_norm, AUDIO_INTER, AUDIO_DIM,
                    "audio_tower.layers.0.ffn.fc1.weight", "audio", -1, "audio.ffn_up")
    a_silu = b.add_tensor("audio.ffn_silu", [T_AUDIO, AUDIO_INTER], "activation", "Conformer FFN SiLU")
    b.node("audio.ffn_silu_op", "silu", "SiLU", [a_up], a_silu, "audio", -1, {})
    a_down = b.linear("audio.ffn_down", "Conformer FFN down", a_silu, AUDIO_DIM, AUDIO_INTER,
                      "audio_tower.layers.0.ffn.fc2.weight", "audio", -1, "audio.ffn_down")
    a_ffn_res = b.add_tensor("audio.ffn_residual", [T_AUDIO, AUDIO_DIM], "activation", "Conformer block output")
    b.node("audio.ffn_residual_add", "residual_add", "Conformer FFN residual", [a_conv_res, a_down], a_ffn_res, "audio", -1, {})

    # Audio multimodal projector into decoder hidden dim
    a_proj = b.linear("audio.projector", "Audio projector", a_ffn_res, HIDDEN, AUDIO_DIM,
                      "multi_modal_projector.audio_input_projection.weight", "audio", -1, "audio.projected")
    return a_proj


def main():
    b = Builder()

    # Vision & Audio encoders -> projected into decoder hidden space
    vision_proj = build_vision_branch(b)
    audio_proj = build_audio_branch(b)

    # Text token embedding + multimodal merge
    tok_weight = b.param("model.embed_tokens.weight", [VOCAB, HIDDEN])
    tokens = b.add_tensor("input.tokens", [T_TEXT], "input", "Token ids")
    embed = b.add_tensor("embed.output", [T_TEXT, HIDDEN], "activation", "Token embedding")
    b.node("embed.lookup", "embedding_lookup", "Token embedding", [tokens], embed, "embedding", -1, {
        "weight": tok_weight,
        "vocab_size": VOCAB,
        "embedding_dim": HIDDEN,
    })

    merged = b.add_tensor("embed.merged", [T, HIDDEN], "activation", "Merged text+vision+audio stream")
    b.node("embed.modality_merge", "modality_merge", "Modality merge", [embed, vision_proj, audio_proj],
           merged, "embedding", -1, {
               "mode": "concat",
               "modalities": ["text", "vision", "audio"],
               "token_counts": [T_TEXT, T_VISION, T_AUDIO],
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
            residual_id = merged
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
        q_heads = b.add_tensor(f"{prefix}.q_heads", [Q_HEADS, T, head_dim], "activation", "Q heads")
        b.node(f"{prefix}.q_reshape", "reshape_heads", "Q heads", [q], q_heads, "attention", layer,
               {"heads": Q_HEADS, "head_dim": head_dim})
        q_norm = b.rmsnorm(f"{prefix}.q_norm", "Q RMSNorm", q_heads, head_dim,
                           f"model.layers.{layer}.self_attn.q_norm.weight", "attention", layer,
                           f"{prefix}.q_norm", extra_attrs={"heads": Q_HEADS, "head_dim": head_dim})
        q_rot = b.add_tensor(f"{prefix}.q_rope", [Q_HEADS, T, head_dim], "activation", "Q after RoPE")
        b.node(f"{prefix}.q_rope_op", "rope", "Q RoPE", [q_norm], q_rot, "attention", layer, {
            "theta": 1000000.0 if is_full else 10000.0,
            "partial_rotary_factor": 0.25 if is_full else 1.0,
            "heads": Q_HEADS,
            "head_dim": head_dim,
        })

        if shared_kv:
            k_heads = b.add_tensor(f"{prefix}.k_cache", [KV_HEADS, T, head_dim], "input", "Shared K")
            v_heads = b.add_tensor(f"{prefix}.v_cache", [KV_HEADS, T, head_dim], "input", "Shared V")
            b.node(f"{prefix}.k_read", "cache_read", "Shared K", [], k_heads, "attention", layer,
                   {"heads": KV_HEADS, "head_axis": 0, "head_dim": head_dim})
            b.node(f"{prefix}.v_read", "cache_read", "Shared V", [], v_heads, "attention", layer,
                   {"heads": KV_HEADS, "head_axis": 0, "head_dim": head_dim})
        else:
            k_flat = b.linear(f"{prefix}.k_proj", "K projection", pre_attn, kv_dim, HIDDEN,
                              f"model.layers.{layer}.self_attn.k_proj.weight", "attention", layer,
                              f"{prefix}.k")
            v_flat = b.linear(f"{prefix}.v_proj", "V projection", pre_attn, kv_dim, HIDDEN,
                              f"model.layers.{layer}.self_attn.v_proj.weight", "attention", layer,
                              f"{prefix}.v")
            k_raw_heads = b.add_tensor(f"{prefix}.k_heads_raw", [KV_HEADS, T, head_dim], "activation", "K heads")
            v_raw_heads = b.add_tensor(f"{prefix}.v_heads_raw", [KV_HEADS, T, head_dim], "activation", "V heads")
            b.node(f"{prefix}.k_reshape", "reshape_heads", "K heads", [k_flat], k_raw_heads, "attention", layer,
                   {"heads": KV_HEADS, "head_dim": head_dim})
            b.node(f"{prefix}.v_reshape", "reshape_heads", "V heads", [v_flat], v_raw_heads, "attention", layer,
                   {"heads": KV_HEADS, "head_dim": head_dim})
            k_norm = b.rmsnorm(f"{prefix}.k_norm", "K RMSNorm", k_raw_heads, head_dim,
                               f"model.layers.{layer}.self_attn.k_norm.weight", "attention", layer,
                               f"{prefix}.k_norm", extra_attrs={"heads": KV_HEADS, "head_dim": head_dim})
            v_heads = b.rmsnorm(f"{prefix}.v_norm", "V RMSNorm", v_raw_heads, head_dim,
                                None, "attention", layer,
                                f"{prefix}.v_norm", extra_attrs={"heads": KV_HEADS, "head_dim": head_dim, "with_scale": False})
            k_heads = b.add_tensor(f"{prefix}.k_rope", [KV_HEADS, T, head_dim], "activation", "K after RoPE")
            b.node(f"{prefix}.k_rope_op", "rope", "K RoPE", [k_norm], k_heads, "attention", layer, {
                "theta": 1000000.0 if is_full else 10000.0,
                "partial_rotary_factor": 0.25 if is_full else 1.0,
                "heads": KV_HEADS,
                "head_dim": head_dim,
            })

        k_exp = b.add_tensor(f"{prefix}.k_expanded", [Q_HEADS, T, head_dim], "activation", "K repeated for GQA")
        v_exp = b.add_tensor(f"{prefix}.v_expanded", [Q_HEADS, T, head_dim], "activation", "V repeated for GQA")
        b.node(f"{prefix}.k_repeat", "repeat_kv", "Repeat K heads", [k_heads], k_exp, "attention", layer,
               {"groups": Q_HEADS // KV_HEADS, "heads": Q_HEADS, "head_dim": head_dim})
        b.node(f"{prefix}.v_repeat", "repeat_kv", "Repeat V heads", [v_heads], v_exp, "attention", layer,
               {"groups": Q_HEADS // KV_HEADS, "heads": Q_HEADS, "head_dim": head_dim})

        scores = b.add_tensor(f"{prefix}.scores", [Q_HEADS, T, T], "activation", "QK scores")
        b.node(f"{prefix}.qk_dot", "qk_dot", "QKᵀ", [q_rot, k_exp], scores, "attention", layer,
               {"heads": Q_HEADS, "head_dim": head_dim})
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
        ("L0.k_rope_op", "L2.k_read", "L0.k_rope"),
        ("L0.v_norm", "L2.v_read", "L0.v_norm"),
        ("L1.k_rope_op", "L3.k_read", "L1.k_rope"),
        ("L1.v_norm", "L3.v_read", "L1.v_norm"),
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
            "architecture": "gemma4_multimodal",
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
                "max_position_embeddings": 131072,
                "sliding_window": SLIDING_WINDOW,
                "num_kv_shared_layers": 20,
                "hidden_size_per_layer_input": PLE_DIM,
                "final_logit_softcapping": 30.0,
                "vision_hidden_size": VISION_DIM,
                "vision_num_layers": VISION_LAYERS,
                "vision_patch_size": VISION_PATCH,
                "audio_hidden_size": AUDIO_DIM,
                "audio_num_layers": AUDIO_LAYERS,
                "audio_mel_bins": AUDIO_MELS,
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
            "layer_map_subtitle": "Vision + Audio encoders · 5 sliding + 1 full · last 20 Q-only shared KV",
            "card_lines": [
                "42 layers · 8 Q / 2 KV heads · hidden 2,560",
                "Vision ViT (768) + Audio Conformer (1,536)",
                "5 sliding + 1 full · 20 Q-only shared-KV layers",
                "PLE 256 · logit softcap 30 · multimodal merge",
            ],
            "precision": "float32",
            "batch_size": 1,
            "sequence_length": T,
            "source": {
                "architecture": "gemma4_multimodal",
                "note": "Static representative multimodal skeleton: SigLIP vision encoder, Conformer audio encoder, projectors, and 42-layer Gemma 4 E4B decoder.",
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
            "desc": "Representative Gemma 4 E4B multimodal architecture: Vision ViT encoder, Audio Conformer encoder, multimodal projectors, and 42-layer decoder (sliding, full, and KV-shared).",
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
