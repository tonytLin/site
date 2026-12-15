#!/usr/bin/env python3
"""Generate a verified static LLM / Multimodal / SSM data-flow skeleton from a Hugging Face config.

Used both:
- From the CLI: `python3 tools/llm/scripts/generate_from_hf.py <hf-url-or-repo-id>`
- In the browser via Pyodide: `build_skeleton_from_hf_data(repo_id, config, ...)`

Supports:
- Decoder-only LLMs (Llama, Gemma, Qwen, Mistral, DeepSeek, GPT-2, MoE, MLA, GQA, Shared-KV)
- Multimodal VLMs / Omni models (`vision_config` and/or `audio_config` + projectors + `modality_merge`)
- State Space Models (`mamba`, `mamba2`, `falcon_mamba`)
- Vision Transformers (`vit`, `siglip`, `siglip_vision_model`, `clip_vision_model`, `dinov2`, `deit`)
- Encoder-only Transformers (`bert`, `roberta`, `albert`, `distilbert`, `electra`, `deberta`, `xlm-roberta`)
- Encoder-Decoder models (`t5`, `mt5`, `bart`, `mbart`, `whisper`)

Never loads model weights or tokenizers. Reads only metadata (`config.json`,
optional safetensors header/index) and records a transparent trace of every
field read and every architectural decision made.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import urllib.error
import urllib.request
from typing import Any

# Support both direct CLI execution and Pyodide module loading.
try:
    from validate_skeleton import verify_skeleton
except ImportError:
    _SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
    if str(_SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPT_DIR))
    from validate_skeleton import verify_skeleton


MAMBA_TYPES = {"mamba", "mamba2", "falcon_mamba"}
VIT_TYPES = {"vit", "siglip", "siglip_vision_model", "clip_vision_model", "dinov2", "deit", "beit", "eva02"}
ENCODER_ONLY_TYPES = {
    "bert", "roberta", "albert", "distilbert", "electra",
    "deberta", "deberta-v2", "xlm-roberta", "modernbert", "mpnet",
}
ENCODER_DECODER_TYPES = {"t5", "mt5", "umt5", "bart", "mbart", "whisper", "pegasus", "marian", "longt5"}


def parse_hf_url(raw: str) -> tuple[str, str]:
    """Extract (repo_id, revision) from a Hugging Face URL or `org/model` string."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("Enter a Hugging Face model URL or repo ID (e.g. meta-llama/Llama-3.1-8B).")

    text = re.sub(r"[?#].*$", "", text).rstrip("/")
    revision = "main"

    m = re.match(
        r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/([^/]+/[^/]+)(?:/(?:tree|blob|resolve|raw)/([^/]+))?",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        repo_id = m.group(1)
        if m.group(2):
            revision = m.group(2)
        return repo_id, revision

    m_repo = re.match(r"^([A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?)$", text)
    if m_repo:
        return m_repo.group(1), revision

    raise ValueError(
        "Unrecognized Hugging Face URL. Use https://huggingface.co/<org>/<model> or <org>/<model>."
    )


def _pick(cfg: dict[str, Any], *keys: str, default: Any = None) -> tuple[Any, str | None]:
    for key in keys:
        if key in cfg and cfg[key] is not None:
            return cfg[key], key
    return default, None


class SkeletonBuilder:
    def __init__(self, seq_len: int = 8):
        self.T = seq_len
        self.tensors: dict[str, dict[str, Any]] = {}
        self.nodes: list[dict[str, Any]] = []
        self.edges: list[dict[str, Any]] = []
        self.producers: dict[str, str] = {}

    def add_tensor(
        self,
        tid: str,
        shape: list[int],
        role: str = "activation",
        label: str | None = None,
        dtype: str = "float32",
    ) -> str:
        self.tensors[tid] = {
            "id": tid,
            "label": label or tid,
            "shape": [int(x) for x in shape],
            "dtype": dtype,
            "role": role,
        }
        return tid

    def param(self, name: str, shape: list[int], dtype: str = "float32") -> str:
        tid = "param." + name
        if tid not in self.tensors:
            self.add_tensor(tid, shape, "parameter", name, dtype=dtype)
        return tid

    def node(
        self,
        nid: str,
        op: str,
        label: str,
        inputs: list[str],
        output: str,
        section: str,
        layer: int,
        attrs: dict[str, Any] | None = None,
    ) -> str:
        for inp in inputs:
            if inp in self.producers:
                self.edges.append({
                    "from": self.producers[inp],
                    "to": nid,
                    "tensor": inp,
                    "kind": "data",
                })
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

    def linear(
        self,
        nid: str,
        label: str,
        x_id: str,
        out_features: int,
        in_features: int,
        weight_name: str,
        section: str,
        layer: int,
        out_id: str,
        extra_attrs: dict[str, Any] | None = None,
    ) -> str:
        in_shape = list(self.tensors[x_id]["shape"])
        out_shape = in_shape[:-1] + [int(out_features)]
        weight = self.param(weight_name, [int(out_features), int(in_features)])
        out = self.add_tensor(out_id, out_shape, label=label)
        attrs: dict[str, Any] = {
            "weight": weight,
            "input_features": int(in_features),
            "output_features": int(out_features),
            "operation": "X @ Wᵀ",
        }
        if extra_attrs:
            attrs.update(extra_attrs)
        self.node(nid, "linear", label, [x_id], out, section, layer, attrs)
        return out

    def norm(
        self,
        nid: str,
        op: str,
        label: str,
        x_id: str,
        dim: int,
        weight_name: str | None,
        section: str,
        layer: int,
        out_id: str,
        epsilon: float = 1e-6,
        extra_attrs: dict[str, Any] | None = None,
    ) -> str:
        in_shape = list(self.tensors[x_id]["shape"])
        out = self.add_tensor(out_id, in_shape, label=label)
        attrs: dict[str, Any] = {
            "epsilon": epsilon,
            "operation": (
                "x / rms(x) * γ" if op == "rmsnorm" and weight_name
                else "x / rms(x)" if op == "rmsnorm"
                else "(x - μ) / √(σ² + ε) * γ + β"
            ),
        }
        if weight_name:
            attrs["weight"] = self.param(weight_name, [int(dim)])
        if extra_attrs:
            attrs.update(extra_attrs)
        self.node(nid, op, label, [x_id], out, section, layer, attrs)
        return out


def _detect_activation(raw_act: Any) -> tuple[str, str]:
    raw = str(raw_act or "silu").lower()
    if any(k in raw for k in ("relu2", "relu_squared", "squared_relu", "relu^2")):
        return "relu2", "ReLU²"
    if "gelu" in raw:
        return "gelu", "GELU"
    if "silu" in raw or "swish" in raw:
        return "silu", "SiLU"
    if "relu" in raw:
        return "relu", "ReLU"
    return "silu", raw.upper()


def _detect_auto_map_warning(
    raw_config: dict[str, Any],
    model_type: str,
    hf_weight_keys: list[str] | None = None,
    hf_weight_shapes: dict[str, list[int]] | None = None,
) -> dict[str, Any] | None:
    auto_map = raw_config.get("auto_map")
    if not auto_map:
        return None
    checkpoint_verified = bool(hf_weight_keys) or bool(hf_weight_shapes)
    if checkpoint_verified:
        message = (
            f"Custom `auto_map` (`trust_remote_code`) detected for `{model_type}`. "
            "Architecture was inferred from `config.json` and `model.safetensors.index.json` weight keys, "
            "but custom `modeling_*.py` forward ops (e.g. specialized gating, routing, or custom kernels) "
            "may be simplified beyond what metadata and checkpoint keys reveal."
        )
    else:
        message = (
            f"Custom `auto_map` (`trust_remote_code`) detected for `{model_type}`. "
            "Because custom `modeling_*.py` code is not executed, custom forward ops may be simplified "
            "beyond what `config.json` alone reveals."
        )
    return {
        "has_auto_map": True,
        "model_type": model_type,
        "checkpoint_verified": checkpoint_verified,
        "message": message,
    }


def _inspect_checkpoint_weights(
    hf_weight_keys: list[str] | None,
    hf_weight_shapes: dict[str, list[int]] | None,
    num_layers: int,
    qk_rope_head_dim: int = 0,
) -> dict[str, Any]:
    """Inspect checkpoint tensor names/shapes BEFORE building the graph."""
    all_keys: list[str] = []
    if hf_weight_keys:
        all_keys.extend(str(k) for k in hf_weight_keys)
    if hf_weight_shapes:
        seen = set(all_keys)
        for k in hf_weight_shapes.keys():
            ks = str(k)
            if ks not in seen:
                all_keys.append(ks)
                seen.add(ks)

    info: dict[str, Any] = {
        "key_count": len(all_keys),
        "has_qk_norm": False,
        "has_shared_gate": False,
        "has_residual_gate": False,
        "num_experts": 0,
        "first_k_dense": 0,
        "shared_experts": 0,
        "q_lora_rank": 0,
        "kv_lora_rank": 0,
        "dense_intermediate_size": 0,
        "moe_intermediate_size": 0,
        "matched_examples": {},
    }
    if not all_keys:
        return info

    qk_norm_re = re.compile(r"(?:^|\.)(?:q_norm|k_norm|q_layernorm|k_layernorm)(?:\.|$)")
    expert_idx_re = re.compile(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)\.(?:.*\.)?experts\.(\d+)(?:\.|$)")
    expert_any_re = re.compile(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)\.(?:.*\.)?experts(?:\.|$)")
    dense_mlp_re = re.compile(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)\.(?:.*\.)?(?:mlp|feed_forward)\.(?:gate_proj|up_proj|fc1|w1|c_fc)(?:\.|$)")
    shared_idx_re = re.compile(r"(?:^|\.)shared_experts\.(\d+)(?:\.|$)")
    shared_any_re = re.compile(r"(?:^|\.)shared_experts?(?:\.|_|$)")
    shared_gate_re = re.compile(r"(?:^|\.)shared_experts?(?:\.\d+)?\.(?:gate_proj|w1)(?:\.|$)")
    res_gate_re = re.compile(r"(?:^|\.)(?:residual_gate|attn_res_gate|mlp_res_gate|gated_residual)(?:\.|$)")

    max_expert_idx = -1
    expert_layers: set[int] = set()
    dense_mlp_layers: set[int] = set()
    max_shared_idx = -1
    has_shared_expert = False

    for k in all_keys:
        if not info["has_qk_norm"] and qk_norm_re.search(k):
            info["has_qk_norm"] = True
            info["matched_examples"]["qk_norm"] = k
        if not info["has_shared_gate"] and shared_gate_re.search(k):
            info["has_shared_gate"] = True
        if not info["has_residual_gate"] and res_gate_re.search(k):
            info["has_residual_gate"] = True
            info["matched_examples"]["gated_residual"] = k

        m_exp = expert_idx_re.search(k)
        if m_exp:
            layer_i = int(m_exp.group(1))
            exp_i = int(m_exp.group(2))
            expert_layers.add(layer_i)
            if exp_i > max_expert_idx:
                max_expert_idx = exp_i
                info["matched_examples"]["experts"] = k
        else:
            m_any = expert_any_re.search(k)
            if m_any:
                expert_layers.add(int(m_any.group(1)))
                info["matched_examples"].setdefault("experts", k)

        if not shared_any_re.search(k) and ".experts." not in k:
            m_dense = dense_mlp_re.search(k)
            if m_dense:
                dense_mlp_layers.add(int(m_dense.group(1)))

        m_sh_idx = shared_idx_re.search(k)
        if m_sh_idx:
            has_shared_expert = True
            max_shared_idx = max(max_shared_idx, int(m_sh_idx.group(1)))
            info["matched_examples"].setdefault("shared_experts", k)
        elif shared_any_re.search(k):
            has_shared_expert = True
            info["matched_examples"].setdefault("shared_experts", k)

    if max_expert_idx >= 0:
        info["num_experts"] = max_expert_idx + 1

    if expert_layers:
        min_exp_layer = min(expert_layers)
        if 0 < min_exp_layer < num_layers:
            info["first_k_dense"] = min_exp_layer
            info["matched_examples"]["first_k_dense"] = (
                f"dense L0..L{min_exp_layer - 1}" + (f" (verified dense keys on {sorted(l for l in dense_mlp_layers if l < min_exp_layer)[:4]})" if any(l < min_exp_layer for l in dense_mlp_layers) else "")
                + f", first MoE at L{min_exp_layer}"
            )

    if has_shared_expert:
        info["shared_experts"] = max(1, max_shared_idx + 1)

    if hf_weight_shapes:
        qa_re = re.compile(r"(?:^|\.)(?:wq_a|q_a_proj)(?:\.|$)")
        qa_norm_re = re.compile(r"(?:^|\.)(?:q_a_layernorm|q_a_norm)(?:\.|$)")
        kva_re = re.compile(r"(?:^|\.)(?:wkv_a|kv_a_proj_with_mqa|kv_a_proj)(?:\.|$)")
        kva_norm_re = re.compile(r"(?:^|\.)(?:kv_a_layernorm|kv_a_norm)(?:\.|$)")
        for k, sh in hf_weight_shapes.items():
            if not isinstance(sh, (list, tuple)) or not sh:
                continue
            ks = str(k)
            if info["q_lora_rank"] == 0:
                if qa_norm_re.search(ks) and len(sh) == 1 and int(sh[0]) > 0:
                    info["q_lora_rank"] = int(sh[0])
                    info["matched_examples"]["q_lora_rank"] = f"{ks} {list(sh)}"
                elif qa_re.search(ks) and len(sh) == 2 and int(sh[0]) > 0:
                    info["q_lora_rank"] = int(sh[0])
                    info["matched_examples"]["q_lora_rank"] = f"{ks} {list(sh)}"
            if info["kv_lora_rank"] == 0:
                if kva_norm_re.search(ks) and len(sh) == 1 and int(sh[0]) > 0:
                    info["kv_lora_rank"] = int(sh[0])
                    info["matched_examples"]["kv_lora_rank"] = f"{ks} {list(sh)}"
                elif kva_re.search(ks) and len(sh) == 2 and int(sh[0]) > 0:
                    rank = int(sh[0])
                    if "with_mqa" in ks and qk_rope_head_dim > 0 and rank > qk_rope_head_dim:
                        rank = rank - qk_rope_head_dim
                    info["kv_lora_rank"] = rank
                    info["matched_examples"]["kv_lora_rank"] = f"{ks} {list(sh)}"
            if info["num_experts"] == 0 and expert_any_re.search(ks) and len(sh) == 3 and int(sh[0]) > 1:
                info["num_experts"] = int(sh[0])
                info["matched_examples"]["experts"] = f"{ks} {list(sh)}"
            if info["dense_intermediate_size"] == 0 and not shared_any_re.search(ks) and ".experts." not in ks:
                m_dense = dense_mlp_re.search(ks)
                if m_dense and int(m_dense.group(1)) == 0 and len(sh) == 2 and int(sh[0]) > 0:
                    info["dense_intermediate_size"] = int(sh[0])
                    info["matched_examples"]["dense_intermediate_size"] = f"{ks} {list(sh)}"
            if info["moe_intermediate_size"] == 0 and expert_idx_re.search(ks) and re.search(r"(?:up_proj|gate_proj|w1|w3)(?:\.|$)", ks):
                if len(sh) == 2 and int(sh[0]) > 0:
                    info["moe_intermediate_size"] = int(sh[0])
                    info["matched_examples"]["moe_intermediate_size"] = f"{ks} {list(sh)}"

    return info


def _detect_gated_mlp(model_type: str, cfg: dict[str, Any], act_op: str) -> bool:
    mt = model_type.lower()
    if any(k in mt for k in ("gpt2", "gpt_neo", "gptj", "opt", "bloom", "bert", "roberta", "gpt_neox", "whisper", "bart", "vit", "siglip", "clip")):
        return False
    if cfg.get("gated_mlp") is False or cfg.get("is_gated_act") is False:
        return False
    if cfg.get("is_gated_act") is True:
        return True
    if "t5" in mt:
        return "gated" in str(cfg.get("feed_forward_proj", "")).lower()
    return True


def _format_ctx_len(tokens: int) -> str:
    if tokens >= 1_000_000:
        m = tokens / 1_048_576
        if abs(m - round(m)) < 0.05:
            return f"{int(round(m))}M"
        return f"{tokens / 1_000_000:.1f}M"
    if tokens >= 1024:
        k = tokens / 1024
        if abs(k - round(k)) < 0.05:
            return f"{int(round(k))}K"
        return f"{tokens:,}"
    return f"{tokens:,}"


def _infer_layer_schedule(
    num_layers: int,
    cfg: dict[str, Any],
    model_type: str,
    sliding_window: int | None,
    num_kv_shared: int,
    first_k_dense: int,
    is_moe: bool,
    global_every_n: int | None = None,
) -> list[dict[str, Any]]:
    raw_types = cfg.get("layer_types") or cfg.get("layers_block_type")
    hybrid_pattern = str(cfg.get("hybrid_override_pattern") or "").strip()
    attn_layer_idx = set(cfg.get("attn_layer_idx") or []) if isinstance(cfg.get("attn_layer_idx"), list) else None
    attn_period = cfg.get("attn_layer_period")
    attn_offset = int(cfg.get("attn_layer_offset") or 0)
    schedule: list[dict[str, Any]] = []
    for idx in range(num_layers):
        ffn_override: str | None = None
        if isinstance(raw_types, list) and idx < len(raw_types):
            lt = str(raw_types[idx]).lower()
            if "kda" in lt:
                attn = "kda"
            elif "deltanet" in lt or "delta_net" in lt or "gated_delta" in lt:
                attn = "deltanet"
            elif "delta" in lt or "linear_attention" in lt:
                attn = "delta"
            elif "sliding" in lt or "local" in lt or "chunked" in lt:
                attn = "sliding"
            elif "mamba" in lt or "ssm" in lt:
                attn = "ssm"
            elif "sparse" in lt or "msa" in lt:
                attn = "sparse"
            elif "mlp" in lt:
                attn = "mlp"
            else:
                attn = "full"
        elif hybrid_pattern and idx < len(hybrid_pattern):
            ch = hybrid_pattern[idx]
            if ch == "M":
                attn = "ssm"
                ffn_override = "none"
            elif ch == "*":
                attn = "full"
                ffn_override = "none"
            elif ch == "E":
                attn = "mlp"
                ffn_override = "moe"
            else:
                attn = "mlp"
                ffn_override = "dense"
        elif attn_layer_idx is not None and isinstance(cfg.get("ssm_cfg"), dict):
            attn = "full" if idx in attn_layer_idx else "ssm"
        elif isinstance(attn_period, (int, float)) and int(attn_period) > 1 and ("jamba" in model_type or "zamba" in model_type or "mamba" in model_type):
            attn = "full" if ((idx - attn_offset) % int(attn_period) == 0) else "ssm"
        elif global_every_n and global_every_n > 1:
            attn = "full" if ((idx + 1) % global_every_n == 0) else "sliding"
        elif sliding_window and ("gemma2" in model_type or "gemma3" in model_type):
            attn = "sliding" if (idx % 2 == 0) else "full"
        elif sliding_window and ("mistral" in model_type or "qwen" in model_type):
            attn = "sliding"
        else:
            attn = "full"

        kv = "shared" if (num_kv_shared > 0 and idx >= num_layers - num_kv_shared) else (
            "producer" if num_kv_shared > 0 else "none"
        )
        if ffn_override is not None:
            ffn_kind = ffn_override
        else:
            ffn_kind = "dense" if (not is_moe or idx < first_k_dense) else "moe"
        entry: dict[str, Any] = {
            "layer": idx,
            "attention": attn,
            "kv": kv,
            "ffn": ffn_kind,
            "engram": False,
        }
        if is_moe:
            entry["dense"] = ffn_kind == "dense"
        schedule.append(entry)
    return schedule


def _finalize_result(
    skeleton: dict[str, Any],
    trace: list[dict[str, Any]],
    variants: list[dict[str, Any]],
    b: SkeletonBuilder,
    use_representative: bool,
    hf_weight_shapes: dict[str, list[int]] | None,
    hf_weight_keys: list[str] | None,
    auto_map_warning: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if auto_map_warning:
        trace.append({
            "step": "Custom Code",
            "status": "warning",
            "title": f"Custom `auto_map` (`trust_remote_code`) detected for `{auto_map_warning['model_type']}`",
            "detail": auto_map_warning["message"],
            "fields": {
                "has_auto_map": True,
                "model_type": auto_map_warning["model_type"],
                "checkpoint_verified": auto_map_warning["checkpoint_verified"],
            },
        })

    trace.append({
        "step": "Graph",
        "title": f"Built data-flow graph ({len(b.nodes)} ops, {len(b.edges)} edges)",
        "detail": (
            f"Constructed {len(variants)} {'representative layer variant(s)' if use_representative else 'explicit layer(s)'}, "
            f"{len(b.tensors)} shape-only tensors (activations + fixed weights)."
        ),
        "fields": {
            "nodes": len(b.nodes),
            "edges": len(b.edges),
            "tensors": len(b.tensors),
            "layer_mode": skeleton["model"]["layer_mode"],
            "variants": [v["label"].replace("\n", " ") for v in variants],
        },
    })

    verification = verify_skeleton(
        skeleton,
        hf_weight_shapes=hf_weight_shapes,
        hf_weight_keys=hf_weight_keys,
    )
    trace.append({
        "step": "Verify",
        "title": (
            f"Verified ({sum(1 for c in verification['checks'] if c['ok'])}/{len(verification['checks'])} checks passed)"
            if verification["ok"]
            else f"Verification found {len(verification['errors'])} issue(s)"
        ),
        "detail": "; ".join(f"{c['title']}: {c['detail']}" for c in verification["checks"]),
        "fields": {
            "ok": verification["ok"],
            "checks_passed": sum(1 for c in verification["checks"] if c["ok"]),
            "checks_total": len(verification["checks"]),
        },
    })
    return {
        "skeleton": skeleton,
        "trace": trace,
        "verification": verification,
        "auto_map_warning": auto_map_warning,
    }


def _attach_vision_encoder(
    b: SkeletonBuilder,
    vcfg: dict[str, Any],
    target_hidden: int,
    section: str = "vision",
    layer: int = -1,
    with_projector: bool = True,
) -> tuple[str, int, dict[str, Any]]:
    """Build a representative ViT vision encoder (+ optional 2D pool & projector)."""
    v_hidden = int(_pick(vcfg, "hidden_size", "embed_dim", "width", default=768)[0] or 768)
    v_heads = int(_pick(vcfg, "num_attention_heads", "num_heads", default=max(1, v_hidden // 64))[0] or 12)
    v_head_dim = max(1, v_hidden // v_heads)
    v_hidden = v_heads * v_head_dim  # Guarantee exact divisibility
    v_inter = int(_pick(vcfg, "intermediate_size", "mlp_dim", default=v_hidden * 4)[0] or (v_hidden * 4))
    v_layers = int(_pick(vcfg, "num_hidden_layers", "depth", "num_layers", default=12)[0] or 12)
    patch_size = int(_pick(vcfg, "patch_size", default=14)[0] or 14)
    channels = int(_pick(vcfg, "num_channels", default=3)[0] or 3)
    grid = 4
    img_sz = grid * patch_size
    n_patches = grid * grid  # 16
    pool_k = 2
    n_pooled = n_patches // (pool_k * pool_k)  # 4

    norm_op = "rmsnorm" if vcfg.get("rms_norm_eps") is not None else "layernorm"
    norm_eps = float(vcfg.get("rms_norm_eps") or vcfg.get("layer_norm_eps") or 1e-6)
    act_op, act_label = _detect_activation(vcfg.get("hidden_act") or vcfg.get("hidden_activation") or "gelu")

    img = b.add_tensor("input.image", [channels, img_sz, img_sz], "input", "Input RGB image")
    pe_w = b.param("vision_tower.patch_embed.weight", [v_hidden, channels, patch_size, patch_size])
    patches = b.add_tensor("vision.patches", [n_patches, v_hidden], "activation", "Vision patch tokens")
    b.node("vision.patch_embed", "patch_embed", "Patch embed", [img], patches, "vision", -1, {
        "weight": pe_w,
        "patch_size": patch_size,
        "stride": patch_size,
        "grid_h": grid,
        "grid_w": grid,
        "vision_layers": v_layers,
    })

    block_section = section
    block_layer = layer
    v_norm1 = b.norm("vision.pre_attn_norm", norm_op, "ViT pre-attn norm", patches, v_hidden,
                     "vision_tower.layers.0.layer_norm1.weight", block_section, block_layer, "vision.pre_attn", epsilon=norm_eps)
    vq = b.linear("vision.q_proj", "ViT Q projection", v_norm1, v_hidden, v_hidden,
                  "vision_tower.layers.0.self_attn.q_proj.weight", block_section, block_layer, "vision.q")
    vk = b.linear("vision.k_proj", "ViT K projection", v_norm1, v_hidden, v_hidden,
                  "vision_tower.layers.0.self_attn.k_proj.weight", block_section, block_layer, "vision.k")
    vv = b.linear("vision.v_proj", "ViT V projection", v_norm1, v_hidden, v_hidden,
                  "vision_tower.layers.0.self_attn.v_proj.weight", block_section, block_layer, "vision.v")

    vq_h = b.add_tensor("vision.q_heads", [v_heads, n_patches, v_head_dim], "activation", "ViT Q heads")
    vk_h = b.add_tensor("vision.k_heads", [v_heads, n_patches, v_head_dim], "activation", "ViT K heads")
    vv_h = b.add_tensor("vision.v_heads", [v_heads, n_patches, v_head_dim], "activation", "ViT V heads")
    b.node("vision.q_reshape", "reshape_heads", "ViT Q heads", [vq], vq_h, block_section, block_layer,
           {"heads": v_heads, "head_dim": v_head_dim})
    b.node("vision.k_reshape", "reshape_heads", "ViT K heads", [vk], vk_h, block_section, block_layer,
           {"heads": v_heads, "head_dim": v_head_dim})
    b.node("vision.v_reshape", "reshape_heads", "ViT V heads", [vv], vv_h, block_section, block_layer,
           {"heads": v_heads, "head_dim": v_head_dim})

    v_scores = b.add_tensor("vision.scores", [v_heads, n_patches, n_patches], "activation", "ViT QK scores")
    b.node("vision.qk_dot", "qk_dot", "ViT QKᵀ", [vq_h, vk_h], v_scores, block_section, block_layer,
           {"heads": v_heads, "head_dim": v_head_dim})
    v_scaled = b.add_tensor("vision.scores_scaled", [v_heads, n_patches, n_patches], "activation", "ViT scaled scores")
    b.node("vision.scale", "scale", "Scale 1/√d", [v_scores], v_scaled, block_section, block_layer,
           {"factor": 1.0 / (v_head_dim ** 0.5), "heads": v_heads, "head_dim": v_head_dim})
    v_probs = b.add_tensor("vision.probs", [v_heads, n_patches, n_patches], "activation", "ViT attn probs")
    b.node("vision.softmax", "softmax", "ViT softmax", [v_scaled], v_probs, block_section, block_layer,
           {"axis": -1, "heads": v_heads})
    v_weighted = b.add_tensor("vision.weighted", [v_heads, n_patches, v_head_dim], "activation", "ViT weighted V")
    b.node("vision.weighted_values", "weighted_values", "ViT A · V", [v_probs, vv_h], v_weighted, block_section, block_layer,
           {"heads": v_heads, "head_dim": v_head_dim})
    v_concat = b.add_tensor("vision.concat", [n_patches, v_hidden], "activation", "ViT concat heads")
    b.node("vision.concat_heads", "concat_heads", "Concat heads", [v_weighted], v_concat, block_section, block_layer,
           {"heads": v_heads, "head_dim": v_head_dim})
    v_attn_out = b.linear("vision.o_proj", "ViT attn output", v_concat, v_hidden, v_hidden,
                          "vision_tower.layers.0.self_attn.out_proj.weight", block_section, block_layer, "vision.attn_out")
    v_attn_res = b.add_tensor("vision.attn_residual", [n_patches, v_hidden], "activation", "ViT attn residual")
    b.node("vision.attn_residual_add", "residual_add", "ViT attn residual", [patches, v_attn_out], v_attn_res,
           block_section, block_layer, {})

    v_norm2 = b.norm("vision.pre_ffn_norm", norm_op, "ViT pre-MLP norm", v_attn_res, v_hidden,
                     "vision_tower.layers.0.layer_norm2.weight", block_section, block_layer, "vision.pre_ffn", epsilon=norm_eps)
    v_up = b.linear("vision.mlp_up", "ViT MLP up", v_norm2, v_inter, v_hidden,
                    "vision_tower.layers.0.mlp.fc1.weight", block_section, block_layer, "vision.mlp_up")
    v_act = b.add_tensor("vision.mlp_act", [n_patches, v_inter], "activation", f"ViT {act_label}")
    b.node("vision.mlp_act_op", act_op, act_label, [v_up], v_act, block_section, block_layer, {})
    v_down = b.linear("vision.mlp_down", "ViT MLP down", v_act, v_hidden, v_inter,
                      "vision_tower.layers.0.mlp.fc2.weight", block_section, block_layer, "vision.mlp_down")
    v_ffn_res = b.add_tensor("vision.ffn_residual", [n_patches, v_hidden], "activation", "ViT block output")
    b.node("vision.ffn_residual_add", "residual_add", "ViT MLP residual", [v_attn_res, v_down], v_ffn_res,
           block_section, block_layer, {})

    meta = {
        "vision_hidden_size": v_hidden,
        "vision_num_layers": v_layers,
        "vision_num_heads": v_heads,
        "vision_patch_size": patch_size,
        "vision_intermediate_size": v_inter,
    }

    if not with_projector:
        return v_ffn_res, n_patches, meta

    v_pooled = b.add_tensor("vision.pooled", [n_pooled, v_hidden], "activation", "2D pooled vision tokens")
    b.node("vision.pool2d", "pool2d", "2D spatial pool", [v_ffn_res], v_pooled, "vision", -1, {
        "kernel_size": pool_k, "stride": pool_k, "grid_h": grid, "grid_w": grid, "pool_type": "avg",
    })
    v_norm_out = b.norm("vision.post_norm", norm_op, "Vision post-norm", v_pooled, v_hidden,
                        "multi_modal_projector.vision_norm.weight", "vision", -1, "vision.norm_out", epsilon=norm_eps)
    v_proj = b.linear("vision.projector", "Vision projector", v_norm_out, target_hidden, v_hidden,
                      "multi_modal_projector.vision_projection.weight", "vision", -1, "vision.projected")
    return v_proj, n_pooled, meta


def _attach_audio_encoder(
    b: SkeletonBuilder,
    acfg: dict[str, Any],
    target_hidden: int,
) -> tuple[str, int, dict[str, Any]]:
    """Build a representative Conformer audio encoder + Conv2D subsampling + multimodal projector."""
    a_hidden = int(_pick(acfg, "hidden_size", "d_model", "encoder_dim", default=1024)[0] or 1024)
    a_heads = int(_pick(acfg, "num_attention_heads", "encoder_attention_heads", "num_heads", default=8)[0] or 8)
    a_head_dim = max(1, a_hidden // a_heads)
    a_hidden = a_heads * a_head_dim
    a_inter = int(_pick(acfg, "intermediate_size", "encoder_ffn_dim", default=a_hidden * 4)[0] or (a_hidden * 4))
    a_layers = int(_pick(acfg, "num_hidden_layers", "encoder_layers", "num_layers", default=12)[0] or 12)
    mel_bins = int(_pick(acfg, "num_mel_bins", "input_feat_size", "feature_size", default=128)[0] or 128)
    mel_bins = max(8, (mel_bins // 4) * 4)  # Ensure clean 4x Conv2D subsampling
    conv_k = int(_pick(acfg, "conv_kernel_size", "depthwise_conv_kernel_size", default=5)[0] or 5)
    if conv_k % 2 == 0:
        conv_k += 1

    a_frames = 16
    t_audio = a_frames // 4  # 4
    f_sub = mel_bins // 4
    sub_ch = 32
    norm_op = "rmsnorm" if acfg.get("rms_norm_eps") is not None else "layernorm"
    norm_eps = float(acfg.get("rms_norm_eps") or acfg.get("layer_norm_eps") or 1e-6)

    mel = b.add_tensor("input.mel", [1, a_frames, mel_bins], "input", "Log-Mel spectrogram")
    c1_w = b.param("audio_tower.subsample.conv1.weight", [64, 1, 3, 3])
    c1_out = b.add_tensor("audio.sub1", [64, a_frames // 2, mel_bins // 2], "activation", "Subsample conv 1")
    b.node("audio.subsample_conv1", "conv2d", "Conv2D subsample 1", [mel], c1_out, "audio", -1, {
        "weight": c1_w, "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1],
    })
    c2_w = b.param("audio_tower.subsample.conv2.weight", [sub_ch, 64, 3, 3])
    c2_out = b.add_tensor("audio.sub2", [sub_ch, t_audio, f_sub], "activation", "Subsample conv 2")
    b.node("audio.subsample_conv2", "conv2d", "Conv2D subsample 2", [c1_out], c2_out, "audio", -1, {
        "weight": c2_w, "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1],
    })
    flat_dim = sub_ch * f_sub
    flat_frames = b.add_tensor("audio.frames_flat", [t_audio, flat_dim], "activation", "Flattened audio frames")
    b.node("audio.flatten", "reshape_groups", "Flatten freq×ch", [c2_out], flat_frames, "audio", -1, {
        "groups": t_audio, "group_input": flat_dim,
    })
    a_in = b.linear("audio.in_proj", "Audio input proj", flat_frames, a_hidden, flat_dim,
                    "audio_tower.subsample.out_proj.weight", "audio", -1, "audio.in")

    a_norm1 = b.norm("audio.pre_attn_norm", norm_op, "Conformer attn norm", a_in, a_hidden,
                     "audio_tower.layers.0.self_attn_norm.weight", "audio", -1, "audio.pre_attn", epsilon=norm_eps)
    aq = b.linear("audio.q_proj", "Audio Q proj", a_norm1, a_hidden, a_hidden,
                  "audio_tower.layers.0.self_attn.q_proj.weight", "audio", -1, "audio.q")
    ak = b.linear("audio.k_proj", "Audio K proj", a_norm1, a_hidden, a_hidden,
                  "audio_tower.layers.0.self_attn.k_proj.weight", "audio", -1, "audio.k")
    av = b.linear("audio.v_proj", "Audio V proj", a_norm1, a_hidden, a_hidden,
                  "audio_tower.layers.0.self_attn.v_proj.weight", "audio", -1, "audio.v")

    aq_h = b.add_tensor("audio.q_heads", [a_heads, t_audio, a_head_dim], "activation", "Audio Q heads")
    ak_h = b.add_tensor("audio.k_heads", [a_heads, t_audio, a_head_dim], "activation", "Audio K heads")
    av_h = b.add_tensor("audio.v_heads", [a_heads, t_audio, a_head_dim], "activation", "Audio V heads")
    b.node("audio.q_reshape", "reshape_heads", "Audio Q heads", [aq], aq_h, "audio", -1,
           {"heads": a_heads, "head_dim": a_head_dim})
    b.node("audio.k_reshape", "reshape_heads", "Audio K heads", [ak], ak_h, "audio", -1,
           {"heads": a_heads, "head_dim": a_head_dim})
    b.node("audio.v_reshape", "reshape_heads", "Audio V heads", [av], av_h, "audio", -1,
           {"heads": a_heads, "head_dim": a_head_dim})

    a_scores = b.add_tensor("audio.scores", [a_heads, t_audio, t_audio], "activation", "Audio QK scores")
    b.node("audio.qk_dot", "qk_dot", "Audio QKᵀ", [aq_h, ak_h], a_scores, "audio", -1,
           {"heads": a_heads, "head_dim": a_head_dim})
    a_scaled = b.add_tensor("audio.scores_scaled", [a_heads, t_audio, t_audio], "activation", "Audio scaled scores")
    b.node("audio.scale", "scale", "Scale 1/√d", [a_scores], a_scaled, "audio", -1,
           {"factor": 1.0 / (a_head_dim ** 0.5), "heads": a_heads, "head_dim": a_head_dim})
    a_probs = b.add_tensor("audio.probs", [a_heads, t_audio, t_audio], "activation", "Audio attn probs")
    b.node("audio.softmax", "softmax", "Audio softmax", [a_scaled], a_probs, "audio", -1,
           {"axis": -1, "heads": a_heads})
    a_weighted = b.add_tensor("audio.weighted", [a_heads, t_audio, a_head_dim], "activation", "Audio weighted V")
    b.node("audio.weighted_values", "weighted_values", "Audio A · V", [a_probs, av_h], a_weighted, "audio", -1,
           {"heads": a_heads, "head_dim": a_head_dim})
    a_concat = b.add_tensor("audio.concat", [t_audio, a_hidden], "activation", "Audio concat heads")
    b.node("audio.concat_heads", "concat_heads", "Concat heads", [a_weighted], a_concat, "audio", -1,
           {"heads": a_heads, "head_dim": a_head_dim})
    a_attn_out = b.linear("audio.o_proj", "Audio attn output", a_concat, a_hidden, a_hidden,
                          "audio_tower.layers.0.self_attn.out_proj.weight", "audio", -1, "audio.attn_out")
    a_attn_res = b.add_tensor("audio.attn_residual", [t_audio, a_hidden], "activation", "Audio attn residual")
    b.node("audio.attn_residual_add", "residual_add", "Audio attn residual", [a_in, a_attn_out], a_attn_res, "audio", -1, {})

    a_conv_norm = b.norm("audio.conv_norm", norm_op, "Conformer conv norm", a_attn_res, a_hidden,
                         "audio_tower.layers.0.conv_module.norm.weight", "audio", -1, "audio.conv_norm_out", epsilon=norm_eps)
    dw_w = b.param("audio_tower.layers.0.conv_module.depthwise_conv.weight", [a_hidden, 1, conv_k])
    a_dw = b.add_tensor("audio.dw_conv_out", [t_audio, a_hidden], "activation", "Depthwise Conv1D")
    b.node("audio.dw_conv", "depthwise_conv", "Depthwise Conv1D", [a_conv_norm], a_dw, "audio", -1, {
        "weight": dw_w, "kernel_size": conv_k, "groups": a_hidden, "stride": 1, "padding": conv_k // 2,
    })
    a_conv_act = b.add_tensor("audio.conv_silu", [t_audio, a_hidden], "activation", "Conformer SiLU")
    b.node("audio.conv_silu_op", "silu", "SiLU", [a_dw], a_conv_act, "audio", -1, {})
    a_pw = b.linear("audio.conv_pw", "Pointwise Conv1D", a_conv_act, a_hidden, a_hidden,
                    "audio_tower.layers.0.conv_module.pointwise_conv.weight", "audio", -1, "audio.conv_pw_out")
    a_conv_res = b.add_tensor("audio.conv_residual", [t_audio, a_hidden], "activation", "Conformer conv residual")
    b.node("audio.conv_residual_add", "residual_add", "Conv residual", [a_attn_res, a_pw], a_conv_res, "audio", -1, {})

    a_ffn_norm = b.norm("audio.ffn_norm", norm_op, "Conformer FFN norm", a_conv_res, a_hidden,
                        "audio_tower.layers.0.ffn.norm.weight", "audio", -1, "audio.ffn_norm_out", epsilon=norm_eps)
    a_up = b.linear("audio.ffn_up", "Conformer FFN up", a_ffn_norm, a_inter, a_hidden,
                    "audio_tower.layers.0.ffn.fc1.weight", "audio", -1, "audio.ffn_up")
    a_silu = b.add_tensor("audio.ffn_silu", [t_audio, a_inter], "activation", "Conformer FFN SiLU")
    b.node("audio.ffn_silu_op", "silu", "SiLU", [a_up], a_silu, "audio", -1, {})
    a_down = b.linear("audio.ffn_down", "Conformer FFN down", a_silu, a_hidden, a_inter,
                      "audio_tower.layers.0.ffn.fc2.weight", "audio", -1, "audio.ffn_down")
    a_ffn_res = b.add_tensor("audio.ffn_residual", [t_audio, a_hidden], "activation", "Conformer block output")
    b.node("audio.ffn_residual_add", "residual_add", "Conformer FFN residual", [a_conv_res, a_down], a_ffn_res, "audio", -1, {})

    a_proj = b.linear("audio.projector", "Audio projector", a_ffn_res, target_hidden, a_hidden,
                      "multi_modal_projector.audio_projection.weight", "audio", -1, "audio.projected")
    meta = {
        "audio_hidden_size": a_hidden,
        "audio_num_layers": a_layers,
        "audio_mel_bins": mel_bins,
    }
    return a_proj, t_audio, meta


def _pick_mamba(raw_config: dict[str, Any], ssm_cfg: dict[str, Any], *keys: str, default: Any = None) -> tuple[Any, str | None]:
    val, key = _pick(raw_config, *keys, default=None)
    if val is not None:
        return val, key
    val, key = _pick(ssm_cfg, *keys, default=None)
    if val is not None:
        return val, f"ssm_cfg.{key}"
    return default, None


def _build_mamba_skeleton(
    repo_id: str,
    raw_config: dict[str, Any],
    revision: str,
    seq_len: int,
    trace: list[dict[str, Any]],
    hf_weight_shapes: dict[str, list[int]] | None,
    hf_weight_keys: list[str] | None,
    files_read: list[str] | None,
) -> dict[str, Any]:
    ssm_cfg = raw_config.get("ssm_cfg") if isinstance(raw_config.get("ssm_cfg"), dict) else {}
    ssm_layer = str(ssm_cfg.get("layer") or "").lower()
    raw_model_type = str(raw_config.get("model_type") or "").lower()
    architectures = raw_config.get("architectures") or []
    raw_arch = str(architectures[0]) if isinstance(architectures, list) and architectures else ""

    is_mamba2 = (
        "mamba2" in raw_model_type
        or "mamba2" in raw_arch.lower()
        or "mamba2" in ssm_layer
        or "mamba2" in repo_id.lower()
        or any(k in raw_config for k in ("num_heads", "n_heads", "head_dim", "headdim", "n_groups", "ngroups"))
        or any(k in ssm_cfg for k in ("num_heads", "n_heads", "head_dim", "headdim", "n_groups", "ngroups"))
    )
    model_type = raw_model_type or ("mamba2" if is_mamba2 else "mamba")
    arch_name = raw_arch or ("Mamba2ForCausalLM" if is_mamba2 else "MambaForCausalLM")

    hidden_size = int(_pick_mamba(raw_config, ssm_cfg, "hidden_size", "d_model", "model_dim", default=2048)[0] or 2048)
    num_layers = int(_pick_mamba(raw_config, ssm_cfg, "num_hidden_layers", "n_layer", "num_layers", "n_layers", default=24)[0] or 24)
    vocab_raw = int(_pick_mamba(raw_config, ssm_cfg, "vocab_size", "padded_vocab_size", default=50288)[0] or 50288)
    pad_mult = int(raw_config.get("pad_vocab_size_multiple") or 0)
    if pad_mult > 1 and vocab_raw % pad_mult != 0:
        vocab_size = ((vocab_raw + pad_mult - 1) // pad_mult) * pad_mult
    else:
        vocab_size = vocab_raw
    expand = int(_pick_mamba(raw_config, ssm_cfg, "expand", "expand_factor", default=2)[0] or 2)
    raw_inner = _pick_mamba(raw_config, ssm_cfg, "intermediate_size", "d_inner", default=None)[0]
    d_inner = int(raw_inner) if isinstance(raw_inner, (int, float)) and int(raw_inner) > 0 else (hidden_size * expand)
    d_state = int(_pick_mamba(raw_config, ssm_cfg, "state_size", "d_state", "ssm_state_size", default=128 if is_mamba2 else 16)[0] or (128 if is_mamba2 else 16))
    d_conv = int(_pick_mamba(raw_config, ssm_cfg, "conv_kernel", "d_conv", "conv_kernel_size", default=4)[0] or 4)
    n_groups = max(1, int(_pick_mamba(raw_config, ssm_cfg, "n_groups", "ngroups", "mamba_n_groups", default=1)[0] or 1))
    head_dim = max(1, int(_pick_mamba(raw_config, ssm_cfg, "head_dim", "headdim", "mamba_head_dim", default=64)[0] or 64)) if is_mamba2 else 1
    if is_mamba2:
        raw_n_heads = _pick_mamba(raw_config, ssm_cfg, "num_heads", "n_heads", "mamba_num_heads", default=None)[0]
        n_heads = int(raw_n_heads) if isinstance(raw_n_heads, (int, float)) and int(raw_n_heads) > 0 else max(1, d_inner // head_dim)
        d_inner = n_heads * head_dim
    else:
        n_heads = d_inner
    chunk_size = int(_pick_mamba(raw_config, ssm_cfg, "chunk_size", default=256)[0] or 256)
    norm_eps = float(_pick_mamba(raw_config, ssm_cfg, "layer_norm_epsilon", "rms_norm_eps", "norm_epsilon", default=1e-5)[0] or 1e-5)
    tie_raw, _ = _pick_mamba(raw_config, ssm_cfg, "tie_word_embeddings", "tie_embeddings", default=True)
    tie_embeddings = bool(tie_raw)

    trace.append({
        "step": "Config",
        "title": f"Read config.json ({'Mamba-2 SSD' if is_mamba2 else 'Mamba SSM'})",
        "detail": f"Detected `{arch_name}` (`{model_type}`) with {num_layers} SSM layers, hidden {hidden_size:,}, d_inner {d_inner:,}, state size {d_state}.",
        "fields": {
            "model_type": model_type,
            "layers": num_layers,
            "hidden_size": hidden_size,
            "d_inner": d_inner,
            "state_size": d_state,
            "conv_kernel": d_conv,
            **({"n_heads": n_heads, "head_dim": head_dim, "n_groups": n_groups} if is_mamba2 else {}),
            "vocab_size": vocab_size,
        },
    })
    motifs = [
        "State Space Duality (SSD)" if is_mamba2 else "Selective State Space (S6)",
        f"Causal Conv1D (k={d_conv})",
        f"State size N={d_state}",
        "O(T) recurrence (no KV cache)",
    ]
    trace.append({
        "step": "Architecture",
        "title": "Inferred SSM architecture",
        "detail": " · ".join(motifs),
        "fields": {"motifs": motifs},
    })

    b = SkeletonBuilder(seq_len=seq_len)
    T = b.T
    tok_weight = b.param("backbone.embeddings.weight", [vocab_size, hidden_size])
    tokens = b.add_tensor("input.tokens", [T], "input", "Token ids")
    embed = b.add_tensor("embed.output", [T, hidden_size], "activation", "Token embedding")
    b.node("embed.lookup", "embedding_lookup", "Token embedding", [tokens], embed, "embedding", -1, {
        "weight": tok_weight, "vocab_size": vocab_size, "embedding_dim": hidden_size,
    })

    prefix = "L0"
    normed = b.norm(f"{prefix}.norm", "rmsnorm", "Pre-SSM RMSNorm", embed, hidden_size,
                    "backbone.layers.0.norm.weight", "ssm", 0, f"{prefix}.norm_out", epsilon=norm_eps)

    if is_mamba2:
        conv_dim = d_inner + 2 * n_groups * d_state
        in_proj_dim = d_inner + conv_dim + n_heads
        zxbcdt = b.linear(f"{prefix}.in_proj", "SSM in projection", normed, in_proj_dim, hidden_size,
                          "backbone.layers.0.mixer.in_proj.weight", "ssm", 0, f"{prefix}.zxbcdt")
        z = b.add_tensor(f"{prefix}.z", [T, d_inner], "activation", "Gate Z")
        b.node(f"{prefix}.z_slice", "slice", "Z gate slice", [zxbcdt], z, "ssm", 0, {"start": 0, "stop": d_inner})
        xbc = b.add_tensor(f"{prefix}.xbc", [T, conv_dim], "activation", "X, B, C stream")
        b.node(f"{prefix}.xbc_slice", "slice", "X/B/C slice", [zxbcdt], xbc, "ssm", 0,
               {"start": d_inner, "stop": d_inner + conv_dim})
        dt = b.add_tensor(f"{prefix}.dt", [T, n_heads], "activation", "Step size Δt")
        b.node(f"{prefix}.dt_slice", "slice", "Δt slice", [zxbcdt], dt, "ssm", 0,
               {"start": d_inner + conv_dim, "stop": in_proj_dim})

        conv_w = b.param("backbone.layers.0.mixer.conv1d.weight", [conv_dim, 1, d_conv])
        xbc_conv = b.add_tensor(f"{prefix}.xbc_conv", [T, conv_dim], "activation", "Causal Conv1D")
        b.node(f"{prefix}.conv1d", "conv1d", "Causal Conv1D", [xbc], xbc_conv, "ssm", 0, {
            "weight": conv_w, "kernel_size": d_conv, "groups": conv_dim, "stride": 1, "padding": d_conv - 1, "causal": True,
        })
        xbc_act = b.add_tensor(f"{prefix}.xbc_silu", [T, conv_dim], "activation", "SiLU(Conv1D)")
        b.node(f"{prefix}.conv_silu", "silu", "SiLU", [xbc_conv], xbc_act, "ssm", 0, {})

        x_ssm = b.add_tensor(f"{prefix}.x", [T, d_inner], "activation", "SSM input X")
        b.node(f"{prefix}.x_slice", "slice", "X slice", [xbc_act], x_ssm, "ssm", 0, {"start": 0, "stop": d_inner})
        b_ssm = b.add_tensor(f"{prefix}.b", [T, n_groups * d_state], "activation", "SSM B")
        b.node(f"{prefix}.b_slice", "slice", "B slice", [xbc_act], b_ssm, "ssm", 0,
               {"start": d_inner, "stop": d_inner + n_groups * d_state})
        c_ssm = b.add_tensor(f"{prefix}.c", [T, n_groups * d_state], "activation", "SSM C")
        b.node(f"{prefix}.c_slice", "slice", "C slice", [xbc_act], c_ssm, "ssm", 0,
               {"start": d_inner + n_groups * d_state, "stop": conv_dim})

        a_log = b.param("backbone.layers.0.mixer.A_log", [n_heads])
        y_ssm = b.add_tensor(f"{prefix}.ssm_y", [T, d_inner], "activation", "SSD scan output Y")
        b.node(f"{prefix}.ssm_scan", "ssm_scan", "SSD selective scan", [x_ssm, b_ssm, c_ssm, dt], y_ssm, "ssm", 0, {
            "weight": a_log, "n_heads": n_heads, "head_dim": head_dim, "d_state": d_state,
            "n_groups": n_groups, "chunk_size": chunk_size,
        })
        z_act = b.add_tensor(f"{prefix}.z_silu", [T, d_inner], "activation", "SiLU(Z)")
        b.node(f"{prefix}.z_silu_op", "silu", "Gate SiLU", [z], z_act, "ssm", 0, {})
        gated = b.add_tensor(f"{prefix}.gated", [T, d_inner], "activation", "Y × SiLU(Z)")
        b.node(f"{prefix}.gate_mul", "multiply", "Gated Y × Z", [y_ssm, z_act], gated, "ssm", 0, {})
        normed_y = b.norm(f"{prefix}.gated_norm", "rmsnorm", "Gated RMSNorm", gated, d_inner,
                          "backbone.layers.0.mixer.norm.weight", "ssm", 0, f"{prefix}.gated_norm_out", epsilon=norm_eps)
    else:
        # Mamba-1 / Falcon-Mamba selective SSM
        dt_rank = int(_pick(raw_config, "time_step_rank", default=max(1, hidden_size // 16))[0] or max(1, hidden_size // 16))
        xz = b.linear(f"{prefix}.in_proj", "SSM in projection", normed, d_inner * 2, hidden_size,
                      "backbone.layers.0.mixer.in_proj.weight", "ssm", 0, f"{prefix}.xz")
        x_raw = b.add_tensor(f"{prefix}.x_raw", [T, d_inner], "activation", "SSM branch X")
        b.node(f"{prefix}.x_slice", "slice", "X slice", [xz], x_raw, "ssm", 0, {"start": 0, "stop": d_inner})
        z = b.add_tensor(f"{prefix}.z", [T, d_inner], "activation", "Gate Z")
        b.node(f"{prefix}.z_slice", "slice", "Z gate slice", [xz], z, "ssm", 0, {"start": d_inner, "stop": d_inner * 2})

        conv_w = b.param("backbone.layers.0.mixer.conv1d.weight", [d_inner, 1, d_conv])
        x_conv = b.add_tensor(f"{prefix}.x_conv", [T, d_inner], "activation", "Causal Conv1D")
        b.node(f"{prefix}.conv1d", "conv1d", "Causal Conv1D", [x_raw], x_conv, "ssm", 0, {
            "weight": conv_w, "kernel_size": d_conv, "groups": d_inner, "stride": 1, "padding": d_conv - 1, "causal": True,
        })
        x_act = b.add_tensor(f"{prefix}.x_silu", [T, d_inner], "activation", "SiLU(Conv1D)")
        b.node(f"{prefix}.conv_silu", "silu", "SiLU", [x_conv], x_act, "ssm", 0, {})

        x_proj_dim = dt_rank + 2 * d_state
        x_dbl = b.linear(f"{prefix}.x_proj", "Δt/B/C projection", x_act, x_proj_dim, d_inner,
                         "backbone.layers.0.mixer.x_proj.weight", "ssm", 0, f"{prefix}.x_dbl")
        dt_r = b.add_tensor(f"{prefix}.dt_r", [T, dt_rank], "activation", "Low-rank Δt")
        b.node(f"{prefix}.dt_slice", "slice", "Δt slice", [x_dbl], dt_r, "ssm", 0, {"start": 0, "stop": dt_rank})
        b_ssm = b.add_tensor(f"{prefix}.b", [T, d_state], "activation", "SSM B")
        b.node(f"{prefix}.b_slice", "slice", "B slice", [x_dbl], b_ssm, "ssm", 0,
               {"start": dt_rank, "stop": dt_rank + d_state})
        c_ssm = b.add_tensor(f"{prefix}.c", [T, d_state], "activation", "SSM C")
        b.node(f"{prefix}.c_slice", "slice", "C slice", [x_dbl], c_ssm, "ssm", 0,
               {"start": dt_rank + d_state, "stop": x_proj_dim})
        dt = b.linear(f"{prefix}.dt_proj", "Δt up-projection", dt_r, d_inner, dt_rank,
                      "backbone.layers.0.mixer.dt_proj.weight", "ssm", 0, f"{prefix}.dt")

        a_log = b.param("backbone.layers.0.mixer.A_log", [d_inner, d_state])
        y_ssm = b.add_tensor(f"{prefix}.ssm_y", [T, d_inner], "activation", "Selective scan Y")
        b.node(f"{prefix}.ssm_scan", "ssm_scan", "Selective SSM scan", [x_act, b_ssm, c_ssm, dt], y_ssm, "ssm", 0, {
            "weight": a_log, "n_heads": d_inner, "head_dim": 1, "d_state": d_state, "n_groups": 1,
        })
        z_act = b.add_tensor(f"{prefix}.z_silu", [T, d_inner], "activation", "SiLU(Z)")
        b.node(f"{prefix}.z_silu_op", "silu", "Gate SiLU", [z], z_act, "ssm", 0, {})
        normed_y = b.add_tensor(f"{prefix}.gated", [T, d_inner], "activation", "Y × SiLU(Z)")
        b.node(f"{prefix}.gate_mul", "multiply", "Gated Y × Z", [y_ssm, z_act], normed_y, "ssm", 0, {})

    ssm_out = b.linear(f"{prefix}.out_proj", "SSM out projection", normed_y, hidden_size, d_inner,
                       "backbone.layers.0.mixer.out_proj.weight", "ssm", 0, f"{prefix}.out")
    res_out = b.add_tensor(f"{prefix}.residual", [T, hidden_size], "activation", "SSM block residual")
    b.node(f"{prefix}.residual_add", "residual_add", "SSM residual", [embed, ssm_out], res_out, "ssm", 0, {})

    final_norm = b.norm("final.norm", "rmsnorm", "Final RMSNorm", res_out, hidden_size,
                        "backbone.norm_f.weight", "output", -1, "final.norm_out", epsilon=norm_eps)
    lm_w = "backbone.embeddings.weight" if tie_embeddings else "lm_head.weight"
    b.linear("final.lm_head", "LM head", final_norm, vocab_size, hidden_size,
             lm_w, "output", -1, "final.logits", extra_attrs={"tied": tie_embeddings})

    schedule = [{"layer": i, "attention": "ssm", "kv": "none", "engram": False} for i in range(num_layers)]
    variants = [{"layer": 0, "label": "Mamba-2 SSM" if is_mamba2 else "Mamba SSM"}]
    mamba_card_lines = [
        f"{num_layers} SSM layers · hidden {hidden_size:,} · expand {expand}× ({d_inner:,})",
        (
            f"{n_heads} SSD heads × {head_dim} dim · state size N = {d_state}"
            if is_mamba2
            else f"Selective S6 · state size N = {d_state} · conv k = {d_conv}"
        ),
        f"Causal Conv1D (k={d_conv}) → {'SSD scan → Gated RMSNorm' if is_mamba2 else 'Selective scan → Gate × Z'}",
        f"O(T) sequence scaling · vocab {vocab_size:,} · no KV cache",
    ]
    skeleton = {
        "schema_version": "0.1.0",
        "format": "llm-dataflow-skeleton",
        "mode": "structure",
        "model": {
            "id": re.sub(r"[^a-zA-Z0-9._-]+", "-", repo_id.lower()),
            "name": repo_id.split("/")[-1],
            "architecture": arch_name,
            "config": {
                "model_type": model_type,
                "hidden_size": hidden_size,
                "num_hidden_layers": num_layers,
                "state_size": d_state,
                "expand": expand,
                "conv_kernel": d_conv,
                "chunk_size": chunk_size,
                "vocab_size": vocab_size,
                **({"num_heads": n_heads, "head_dim": head_dim, "n_groups": n_groups} if is_mamba2 else {}),
            },
            "layer_mode": "representative",
            "layer_labels": {"0": variants[0]["label"]},
            "layer_schedule": schedule,
            "layer_details": {"0": {"attention": "ssm", "kv": "none", "engram": False}},
            "layer_map_title": f"{num_layers}-layer forward order",
            "layer_map_subtitle": (
                "Pure State Space Duality (SSD) · O(T) linear recurrence · no attention or KV cache"
                if is_mamba2
                else " · ".join(motifs[:3])
            ),
            "card_lines": mamba_card_lines,
            "precision": str(raw_config.get("torch_dtype") or "float32"),
            "batch_size": 1,
            "sequence_length": T,
            "source": {
                "huggingface_repo": repo_id,
                "huggingface_url": f"https://huggingface.co/{repo_id}",
                "revision": revision,
                "files_read": files_read or ["config.json"],
                "generated_by": "generate_from_hf.py",
            },
        },
        "input": {"prompt": "", "tokens": [0] * T, "positions": list(range(T)), "batch_size": 1, "sequence_length": T},
        "graph": {"nodes": b.nodes, "edges": b.edges},
        "tensors": b.tensors,
        "notes": {"mode": "structure-only", "desc": f"Generated Mamba SSM skeleton from `{repo_id}`.", "layer_count": num_layers},
    }
    auto_map_warning = _detect_auto_map_warning(raw_config, model_type, hf_weight_keys, hf_weight_shapes)
    return _finalize_result(skeleton, trace, variants, b, True, hf_weight_shapes, hf_weight_keys, auto_map_warning)


def _build_vit_skeleton(
    repo_id: str,
    raw_config: dict[str, Any],
    revision: str,
    trace: list[dict[str, Any]],
    hf_weight_shapes: dict[str, list[int]] | None,
    hf_weight_keys: list[str] | None,
    files_read: list[str] | None,
) -> dict[str, Any]:
    vcfg = raw_config["vision_config"] if isinstance(raw_config.get("vision_config"), dict) else raw_config
    model_type = str(raw_config.get("model_type") or vcfg.get("model_type") or "vit").lower()
    architectures = raw_config.get("architectures") or []
    arch_name = str(architectures[0]) if isinstance(architectures, list) and architectures else model_type

    b = SkeletonBuilder(seq_len=16)
    v_out, n_patches, vmeta = _attach_vision_encoder(
        b, vcfg, target_hidden=int(vcfg.get("hidden_size") or 768),
        section="encoder", layer=0, with_projector=False,
    )
    v_hidden = vmeta["vision_hidden_size"]
    v_layers = vmeta["vision_num_layers"]
    norm_op = "rmsnorm" if vcfg.get("rms_norm_eps") is not None else "layernorm"
    norm_eps = float(vcfg.get("rms_norm_eps") or vcfg.get("layer_norm_eps") or 1e-6)

    # Output head: final norm + 2D spatial pool + optional projection/classifier head
    final_norm = b.norm("final.norm", norm_op, "Final norm", v_out, v_hidden,
                        "vision_model.post_layernorm.weight", "output", -1, "final.norm_out", epsilon=norm_eps)
    pooled = b.add_tensor("final.pooled", [1, v_hidden], "activation", "Global pooled representation")
    b.node("final.pool2d", "pool2d", "Global 2D pool", [final_norm], pooled, "output", -1, {
        "kernel_size": 4, "stride": 4, "grid_h": 4, "grid_w": 4, "pool_type": "avg",
    })
    out_dim = int(
        _pick(raw_config, "num_labels", "projection_dim", default=_pick(vcfg, "projection_dim", default=v_hidden)[0])[0]
        or v_hidden
    )
    if isinstance(raw_config.get("id2label"), dict) and len(raw_config["id2label"]) > 0:
        out_dim = len(raw_config["id2label"])
    head_label = "Classifier head" if raw_config.get("id2label") or raw_config.get("num_labels") else "Vision head"
    b.linear("final.head", head_label, pooled, out_dim, v_hidden,
             "classifier.weight", "output", -1, "final.logits")

    trace.append({
        "step": "Config",
        "title": f"Read config.json (Vision Transformer `{model_type}`)",
        "detail": f"Detected `{arch_name}` with {v_layers} ViT layers, hidden {v_hidden:,}, patch size {vmeta['vision_patch_size']}.",
        "fields": {**vmeta, "output_dim": out_dim},
    })
    motifs = [f"Patch Embed ({vmeta['vision_patch_size']}×{vmeta['vision_patch_size']})", "Bidirectional ViT", "Global Pool + Head"]
    trace.append({"step": "Architecture", "title": "Inferred Vision Transformer", "detail": " · ".join(motifs), "fields": {"motifs": motifs}})

    schedule = [{"layer": i, "attention": "encoder", "kv": "none", "engram": False} for i in range(v_layers)]
    variants = [{"layer": 0, "label": "ViT encoder"}]
    skeleton = {
        "schema_version": "0.1.0",
        "format": "llm-dataflow-skeleton",
        "mode": "structure",
        "model": {
            "id": re.sub(r"[^a-zA-Z0-9._-]+", "-", repo_id.lower()),
            "name": repo_id.split("/")[-1],
            "architecture": arch_name,
            "config": {
                "model_type": model_type,
                "hidden_size": v_hidden,
                "num_hidden_layers": v_layers,
                "num_attention_heads": vmeta["vision_num_heads"],
                "intermediate_size": vmeta["vision_intermediate_size"],
                "patch_size": vmeta["vision_patch_size"],
                "output_dim": out_dim,
            },
            "layer_mode": "representative",
            "layer_labels": {"0": "ViT encoder"},
            "layer_schedule": schedule,
            "layer_details": {"0": {"attention": "encoder", "kv": "none", "engram": False}},
            "layer_map_title": f"{v_layers}-layer ViT encoder",
            "layer_map_subtitle": " · ".join(motifs),
            "card_lines": [
                f"{v_layers} ViT layers · hidden {v_hidden:,} · {vmeta['vision_num_heads']} heads",
                f"Patch size {vmeta['vision_patch_size']}×{vmeta['vision_patch_size']} · MLP {vmeta['vision_intermediate_size']:,}",
                f"Bidirectional self-attention · Global pool → head ({out_dim:,})",
            ],
            "precision": str(raw_config.get("torch_dtype") or "float32"),
            "batch_size": 1,
            "sequence_length": n_patches,
            "source": {
                "huggingface_repo": repo_id,
                "huggingface_url": f"https://huggingface.co/{repo_id}",
                "revision": revision,
                "files_read": files_read or ["config.json"],
                "generated_by": "generate_from_hf.py",
            },
        },
        "input": {"prompt": "", "tokens": [], "positions": list(range(n_patches)), "batch_size": 1, "sequence_length": n_patches},
        "graph": {"nodes": b.nodes, "edges": b.edges},
        "tensors": b.tensors,
        "notes": {"mode": "structure-only", "desc": f"Generated Vision Transformer skeleton from `{repo_id}`.", "layer_count": v_layers},
    }
    auto_map_warning = _detect_auto_map_warning(raw_config, model_type, hf_weight_keys, hf_weight_shapes)
    return _finalize_result(skeleton, trace, variants, b, True, hf_weight_shapes, hf_weight_keys, auto_map_warning)


def _build_encoder_only_skeleton(
    repo_id: str,
    raw_config: dict[str, Any],
    revision: str,
    seq_len: int,
    trace: list[dict[str, Any]],
    hf_weight_shapes: dict[str, list[int]] | None,
    hf_weight_keys: list[str] | None,
    files_read: list[str] | None,
) -> dict[str, Any]:
    model_type = str(raw_config.get("model_type") or "bert").lower()
    architectures = raw_config.get("architectures") or []
    arch_name = str(architectures[0]) if isinstance(architectures, list) and architectures else model_type

    hidden_size = int(_pick(raw_config, "hidden_size", "dim", default=768)[0] or 768)
    num_layers = int(_pick(raw_config, "num_hidden_layers", "n_layers", default=12)[0] or 12)
    num_heads = int(_pick(raw_config, "num_attention_heads", "n_heads", default=12)[0] or 12)
    head_dim = max(1, hidden_size // num_heads)
    hidden_size = num_heads * head_dim
    intermediate_size = int(_pick(raw_config, "intermediate_size", "hidden_dim", default=hidden_size * 4)[0] or (hidden_size * 4))
    vocab_size = int(_pick(raw_config, "vocab_size", default=30522)[0] or 30522)
    raw_enc_max_pos, _ = _pick(raw_config, "max_position_embeddings", "n_positions")
    max_pos = int(raw_enc_max_pos or 512)
    norm_eps = float(_pick(raw_config, "layer_norm_eps", "layer_norm_epsilon", default=1e-12)[0] or 1e-12)
    act_op, act_label = _detect_activation(raw_config.get("hidden_act") or raw_config.get("activation") or "gelu")

    trace.append({
        "step": "Config",
        "title": f"Read config.json (Encoder-only `{model_type}`)",
        "detail": f"Detected `{arch_name}` with {num_layers} bidirectional encoder layers, hidden {hidden_size:,}, {num_heads} heads.",
        "fields": {
            "model_type": model_type, "layers": num_layers, "hidden_size": hidden_size,
            "num_heads": num_heads, "intermediate_size": intermediate_size, "vocab_size": vocab_size,
        },
    })
    motifs = [f"Bidirectional MHA ({num_heads} heads)", "Learned position embeddings", f"LayerNorm + {act_label} FFN", "MLM head"]
    trace.append({"step": "Architecture", "title": "Inferred Encoder-only Transformer", "detail": " · ".join(motifs), "fields": {"motifs": motifs}})

    b = SkeletonBuilder(seq_len=seq_len)
    T = b.T
    tok_w = b.param("embeddings.word_embeddings.weight", [vocab_size, hidden_size])
    tokens = b.add_tensor("input.tokens", [T], "input", "Token ids")
    tok_emb = b.add_tensor("embed.tokens", [T, hidden_size], "activation", "Token embedding")
    b.node("embed.lookup", "embedding_lookup", "Token embedding", [tokens], tok_emb, "embedding", -1, {
        "weight": tok_w, "vocab_size": vocab_size, "embedding_dim": hidden_size,
    })
    pos_w = b.param("embeddings.position_embeddings.weight", [max_pos, hidden_size])
    pos = b.add_tensor("input.positions", [T], "input", "Position ids")
    pos_emb = b.add_tensor("embed.position", [T, hidden_size], "activation", "Position embedding")
    b.node("embed.pos_lookup", "embedding_lookup", "Position embedding", [pos], pos_emb, "embedding", -1, {
        "weight": pos_w, "block_size": max_pos, "embedding_dim": hidden_size,
    })
    emb_sum = b.add_tensor("embed.sum", [T, hidden_size], "activation", "Token + Pos embedding")
    b.node("embed.add", "add", "Embedding add", [tok_emb, pos_emb], emb_sum, "embedding", -1, {})
    emb_norm = b.norm("embed.norm", "layernorm", "Embedding LayerNorm", emb_sum, hidden_size,
                      "embeddings.LayerNorm.weight", "embedding", -1, "embed.norm_out", epsilon=norm_eps)

    # Representative bidirectional encoder layer (section: "encoder", layer: 0)
    prefix = "L0"
    q = b.linear(f"{prefix}.q_proj", "Q projection", emb_norm, hidden_size, hidden_size,
                 "encoder.layer.0.attention.self.query.weight", "encoder", 0, f"{prefix}.q")
    k = b.linear(f"{prefix}.k_proj", "K projection", emb_norm, hidden_size, hidden_size,
                 "encoder.layer.0.attention.self.key.weight", "encoder", 0, f"{prefix}.k")
    v = b.linear(f"{prefix}.v_proj", "V projection", emb_norm, hidden_size, hidden_size,
                 "encoder.layer.0.attention.self.value.weight", "encoder", 0, f"{prefix}.v")
    qh = b.add_tensor(f"{prefix}.q_heads", [num_heads, T, head_dim], "activation", "Q heads")
    kh = b.add_tensor(f"{prefix}.k_heads", [num_heads, T, head_dim], "activation", "K heads")
    vh = b.add_tensor(f"{prefix}.v_heads", [num_heads, T, head_dim], "activation", "V heads")
    b.node(f"{prefix}.q_reshape", "reshape_heads", "Q heads", [q], qh, "encoder", 0, {"heads": num_heads, "head_dim": head_dim})
    b.node(f"{prefix}.k_reshape", "reshape_heads", "K heads", [k], kh, "encoder", 0, {"heads": num_heads, "head_dim": head_dim})
    b.node(f"{prefix}.v_reshape", "reshape_heads", "V heads", [v], vh, "encoder", 0, {"heads": num_heads, "head_dim": head_dim})

    scores = b.add_tensor(f"{prefix}.scores", [num_heads, T, T], "activation", "Bidirectional QK scores")
    b.node(f"{prefix}.qk_dot", "qk_dot", "QKᵀ", [qh, kh], scores, "encoder", 0, {"heads": num_heads, "head_dim": head_dim})
    scaled = b.add_tensor(f"{prefix}.scores_scaled", [num_heads, T, T], "activation", "Scaled scores")
    b.node(f"{prefix}.scale", "scale", "Scale 1/√d", [scores], scaled, "encoder", 0,
           {"factor": 1.0 / (head_dim ** 0.5), "heads": num_heads, "head_dim": head_dim})
    probs = b.add_tensor(f"{prefix}.probs", [num_heads, T, T], "activation", "Attention probabilities")
    b.node(f"{prefix}.softmax", "softmax", "Attention softmax", [scaled], probs, "encoder", 0, {"axis": -1, "heads": num_heads})
    weighted = b.add_tensor(f"{prefix}.weighted", [num_heads, T, head_dim], "activation", "Weighted values")
    b.node(f"{prefix}.weighted_values", "weighted_values", "A · V", [probs, vh], weighted, "encoder", 0,
           {"heads": num_heads, "head_dim": head_dim})
    concat = b.add_tensor(f"{prefix}.concat", [T, hidden_size], "activation", "Concatenated heads")
    b.node(f"{prefix}.concat_heads", "concat_heads", "Concat heads", [weighted], concat, "encoder", 0,
           {"heads": num_heads, "head_dim": head_dim})
    attn_out = b.linear(f"{prefix}.o_proj", "Attn output", concat, hidden_size, hidden_size,
                        "encoder.layer.0.attention.output.dense.weight", "encoder", 0, f"{prefix}.attn_out")
    attn_res = b.add_tensor(f"{prefix}.attn_residual", [T, hidden_size], "activation", "Attention residual")
    b.node(f"{prefix}.attn_residual_add", "residual_add", "Attn residual", [emb_norm, attn_out], attn_res, "encoder", 0, {})
    attn_ln = b.norm(f"{prefix}.attn_norm", "layernorm", "Post-attn LayerNorm", attn_res, hidden_size,
                     "encoder.layer.0.attention.output.LayerNorm.weight", "encoder", 0, f"{prefix}.attn_ln", epsilon=norm_eps)

    fc_in = b.linear(f"{prefix}.fc_in", "MLP up", attn_ln, intermediate_size, hidden_size,
                     "encoder.layer.0.intermediate.dense.weight", "mlp", 0, f"{prefix}.fc_in")
    act_t = b.add_tensor(f"{prefix}.act", [T, intermediate_size], "activation", act_label)
    b.node(f"{prefix}.act_op", act_op, act_label, [fc_in], act_t, "mlp", 0, {})
    fc_out = b.linear(f"{prefix}.fc_out", "MLP down", act_t, hidden_size, intermediate_size,
                      "encoder.layer.0.output.dense.weight", "mlp", 0, f"{prefix}.fc_out")
    ffn_res = b.add_tensor(f"{prefix}.ffn_residual", [T, hidden_size], "activation", "FFN residual")
    b.node(f"{prefix}.ffn_residual_add", "residual_add", "FFN residual", [attn_ln, fc_out], ffn_res, "mlp", 0, {})
    block_out = b.norm(f"{prefix}.ffn_norm", "layernorm", "Post-FFN LayerNorm", ffn_res, hidden_size,
                       "encoder.layer.0.output.LayerNorm.weight", "mlp", 0, f"{prefix}.block_out", epsilon=norm_eps)

    # Masked LM head
    mlm_norm = b.norm("final.norm", "layernorm", "MLM LayerNorm", block_out, hidden_size,
                      "cls.predictions.transform.LayerNorm.weight", "output", -1, "final.norm_out", epsilon=norm_eps)
    b.linear("final.lm_head", "MLM head", mlm_norm, vocab_size, hidden_size,
             "cls.predictions.decoder.weight", "output", -1, "final.logits")

    schedule = [{"layer": i, "attention": "encoder", "kv": "none", "engram": False} for i in range(num_layers)]
    variants = [{"layer": 0, "label": "Encoder block"}]
    skeleton = {
        "schema_version": "0.1.0",
        "format": "llm-dataflow-skeleton",
        "mode": "structure",
        "model": {
            "id": re.sub(r"[^a-zA-Z0-9._-]+", "-", repo_id.lower()),
            "name": repo_id.split("/")[-1],
            "architecture": arch_name,
            "config": {
                "model_type": model_type,
                "hidden_size": hidden_size,
                "num_hidden_layers": num_layers,
                "num_attention_heads": num_heads,
                "intermediate_size": intermediate_size,
                "vocab_size": vocab_size,
                **({"max_position_embeddings": int(raw_enc_max_pos)} if raw_enc_max_pos else {}),
            },
            "layer_mode": "representative",
            "layer_labels": {"0": "Encoder block"},
            "layer_schedule": schedule,
            "layer_details": {"0": {"attention": "encoder", "kv": "none", "engram": False}},
            "layer_map_title": f"{num_layers}-layer bidirectional encoder",
            "layer_map_subtitle": " · ".join(motifs[:3]),
            "card_lines": [
                f"{num_layers} bidirectional encoder layers · {num_heads} heads",
                f"hidden {hidden_size:,} · FFN {intermediate_size:,} ({act_label})",
                f"LayerNorm · max pos {max_pos:,} · vocab {vocab_size:,}",
            ],
            "precision": str(raw_config.get("torch_dtype") or "float32"),
            "batch_size": 1,
            "sequence_length": T,
            "source": {
                "huggingface_repo": repo_id,
                "huggingface_url": f"https://huggingface.co/{repo_id}",
                "revision": revision,
                "files_read": files_read or ["config.json"],
                "generated_by": "generate_from_hf.py",
            },
        },
        "input": {"prompt": "", "tokens": [0] * T, "positions": list(range(T)), "batch_size": 1, "sequence_length": T},
        "graph": {"nodes": b.nodes, "edges": b.edges},
        "tensors": b.tensors,
        "notes": {"mode": "structure-only", "desc": f"Generated encoder-only skeleton from `{repo_id}`.", "layer_count": num_layers},
    }
    auto_map_warning = _detect_auto_map_warning(raw_config, model_type, hf_weight_keys, hf_weight_shapes)
    return _finalize_result(skeleton, trace, variants, b, True, hf_weight_shapes, hf_weight_keys, auto_map_warning)


def _build_encoder_decoder_skeleton(
    repo_id: str,
    raw_config: dict[str, Any],
    revision: str,
    seq_len: int,
    trace: list[dict[str, Any]],
    hf_weight_shapes: dict[str, list[int]] | None,
    hf_weight_keys: list[str] | None,
    files_read: list[str] | None,
) -> dict[str, Any]:
    model_type = str(raw_config.get("model_type") or "t5").lower()
    architectures = raw_config.get("architectures") or []
    arch_name = str(architectures[0]) if isinstance(architectures, list) and architectures else model_type
    is_whisper = "whisper" in model_type or "whisper" in arch_name.lower()
    is_t5 = "t5" in model_type

    hidden_size = int(_pick(raw_config, "d_model", "hidden_size", default=768)[0] or 768)
    enc_layers = int(_pick(raw_config, "encoder_layers", "num_layers", "num_hidden_layers", default=6)[0] or 6)
    dec_layers = int(_pick(raw_config, "decoder_layers", "num_decoder_layers", "num_layers", default=enc_layers)[0] or enc_layers)
    total_layers = enc_layers + dec_layers
    enc_heads = int(_pick(raw_config, "encoder_attention_heads", "num_heads", "num_attention_heads", default=12)[0] or 12)
    dec_heads = int(_pick(raw_config, "decoder_attention_heads", "num_heads", "num_attention_heads", default=enc_heads)[0] or enc_heads)
    enc_head_dim = int(_pick(raw_config, "d_kv", default=max(1, hidden_size // enc_heads))[0] or max(1, hidden_size // enc_heads))
    dec_head_dim = int(_pick(raw_config, "d_kv", default=max(1, hidden_size // dec_heads))[0] or max(1, hidden_size // dec_heads))
    enc_q_dim = enc_heads * enc_head_dim
    dec_q_dim = dec_heads * dec_head_dim
    ffn_dim = int(_pick(raw_config, "encoder_ffn_dim", "d_ff", "intermediate_size", default=hidden_size * 4)[0] or (hidden_size * 4))
    vocab_size = int(_pick(raw_config, "vocab_size", default=51865 if is_whisper else 32128)[0] or 32128)
    norm_op = "rmsnorm" if is_t5 else "layernorm"
    norm_eps = float(_pick(raw_config, "layer_norm_epsilon", "rms_norm_eps", default=1e-6 if is_t5 else 1e-5)[0] or 1e-5)
    act_op, act_label = _detect_activation(raw_config.get("activation_function") or raw_config.get("dense_act_fn") or ("gelu" if is_whisper else "relu"))
    gated_mlp = _detect_gated_mlp(model_type, raw_config, act_op)
    mel_bins = int(_pick(raw_config, "num_mel_bins", default=80)[0] or 80)

    trace.append({
        "step": "Config",
        "title": f"Read config.json ({'Whisper Audio Enc-Dec' if is_whisper else 'Encoder-Decoder'} `{model_type}`)",
        "detail": f"Detected `{arch_name}` with {enc_layers} encoder + {dec_layers} decoder layers, d_model {hidden_size:,}, vocab {vocab_size:,}.",
        "fields": {
            "model_type": model_type,
            "encoder_layers": enc_layers,
            "decoder_layers": dec_layers,
            "d_model": hidden_size,
            "encoder_heads": enc_heads,
            "decoder_heads": dec_heads,
            "ffn_dim": ffn_dim,
            "vocab_size": vocab_size,
            **({"num_mel_bins": mel_bins} if is_whisper else {}),
        },
    })
    motifs = (
        [f"Mel Conv1D frontend ({mel_bins} bins)", f"{enc_layers} Audio Encoder", f"{dec_layers} Cross-Attn Decoder"]
        if is_whisper
        else [f"{enc_layers} Bidirectional Encoder", f"{dec_layers} Cross-Attn Decoder", f"{'RMSNorm' if is_t5 else 'LayerNorm'} + {act_label}"]
    )
    trace.append({"step": "Architecture", "title": "Inferred Encoder-Decoder", "detail": " · ".join(motifs), "fields": {"motifs": motifs}})

    b = SkeletonBuilder(seq_len=seq_len)
    T = b.T
    T_enc = T

    # Encoder input frontend
    if is_whisper:
        mel = b.add_tensor("input.mel", [T * 2, mel_bins], "input", "Log-Mel spectrogram")
        c1_w = b.param("model.encoder.conv1.weight", [hidden_size, mel_bins, 3])
        c1 = b.add_tensor("audio.conv1_out", [T * 2, hidden_size], "activation", "Mel Conv1D 1")
        b.node("audio.conv1", "conv1d", "Mel Conv1D 1", [mel], c1, "audio", -1, {
            "weight": c1_w, "kernel_size": 3, "stride": 1, "padding": 1,
        })
        c1_act = b.add_tensor("audio.conv1_gelu", [T * 2, hidden_size], "activation", "GELU")
        b.node("audio.conv1_gelu_op", "gelu", "GELU", [c1], c1_act, "audio", -1, {})
        c2_w = b.param("model.encoder.conv2.weight", [hidden_size, hidden_size, 3])
        c2 = b.add_tensor("audio.conv2_out", [T_enc, hidden_size], "activation", "Mel Conv1D 2 (stride 2)")
        b.node("audio.conv2", "conv1d", "Mel Conv1D 2", [c1_act], c2, "audio", -1, {
            "weight": c2_w, "kernel_size": 3, "stride": 2, "padding": 1,
        })
        enc_in = b.add_tensor("audio.conv2_gelu", [T_enc, hidden_size], "activation", "Audio encoder input")
        b.node("audio.conv2_gelu_op", "gelu", "GELU", [c2], enc_in, "audio", -1, {})
    else:
        enc_tok_w = b.param("shared.weight", [vocab_size, hidden_size])
        src_tokens = b.add_tensor("input.encoder_tokens", [T_enc], "input", "Source token ids")
        enc_in = b.add_tensor("embed.encoder", [T_enc, hidden_size], "activation", "Encoder embedding")
        b.node("embed.enc_lookup", "embedding_lookup", "Source embedding", [src_tokens], enc_in, "embedding", -1, {
            "weight": enc_tok_w, "vocab_size": vocab_size, "embedding_dim": hidden_size,
        })

    # Representative Encoder layer (section: "encoder", layer: 0)
    ep = "L0"
    e_norm1 = b.norm(f"{ep}.pre_attn_norm", norm_op, "Enc pre-attn norm", enc_in, hidden_size,
                     "model.encoder.layers.0.self_attn_layer_norm.weight", "encoder", 0, f"{ep}.pre_attn", epsilon=norm_eps)
    eq = b.linear(f"{ep}.q_proj", "Enc Q proj", e_norm1, enc_q_dim, hidden_size,
                  "model.encoder.layers.0.self_attn.q_proj.weight", "encoder", 0, f"{ep}.q")
    ek = b.linear(f"{ep}.k_proj", "Enc K proj", e_norm1, enc_q_dim, hidden_size,
                  "model.encoder.layers.0.self_attn.k_proj.weight", "encoder", 0, f"{ep}.k")
    ev = b.linear(f"{ep}.v_proj", "Enc V proj", e_norm1, enc_q_dim, hidden_size,
                  "model.encoder.layers.0.self_attn.v_proj.weight", "encoder", 0, f"{ep}.v")
    eqh = b.add_tensor(f"{ep}.q_heads", [enc_heads, T_enc, enc_head_dim], "activation", "Enc Q heads")
    ekh = b.add_tensor(f"{ep}.k_heads", [enc_heads, T_enc, enc_head_dim], "activation", "Enc K heads")
    evh = b.add_tensor(f"{ep}.v_heads", [enc_heads, T_enc, enc_head_dim], "activation", "Enc V heads")
    b.node(f"{ep}.q_reshape", "reshape_heads", "Enc Q heads", [eq], eqh, "encoder", 0, {"heads": enc_heads, "head_dim": enc_head_dim})
    b.node(f"{ep}.k_reshape", "reshape_heads", "Enc K heads", [ek], ekh, "encoder", 0, {"heads": enc_heads, "head_dim": enc_head_dim})
    b.node(f"{ep}.v_reshape", "reshape_heads", "Enc V heads", [ev], evh, "encoder", 0, {"heads": enc_heads, "head_dim": enc_head_dim})
    es = b.add_tensor(f"{ep}.scores", [enc_heads, T_enc, T_enc], "activation", "Enc QK scores")
    b.node(f"{ep}.qk_dot", "qk_dot", "Enc QKᵀ", [eqh, ekh], es, "encoder", 0, {"heads": enc_heads, "head_dim": enc_head_dim})
    esc = b.add_tensor(f"{ep}.scaled", [enc_heads, T_enc, T_enc], "activation", "Enc scaled")
    b.node(f"{ep}.scale", "scale", "Scale 1/√d", [es], esc, "encoder", 0, {"factor": 1.0 / (enc_head_dim ** 0.5)})
    epr = b.add_tensor(f"{ep}.probs", [enc_heads, T_enc, T_enc], "activation", "Enc probs")
    b.node(f"{ep}.softmax", "softmax", "Enc softmax", [esc], epr, "encoder", 0, {"axis": -1})
    ewv = b.add_tensor(f"{ep}.weighted", [enc_heads, T_enc, enc_head_dim], "activation", "Enc weighted V")
    b.node(f"{ep}.weighted_values", "weighted_values", "Enc A · V", [epr, evh], ewv, "encoder", 0, {})
    ec = b.add_tensor(f"{ep}.concat", [T_enc, enc_q_dim], "activation", "Enc concat heads")
    b.node(f"{ep}.concat_heads", "concat_heads", "Concat heads", [ewv], ec, "encoder", 0, {"heads": enc_heads, "head_dim": enc_head_dim})
    eo = b.linear(f"{ep}.o_proj", "Enc attn output", ec, hidden_size, enc_q_dim,
                  "model.encoder.layers.0.self_attn.out_proj.weight", "encoder", 0, f"{ep}.attn_out")
    ea_res = b.add_tensor(f"{ep}.attn_res", [T_enc, hidden_size], "activation", "Enc attn residual")
    b.node(f"{ep}.attn_residual_add", "residual_add", "Enc attn residual", [enc_in, eo], ea_res, "encoder", 0, {})

    e_norm2 = b.norm(f"{ep}.pre_ffn_norm", norm_op, "Enc pre-FFN norm", ea_res, hidden_size,
                     "model.encoder.layers.0.final_layer_norm.weight", "encoder", 0, f"{ep}.pre_ffn", epsilon=norm_eps)
    e_up = b.linear(f"{ep}.fc_in", "Enc FFN up", e_norm2, ffn_dim, hidden_size,
                    "model.encoder.layers.0.fc1.weight", "encoder", 0, f"{ep}.fc_in")
    e_act = b.add_tensor(f"{ep}.act", [T_enc, ffn_dim], "activation", act_label)
    b.node(f"{ep}.act_op", act_op, act_label, [e_up], e_act, "encoder", 0, {})
    e_down = b.linear(f"{ep}.fc_out", "Enc FFN down", e_act, hidden_size, ffn_dim,
                      "model.encoder.layers.0.fc2.weight", "encoder", 0, f"{ep}.fc_out")
    e_res = b.add_tensor(f"{ep}.ffn_res", [T_enc, hidden_size], "activation", "Encoder hidden states")
    b.node(f"{ep}.ffn_residual_add", "residual_add", "Enc FFN residual", [ea_res, e_down], e_res, "encoder", 0, {})
    enc_out = b.norm(f"{ep}.final_norm", norm_op, "Encoder final norm", e_res, hidden_size,
                     "model.encoder.layer_norm.weight", "encoder", 0, f"{ep}.enc_out", epsilon=norm_eps)

    # Decoder token embedding
    dec_tok_w = b.param("model.decoder.embed_tokens.weight" if is_whisper else "shared.weight", [vocab_size, hidden_size])
    dec_tokens = b.add_tensor("input.decoder_tokens", [T], "input", "Decoder token ids")
    dec_in = b.add_tensor("embed.decoder", [T, hidden_size], "activation", "Decoder token embedding")
    b.node("embed.dec_lookup", "embedding_lookup", "Decoder embedding", [dec_tokens], dec_in, "embedding", -1, {
        "weight": dec_tok_w, "vocab_size": vocab_size, "embedding_dim": hidden_size,
    })

    # Representative Decoder layer with Causal Self-Attn + Cross-Attn + FFN (layer: 1)
    dp = "L1"
    d_norm1 = b.norm(f"{dp}.pre_attn_norm", norm_op, "Dec pre-attn norm", dec_in, hidden_size,
                     "model.decoder.layers.0.self_attn_layer_norm.weight", "attention", 1, f"{dp}.pre_attn", epsilon=norm_eps)
    dq = b.linear(f"{dp}.q_proj", "Q projection", d_norm1, dec_q_dim, hidden_size,
                  "model.decoder.layers.0.self_attn.q_proj.weight", "attention", 1, f"{dp}.q")
    dk = b.linear(f"{dp}.k_proj", "K projection", d_norm1, dec_q_dim, hidden_size,
                  "model.decoder.layers.0.self_attn.k_proj.weight", "attention", 1, f"{dp}.k")
    dv = b.linear(f"{dp}.v_proj", "V projection", d_norm1, dec_q_dim, hidden_size,
                  "model.decoder.layers.0.self_attn.v_proj.weight", "attention", 1, f"{dp}.v")
    dqh = b.add_tensor(f"{dp}.q_heads", [dec_heads, T, dec_head_dim], "activation", "Dec Q heads")
    dkh = b.add_tensor(f"{dp}.k_heads", [dec_heads, T, dec_head_dim], "activation", "Dec K heads")
    dvh = b.add_tensor(f"{dp}.v_heads", [dec_heads, T, dec_head_dim], "activation", "Dec V heads")
    b.node(f"{dp}.q_reshape", "reshape_heads", "Q heads", [dq], dqh, "attention", 1, {"heads": dec_heads, "head_dim": dec_head_dim})
    b.node(f"{dp}.k_reshape", "reshape_heads", "K heads", [dk], dkh, "attention", 1, {"heads": dec_heads, "head_dim": dec_head_dim})
    b.node(f"{dp}.v_reshape", "reshape_heads", "V heads", [dv], dvh, "attention", 1, {"heads": dec_heads, "head_dim": dec_head_dim})
    ds = b.add_tensor(f"{dp}.scores", [dec_heads, T, T], "activation", "Dec QK scores")
    b.node(f"{dp}.qk_dot", "qk_dot", "QKᵀ", [dqh, dkh], ds, "attention", 1, {"heads": dec_heads, "head_dim": dec_head_dim})
    dsc = b.add_tensor(f"{dp}.scaled", [dec_heads, T, T], "activation", "Scaled scores")
    b.node(f"{dp}.scale", "scale", "Scale 1/√d", [ds], dsc, "attention", 1, {"factor": 1.0 / (dec_head_dim ** 0.5)})
    dm = b.add_tensor(f"{dp}.masked", [dec_heads, T, T], "activation", "Causal masked scores")
    b.node(f"{dp}.mask", "causal_mask", "Causal mask", [dsc], dm, "attention", 1, {"heads": dec_heads})
    dpr = b.add_tensor(f"{dp}.probs", [dec_heads, T, T], "activation", "Dec attn probs")
    b.node(f"{dp}.softmax", "softmax", "Attention softmax", [dm], dpr, "attention", 1, {"axis": -1})
    dwv = b.add_tensor(f"{dp}.weighted", [dec_heads, T, dec_head_dim], "activation", "Weighted values")
    b.node(f"{dp}.weighted_values", "weighted_values", "A · V", [dpr, dvh], dwv, "attention", 1, {})
    dc = b.add_tensor(f"{dp}.concat", [T, dec_q_dim], "activation", "Concat heads")
    b.node(f"{dp}.concat_heads", "concat_heads", "Concat heads", [dwv], dc, "attention", 1, {"heads": dec_heads, "head_dim": dec_head_dim})
    do = b.linear(f"{dp}.o_proj", "Attn output", dc, hidden_size, dec_q_dim,
                  "model.decoder.layers.0.self_attn.out_proj.weight", "attention", 1, f"{dp}.attn_out")
    da_res = b.add_tensor(f"{dp}.attn_res", [T, hidden_size], "activation", "Self-attn residual")
    b.node(f"{dp}.attn_residual_add", "residual_add", "Attn residual", [dec_in, do], da_res, "attention", 1, {})

    # Cross-attention attending from decoder queries to encoder keys/values
    xc_norm = b.norm(f"{dp}.cross_norm", norm_op, "Cross-attn norm", da_res, hidden_size,
                     "model.decoder.layers.0.encoder_attn_layer_norm.weight", "attention", 1, f"{dp}.cross_norm_out", epsilon=norm_eps)
    xq = b.linear(f"{dp}.cross_q_proj", "Cross Q proj", xc_norm, dec_q_dim, hidden_size,
                  "model.decoder.layers.0.encoder_attn.q_proj.weight", "attention", 1, f"{dp}.cross_q")
    xk = b.linear(f"{dp}.cross_k_proj", "Cross K proj", enc_out, dec_q_dim, hidden_size,
                  "model.decoder.layers.0.encoder_attn.k_proj.weight", "attention", 1, f"{dp}.cross_k")
    xv = b.linear(f"{dp}.cross_v_proj", "Cross V proj", enc_out, dec_q_dim, hidden_size,
                  "model.decoder.layers.0.encoder_attn.v_proj.weight", "attention", 1, f"{dp}.cross_v")
    xqh = b.add_tensor(f"{dp}.cross_q_heads", [dec_heads, T, dec_head_dim], "activation", "Cross Q heads")
    xkh = b.add_tensor(f"{dp}.cross_k_heads", [dec_heads, T_enc, dec_head_dim], "activation", "Cross K heads")
    xvh = b.add_tensor(f"{dp}.cross_v_heads", [dec_heads, T_enc, dec_head_dim], "activation", "Cross V heads")
    b.node(f"{dp}.cross_q_reshape", "reshape_heads", "Cross Q heads", [xq], xqh, "attention", 1, {"heads": dec_heads, "head_dim": dec_head_dim})
    b.node(f"{dp}.cross_k_reshape", "reshape_heads", "Cross K heads", [xk], xkh, "attention", 1, {"heads": dec_heads, "head_dim": dec_head_dim})
    b.node(f"{dp}.cross_v_reshape", "reshape_heads", "Cross V heads", [xv], xvh, "attention", 1, {"heads": dec_heads, "head_dim": dec_head_dim})
    xc_out = b.add_tensor(f"{dp}.cross_out", [dec_heads, T, dec_head_dim], "activation", "Cross-attention output")
    b.node(f"{dp}.cross_attn", "cross_attention", "Cross-attention", [xqh, xkh, xvh], xc_out, "attention", 1, {
        "heads": dec_heads, "head_dim": dec_head_dim,
    })
    xc_cat = b.add_tensor(f"{dp}.cross_concat", [T, dec_q_dim], "activation", "Cross concat heads")
    b.node(f"{dp}.cross_concat", "concat_heads", "Concat heads", [xc_out], xc_cat, "attention", 1, {"heads": dec_heads, "head_dim": dec_head_dim})
    xo = b.linear(f"{dp}.cross_o_proj", "Cross-attn out", xc_cat, hidden_size, dec_q_dim,
                  "model.decoder.layers.0.encoder_attn.out_proj.weight", "attention", 1, f"{dp}.cross_o")
    xc_res = b.add_tensor(f"{dp}.cross_res", [T, hidden_size], "activation", "Cross-attn residual")
    b.node(f"{dp}.cross_residual_add", "residual_add", "Cross residual", [da_res, xo], xc_res, "attention", 1, {})

    # Decoder FFN
    d_norm2 = b.norm(f"{dp}.pre_ffn_norm", norm_op, "Pre-FFN norm", xc_res, hidden_size,
                     "model.decoder.layers.0.final_layer_norm.weight", "mlp", 1, f"{dp}.pre_ffn", epsilon=norm_eps)
    if gated_mlp:
        dg = b.linear(f"{dp}.gate_proj", "Gate projection", d_norm2, ffn_dim, hidden_size,
                      "model.decoder.layers.0.fc_gate.weight", "mlp", 1, f"{dp}.gate")
        du = b.linear(f"{dp}.up_proj", "Up projection", d_norm2, ffn_dim, hidden_size,
                      "model.decoder.layers.0.fc1.weight", "mlp", 1, f"{dp}.up")
        da = b.add_tensor(f"{dp}.act", [T, ffn_dim], "activation", act_label)
        b.node(f"{dp}.act_op", act_op, act_label, [dg], da, "mlp", 1, {})
        df = b.add_tensor(f"{dp}.fused", [T, ffn_dim], "activation", "Gate × up")
        b.node(f"{dp}.multiply", "multiply", "Gate × up", [da, du], df, "mlp", 1, {})
        d_ffn = b.linear(f"{dp}.down_proj", "Down projection", df, hidden_size, ffn_dim,
                         "model.decoder.layers.0.fc2.weight", "mlp", 1, f"{dp}.down")
    else:
        du = b.linear(f"{dp}.fc_in", "MLP up", d_norm2, ffn_dim, hidden_size,
                      "model.decoder.layers.0.fc1.weight", "mlp", 1, f"{dp}.fc_in")
        da = b.add_tensor(f"{dp}.act", [T, ffn_dim], "activation", act_label)
        b.node(f"{dp}.act_op", act_op, act_label, [du], da, "mlp", 1, {})
        d_ffn = b.linear(f"{dp}.fc_out", "MLP down", da, hidden_size, ffn_dim,
                         "model.decoder.layers.0.fc2.weight", "mlp", 1, f"{dp}.fc_out")
    d_res = b.add_tensor(f"{dp}.ffn_res", [T, hidden_size], "activation", "Decoder block output")
    b.node(f"{dp}.ffn_residual_add", "residual_add", "FFN residual", [xc_res, d_ffn], d_res, "mlp", 1, {})

    final_norm = b.norm("final.norm", norm_op, "Final norm", d_res, hidden_size,
                        "model.decoder.layer_norm.weight", "output", -1, "final.norm_out", epsilon=norm_eps)
    b.linear("final.lm_head", "LM head", final_norm, vocab_size, hidden_size,
             "proj_out.weight" if is_whisper else "lm_head.weight", "output", -1, "final.logits")

    schedule = (
        [{"layer": i, "attention": "encoder", "kv": "none", "engram": False} for i in range(enc_layers)]
        + [{"layer": enc_layers + i, "attention": "cross", "kv": "none", "engram": False} for i in range(dec_layers)]
    )
    variants = [
        {"layer": 0, "label": "Audio encoder" if is_whisper else "Encoder"},
        {"layer": 1, "label": "Cross-attn\ndecoder"},
    ]
    skeleton = {
        "schema_version": "0.1.0",
        "format": "llm-dataflow-skeleton",
        "mode": "structure",
        "model": {
            "id": re.sub(r"[^a-zA-Z0-9._-]+", "-", repo_id.lower()),
            "name": repo_id.split("/")[-1],
            "architecture": arch_name,
            "config": {
                "model_type": model_type,
                "hidden_size": hidden_size,
                "num_hidden_layers": total_layers,
                "encoder_layers": enc_layers,
                "decoder_layers": dec_layers,
                "num_attention_heads": dec_heads,
                "intermediate_size": ffn_dim,
                "vocab_size": vocab_size,
                **{
                    k: int(raw_config[k])
                    for k in ("max_position_embeddings", "max_source_positions", "max_target_positions", "n_positions")
                    if isinstance(raw_config.get(k), (int, float)) and int(raw_config[k]) > 0
                },
                **({"num_mel_bins": mel_bins} if is_whisper else {}),
            },
            "layer_mode": "representative",
            "layer_labels": {"0": variants[0]["label"], "1": variants[1]["label"]},
            "layer_schedule": schedule,
            "layer_details": {
                "0": {"attention": "encoder", "kv": "none", "engram": False},
                "1": {"attention": "cross", "kv": "none", "engram": False},
            },
            "layer_map_title": f"{enc_layers} enc + {dec_layers} dec forward order",
            "layer_map_subtitle": " · ".join(motifs[:3]),
            "card_lines": [
                f"{enc_layers} encoder + {dec_layers} cross-attn decoder layers · d_model {hidden_size:,}",
                f"{enc_heads} enc / {dec_heads} dec heads · FFN {ffn_dim:,} ({act_label})",
                (
                    f"Log-Mel Conv1D frontend ({mel_bins} bins) · vocab {vocab_size:,}"
                    if is_whisper
                    else f"{'RMSNorm' if is_t5 else 'LayerNorm'} · vocab {vocab_size:,}"
                ),
            ],
            "precision": str(raw_config.get("torch_dtype") or "float32"),
            "batch_size": 1,
            "sequence_length": T,
            "source": {
                "huggingface_repo": repo_id,
                "huggingface_url": f"https://huggingface.co/{repo_id}",
                "revision": revision,
                "files_read": files_read or ["config.json"],
                "generated_by": "generate_from_hf.py",
            },
        },
        "input": {"prompt": "", "tokens": [0] * T, "positions": list(range(T)), "batch_size": 1, "sequence_length": T},
        "graph": {"nodes": b.nodes, "edges": b.edges},
        "tensors": b.tensors,
        "notes": {"mode": "structure-only", "desc": f"Generated encoder-decoder skeleton from `{repo_id}`.", "layer_count": total_layers},
    }
    auto_map_warning = _detect_auto_map_warning(raw_config, model_type, hf_weight_keys, hf_weight_shapes)
    return _finalize_result(skeleton, trace, variants, b, True, hf_weight_shapes, hf_weight_keys, auto_map_warning)


def build_skeleton_from_hf_data(
    repo_id: str,
    raw_config: dict[str, Any],
    revision: str = "main",
    seq_len: int = 8,
    hf_weight_shapes: dict[str, list[int]] | None = None,
    hf_weight_keys: list[str] | None = None,
    files_read: list[str] | None = None,
) -> dict[str, Any]:
    """Generate a skeleton + transparent read trace + verification report from HF metadata."""
    trace: list[dict[str, Any]] = []
    trace.append({
        "step": "Source",
        "title": "Parsed Hugging Face repository",
        "detail": f"Repository `{repo_id}` (revision `{revision}`). Static metadata only — no model weights or tokenizers are downloaded.",
        "fields": {
            "repo_id": repo_id,
            "revision": revision,
            "files_read": files_read or ["config.json"],
        },
    })

    if not isinstance(raw_config, dict):
        raise ValueError("config.json must be a JSON object.")

    top_type = str(raw_config.get("model_type") or "").lower()
    top_archs = raw_config.get("architectures") or []
    top_arch_str = " ".join(str(a).lower() for a in top_archs) if isinstance(top_archs, list) else ""
    has_text_sub = isinstance(raw_config.get("text_config"), dict) or isinstance(raw_config.get("llm_config"), dict)
    has_attn_heads = any(
        raw_config.get(k) is not None
        for k in ("num_attention_heads", "n_head", "attention_heads", "encoder_attention_heads")
    )
    has_hybrid_attn = bool(
        raw_config.get("hybrid_override_pattern")
        or raw_config.get("layers_block_type")
        or (isinstance(raw_config.get("attn_layer_idx"), list) and len(raw_config["attn_layer_idx"]) > 0)
        or (isinstance(raw_config.get("attn_layer_period"), (int, float)) and int(raw_config["attn_layer_period"]) > 0)
    )
    is_pure_mamba = (
        not has_hybrid_attn
        and (
            top_type in MAMBA_TYPES
            or ("mamba" in top_type and not has_attn_heads)
            or "mambafor" in top_arch_str
            or (isinstance(raw_config.get("ssm_cfg"), dict) and not has_attn_heads)
            or (
                not has_attn_heads
                and not has_text_sub
                and (raw_config.get("state_size") is not None or raw_config.get("d_state") is not None)
            )
        )
    )

    # Dispatch non-decoder-LLM architectures first
    if is_pure_mamba:
        return _build_mamba_skeleton(
            repo_id, raw_config, revision, seq_len, trace, hf_weight_shapes, hf_weight_keys, files_read
        )
    if top_type in ENCODER_DECODER_TYPES or (raw_config.get("is_encoder_decoder") is True and not has_text_sub):
        return _build_encoder_decoder_skeleton(
            repo_id, raw_config, revision, seq_len, trace, hf_weight_shapes, hf_weight_keys, files_read
        )
    if top_type in VIT_TYPES or (
        isinstance(raw_config.get("vision_config"), dict)
        and not has_text_sub
        and raw_config.get("vocab_size") is None
    ):
        return _build_vit_skeleton(
            repo_id, raw_config, revision, trace, hf_weight_shapes, hf_weight_keys, files_read
        )
    if top_type in ENCODER_ONLY_TYPES:
        return _build_encoder_only_skeleton(
            repo_id, raw_config, revision, seq_len, trace, hf_weight_shapes, hf_weight_keys, files_read
        )

    # Multimodal wrapper support (Gemma 4, Gemma 3, Qwen2-VL, LLaVA, Llama 3.2 Vision, etc.)
    used_subconfig = None
    if isinstance(raw_config.get("text_config"), dict):
        cfg = raw_config["text_config"]
        used_subconfig = "text_config"
    elif isinstance(raw_config.get("llm_config"), dict):
        cfg = raw_config["llm_config"]
        used_subconfig = "llm_config"
    else:
        cfg = raw_config

    vision_cfg = raw_config.get("vision_config") if isinstance(raw_config.get("vision_config"), dict) else None
    audio_cfg = raw_config.get("audio_config") if isinstance(raw_config.get("audio_config"), dict) else None

    model_type = str(cfg.get("model_type") or top_type or "transformer").lower()
    architectures = raw_config.get("architectures") or cfg.get("architectures") or []
    arch_name = str(architectures[0]) if isinstance(architectures, list) and architectures else model_type

    num_layers, k_layers = _pick(cfg, "num_hidden_layers", "n_layer", "num_layers", "n_layers", "decoder_layers")
    hidden_size, k_hidden = _pick(cfg, "hidden_size", "n_embd", "d_model", "dim", "model_dim")
    num_heads, k_heads = _pick(cfg, "num_attention_heads", "n_head", "num_heads", "attention_heads")
    num_kv_heads, k_kv_heads = _pick(cfg, "num_key_value_heads", "num_kv_heads", "n_kv_heads", default=num_heads)
    vocab_size, k_vocab = _pick(cfg, "vocab_size", "padded_vocab_size")
    if vocab_size is None:
        vocab_size, k_vocab = _pick(raw_config, "vocab_size")
    intermediate_size, k_inter = _pick(cfg, "intermediate_size", "n_inner", "ffn_dim", "ffn_hidden_size")

    missing = [
        name for name, val in [
            ("num_hidden_layers", num_layers),
            ("hidden_size", hidden_size),
            ("num_attention_heads", num_heads),
            ("vocab_size", vocab_size),
        ]
        if not isinstance(val, (int, float)) or int(val) <= 0
    ]
    if missing:
        raise ValueError(f"config.json is missing required transformer fields: {', '.join(missing)}")

    num_layers = int(num_layers)
    hidden_size = int(hidden_size)
    num_heads = int(num_heads)
    num_kv_heads = int(num_kv_heads or num_heads)
    vocab_size = int(vocab_size)
    intermediate_size = int(intermediate_size) if intermediate_size else hidden_size * 4

    head_dim_raw, k_hdim = _pick(cfg, "head_dim", "head_size", "attention_head_dim")
    head_dim = int(head_dim_raw) if head_dim_raw else max(1, hidden_size // num_heads)
    global_head_dim_raw, _ = _pick(cfg, "global_head_dim")
    global_head_dim = int(global_head_dim_raw) if global_head_dim_raw else head_dim

    rms_eps, k_rms = _pick(cfg, "rms_norm_eps", "rms_norm_epsilon")
    ln_eps, k_ln = _pick(cfg, "layer_norm_epsilon", "layer_norm_eps")
    use_rmsnorm = (rms_eps is not None) or (ln_eps is None and not any(
        k in model_type for k in ("gpt2", "opt", "bloom", "gpt_neo", "gptj", "gpt_neox")
    ))
    norm_op = "rmsnorm" if use_rmsnorm else "layernorm"
    norm_eps = float(rms_eps if use_rmsnorm and rms_eps is not None else (ln_eps or 1e-5))

    default_act = "relu2" if "ergo" in model_type else "silu"
    act_raw, k_act = _pick(cfg, "hidden_activation", "hidden_act", "activation_function", "mlp_activation", default=default_act)
    act_op, act_label = _detect_activation(act_raw)
    gated_mlp = _detect_gated_mlp(model_type, cfg, act_op)

    rope_theta_raw, _ = _pick(cfg, "rope_theta", default=10000.0)
    if isinstance(cfg.get("rope_parameters"), dict):
        rp = cfg["rope_parameters"]
        if isinstance(rp.get("sliding_attention"), dict) and rp["sliding_attention"].get("rope_theta"):
            rope_theta_raw = rp["sliding_attention"]["rope_theta"]
        elif rp.get("rope_theta"):
            rope_theta_raw = rp["rope_theta"]
    rope_theta = float(rope_theta_raw or 10000.0)
    uses_rope = not any(k in model_type for k in ("gpt2", "opt", "bloom"))
    raw_max_pos, _ = _pick(
        cfg,
        "max_position_embeddings",
        "n_positions",
        "max_sequence_length",
        "max_seq_len",
        "seq_length",
        "n_ctx",
        "block_size",
    )
    if raw_max_pos is None and cfg is not raw_config:
        raw_max_pos, _ = _pick(
            raw_config,
            "max_position_embeddings",
            "n_positions",
            "max_sequence_length",
            "max_seq_len",
            "seq_length",
            "n_ctx",
            "block_size",
        )
    block_size = int(raw_max_pos or 2048)

    sliding_window_raw, k_sw = _pick(cfg, "sliding_window", "local_attention_window")
    sliding_window = int(sliding_window_raw) if isinstance(sliding_window_raw, (int, float)) and sliding_window_raw > 0 else None
    global_every_n_raw, k_global_n = _pick(cfg, "global_attention_every_n_layers", "full_attention_interval", "global_attn_every_n_layers")
    global_every_n = int(global_every_n_raw) if isinstance(global_every_n_raw, (int, float)) and int(global_every_n_raw) > 0 else None

    rp_dict = cfg.get("rope_parameters") if isinstance(cfg.get("rope_parameters"), dict) else {}
    rp_full = rp_dict.get("full_attention") if "full_attention" in rp_dict else None
    global_nope = bool(
        cfg.get("global_nope")
        or cfg.get("use_global_nope")
        or cfg.get("nope_on_global_layers")
        or cfg.get("no_rope_global")
        or cfg.get("nope")
        or cfg.get("nope_layer_interval")
        or cfg.get("no_rope_layer_interval")
        or "nope" in str(cfg.get("position_embedding_type") or "").lower()
        or "nope" in str(cfg.get("global_position_embedding") or "").lower()
        or ("full_attention" in rp_dict and (rp_full is None or (isinstance(rp_full, dict) and (rp_full.get("no_rope") or str(rp_full.get("rope_type") or "").lower() == "none"))))
        or (global_every_n and global_every_n > 1 and ("ergo" in model_type or "ergo" in arch_name.lower() or "nope" in model_type))
    )

    qk_norm = bool(
        cfg.get("qk_norm")
        or cfg.get("use_qk_norm")
        or any(k in model_type for k in ("gemma3", "gemma4", "qwen3"))
        or "qwen3" in arch_name.lower()
    )
    sandwich_norm = any(k in model_type for k in ("gemma2", "gemma3", "gemma4"))
    num_kv_shared = int(_pick(cfg, "num_kv_shared_layers", default=0)[0] or 0)
    ple_dim = int(_pick(cfg, "hidden_size_per_layer_input", "per_layer_input_dim", default=0)[0] or 0)
    softcap_raw, _ = _pick(cfg, "final_logit_softcapping")
    softcap = float(softcap_raw) if isinstance(softcap_raw, (int, float)) and softcap_raw > 0 else None
    tie_embeddings = bool(_pick(cfg, "tie_word_embeddings", default=raw_config.get("tie_word_embeddings", False))[0])

    # Dense first layer(s) & MoE detection (config.json aliases)
    first_dense_inter_raw, k_first_dense_inter = _pick(cfg, "first_dense_intermediate_size")
    dense_inter_raw, k_dense_inter = _pick(cfg, "dense_intermediate_size")
    first_k_dense_raw, k_first_k_dense = _pick(cfg, "first_k_dense_replace", "first_k_dense_layers", "num_dense_layers")
    first_k_dense = int(first_k_dense_raw) if isinstance(first_k_dense_raw, (int, float)) and int(first_k_dense_raw) > 0 else 0
    if isinstance(first_dense_inter_raw, (int, float)) and int(first_dense_inter_raw) > 0:
        if first_k_dense < 1:
            first_k_dense = 1
        dense_intermediate_size = int(first_dense_inter_raw)
    elif isinstance(dense_inter_raw, (int, float)) and int(dense_inter_raw) > 0:
        dense_intermediate_size = int(dense_inter_raw)
    else:
        dense_intermediate_size = intermediate_size

    num_experts_raw, k_num_experts = _pick(cfg, "num_local_experts", "n_routed_experts", "num_experts", "num_routed_experts")
    num_experts = int(num_experts_raw) if isinstance(num_experts_raw, (int, float)) and num_experts_raw > 1 else 0
    experts_per_tok_raw, k_topk = _pick(cfg, "num_experts_per_tok", "top_k", "num_selected_experts", "moe_top_k")
    moe_inter_raw, k_moe_inter = _pick(cfg, "moe_intermediate_size", "expert_hidden_size", "expert_intermediate_size")
    moe_inter = int(moe_inter_raw) if isinstance(moe_inter_raw, (int, float)) and int(moe_inter_raw) > 0 else intermediate_size
    shared_experts = int(_pick(cfg, "n_shared_experts", "num_shared_experts", default=0)[0] or 0)
    if not shared_experts and cfg.get("shared_expert_intermediate_size"):
        shared_experts = 1
    shared_inter_raw, _ = _pick(cfg, "shared_expert_intermediate_size")
    shared_inter = int(shared_inter_raw) if isinstance(shared_inter_raw, (int, float)) and int(shared_inter_raw) > 0 else moe_inter
    latent_moe_dim_raw, _ = _pick(cfg, "latent_moe_dim")
    latent_moe_dim = int(latent_moe_dim_raw) if isinstance(latent_moe_dim_raw, (int, float)) and int(latent_moe_dim_raw) > 0 else 0

    # MLA detection (DeepSeek-V2 / V3 / Kimi)
    q_lora_rank = int(_pick(cfg, "q_lora_rank", default=0)[0] or 0)
    kv_lora_rank = int(_pick(cfg, "kv_lora_rank", default=0)[0] or 0)
    qk_rope_head_dim = int(_pick(cfg, "qk_rope_head_dim", default=0)[0] or 0)

    # Pre-graph checkpoint weight inspection (uses model.safetensors.index.json keys & optional shapes)
    ckpt_info = _inspect_checkpoint_weights(
        hf_weight_keys=hf_weight_keys,
        hf_weight_shapes=hf_weight_shapes,
        num_layers=num_layers,
        qk_rope_head_dim=qk_rope_head_dim,
    )
    ckpt_inferred_fields: dict[str, Any] = {}
    ckpt_inferred_notes: list[str] = []

    if ckpt_info["has_qk_norm"] and not qk_norm:
        qk_norm = True
        ckpt_inferred_fields["qk_norm"] = f"True (from `{ckpt_info['matched_examples'].get('qk_norm', 'q_norm')}`)"
        ckpt_inferred_notes.append("QK-RMSNorm")
    if ckpt_info["num_experts"] > 1 and num_experts <= 1:
        num_experts = ckpt_info["num_experts"]
        ckpt_inferred_fields["num_experts"] = f"{num_experts} (from `{ckpt_info['matched_examples'].get('experts', 'experts.*')}`)"
        ckpt_inferred_notes.append(f"{num_experts} routed MoE experts")
    if num_experts > 1 and ckpt_info["first_k_dense"] > 0:
        if first_k_dense == 0 or (k_first_k_dense is None and ckpt_info["first_k_dense"] > first_k_dense):
            first_k_dense = ckpt_info["first_k_dense"]
            ckpt_inferred_fields["first_k_dense"] = f"{first_k_dense} ({ckpt_info['matched_examples'].get('first_k_dense', f'first MoE at L{first_k_dense}')})"
            ckpt_inferred_notes.append(f"first {first_k_dense} dense layer(s)")
        elif k_first_k_dense is None and ckpt_info["first_k_dense"] == first_k_dense:
            ckpt_inferred_fields["first_k_dense"] = f"{first_k_dense} confirmed ({ckpt_info['matched_examples'].get('first_k_dense', f'first MoE at L{first_k_dense}')})"
            ckpt_inferred_notes.append(f"confirmed L0..L{first_k_dense - 1} dense")
    if ckpt_info["shared_experts"] > 0 and shared_experts == 0:
        shared_experts = ckpt_info["shared_experts"]
        ckpt_inferred_fields["shared_experts"] = f"{shared_experts} (from `{ckpt_info['matched_examples'].get('shared_experts', 'shared_expert')}`)"
        ckpt_inferred_notes.append(f"{shared_experts} shared expert(s)")
    if ckpt_info["q_lora_rank"] > 0 and q_lora_rank == 0:
        q_lora_rank = ckpt_info["q_lora_rank"]
        ckpt_inferred_fields["q_lora_rank"] = f"{q_lora_rank} (from `{ckpt_info['matched_examples'].get('q_lora_rank', 'wq_a')}`)"
        ckpt_inferred_notes.append(f"MLA q_lora_rank={q_lora_rank}")
    if ckpt_info["kv_lora_rank"] > 0 and kv_lora_rank == 0:
        kv_lora_rank = ckpt_info["kv_lora_rank"]
        ckpt_inferred_fields["kv_lora_rank"] = f"{kv_lora_rank} (from `{ckpt_info['matched_examples'].get('kv_lora_rank', 'wkv_a')}`)"
        ckpt_inferred_notes.append(f"MLA kv_lora_rank={kv_lora_rank}")
    if ckpt_info["dense_intermediate_size"] > 0 and first_dense_inter_raw is None and dense_inter_raw is None and first_k_dense > 0:
        dense_intermediate_size = ckpt_info["dense_intermediate_size"]
        ckpt_inferred_fields["dense_intermediate_size"] = f"{dense_intermediate_size} (from `{ckpt_info['matched_examples'].get('dense_intermediate_size', 'layers.0.mlp')}`)"
        ckpt_inferred_notes.append(f"L0 dense width {dense_intermediate_size:,}")
    if ckpt_info["moe_intermediate_size"] > 0 and k_moe_inter is None and num_experts > 1:
        moe_inter = ckpt_info["moe_intermediate_size"]
        if shared_inter_raw is None:
            shared_inter = moe_inter
        ckpt_inferred_fields["moe_intermediate_size"] = f"{moe_inter} (from `{ckpt_info['matched_examples'].get('moe_intermediate_size', 'experts')}`)"
        ckpt_inferred_notes.append(f"expert width {moe_inter:,}")

    use_gated_residual = bool(
        cfg.get("gated_residual")
        or cfg.get("use_gated_residual")
        or cfg.get("residual_gate")
        or "ergo" in model_type
        or "ergo" in arch_name.lower()
        or ckpt_info.get("has_residual_gate")
    )
    if ckpt_info.get("has_residual_gate"):
        ckpt_inferred_fields["gated_residual"] = f"True (from `{ckpt_info['matched_examples'].get('gated_residual', 'residual_gate')}`)"
        ckpt_inferred_notes.append("gated residuals")
    shared_is_gated = gated_mlp and not (
        ("ergo" in model_type or "ergo" in arch_name.lower())
        and not ckpt_info.get("has_shared_gate")
    )

    is_moe = num_experts > 1
    if is_moe:
        if isinstance(experts_per_tok_raw, (int, float)) and int(experts_per_tok_raw) > 0:
            experts_per_tok = int(experts_per_tok_raw)
        else:
            experts_per_tok = 8 if num_experts >= 64 else 2
    else:
        experts_per_tok = 0

    read_fields: dict[str, Any] = {
        "model_type": model_type,
        "architectures": arch_name,
        f"layers ({k_layers})": num_layers,
        f"hidden ({k_hidden})": hidden_size,
        f"q_heads ({k_heads})": num_heads,
        f"kv_heads ({k_kv_heads or 'default=q_heads'})": num_kv_heads,
        f"head_dim ({k_hdim or 'hidden/q_heads'})": head_dim,
        f"intermediate ({k_inter or '4*hidden'})": intermediate_size,
        f"vocab ({k_vocab})": vocab_size,
        f"norm ({k_rms or k_ln or 'inferred'})": f"{norm_op} (ε={norm_eps})",
        f"activation ({k_act or 'default'})": f"{act_label} ({'gated' if gated_mlp else 'dense'})",
    }
    if used_subconfig:
        read_fields["extracted_from"] = used_subconfig
    if vision_cfg:
        read_fields["vision_config"] = f"ViT hidden={vision_cfg.get('hidden_size', 768)}, patch={vision_cfg.get('patch_size', 14)}"
    if audio_cfg:
        read_fields["audio_config"] = f"Conformer hidden={audio_cfg.get('hidden_size') or audio_cfg.get('d_model') or 1024}"
    if global_head_dim != head_dim:
        read_fields["global_head_dim"] = global_head_dim
    if sliding_window:
        read_fields[f"sliding_window ({k_sw or 'sliding_window'})"] = sliding_window
    if global_every_n:
        read_fields[f"global_every_n ({k_global_n})"] = f"every {global_every_n} layers ({global_every_n - 1}:1 local:global)" if global_every_n > 1 else "all global"
    if global_nope:
        read_fields["global_nope"] = "RoPE on local layers, NoPE on global layers"
    if first_k_dense > 0:
        read_fields["first_k_dense"] = f"{first_k_dense} dense layer(s) (width {dense_intermediate_size:,})"
    elif dense_inter_raw is not None:
        read_fields["dense_intermediate_size"] = dense_intermediate_size
    if num_kv_shared:
        read_fields["num_kv_shared_layers"] = num_kv_shared
    if ple_dim:
        read_fields["per_layer_embedding_dim"] = ple_dim
    if is_moe:
        read_fields["moe"] = (
            f"{num_experts} routed experts, top-{experts_per_tok}, width {moe_inter:,}"
            + (f" + {shared_experts} shared" if shared_experts else "")
            + (f" (latent dim {latent_moe_dim:,})" if latent_moe_dim else "")
        )
    if softcap:
        read_fields["final_logit_softcapping"] = softcap
    if q_lora_rank:
        read_fields["q_lora_rank"] = q_lora_rank
    if kv_lora_rank:
        read_fields["kv_lora_rank"] = kv_lora_rank

    trace.append({
        "step": "Config",
        "title": f"Read config.json{f' → {used_subconfig}' if used_subconfig else ''}",
        "detail": f"Detected `{arch_name}` (`{model_type}`) with {num_layers} layers, hidden {hidden_size:,}, {num_heads} Q / {num_kv_heads} KV heads.",
        "fields": read_fields,
    })

    if ckpt_inferred_fields:
        trace.append({
            "step": "Checkpoint",
            "title": f"Inferred {len(ckpt_inferred_fields)} architectural detail(s) from weight index",
            "detail": f"Inspected {ckpt_info['key_count']:,} checkpoint keys from model.safetensors.index.json: " + " · ".join(ckpt_inferred_notes),
            "fields": ckpt_inferred_fields,
        })

    motifs: list[str] = []
    if vision_cfg:
        motifs.append("Vision ViT encoder + projector")
    if audio_cfg:
        motifs.append("Audio Conformer encoder + projector")
    if global_every_n and global_every_n > 1:
        swa_lbl = f"SWA-{sliding_window}" if sliding_window else "Sliding"
        glob_lbl = "Global NoPE" if global_nope else "Full"
        motifs.append(f"{global_every_n - 1}:1 {swa_lbl} + {glob_lbl}")
    if num_kv_heads < num_heads:
        motifs.append(f"GQA ({num_heads}:{num_kv_heads}, {num_heads // num_kv_heads}× KV repeat)")
    elif num_kv_heads == 1 and num_heads > 1:
        motifs.append("MQA (1 KV head)")
    else:
        motifs.append(f"MHA ({num_heads} heads)")
    if global_nope:
        motifs.append("Local RoPE + Global NoPE")
    else:
        motifs.append("RoPE" if uses_rope else "Learned positional embeddings")
    if qk_norm:
        motifs.append("Per-head QK-RMSNorm")
    if use_gated_residual:
        motifs.append("Gated residuals")
    if sandwich_norm:
        motifs.append("Pre+Post sandwich RMSNorm")
    if q_lora_rank or kv_lora_rank:
        motifs.append(f"MLA (q_lora={q_lora_rank or 'none'}, kv_lora={kv_lora_rank or 'none'})")
    if is_moe:
        moe_prefix = f"LatentMoE (dim {latent_moe_dim:,}, " if latent_moe_dim else "Sparse MoE ("
        motifs.append(
            f"{moe_prefix}{num_experts} {act_label} experts, top-{experts_per_tok}"
            + (f" + {shared_experts} shared" if shared_experts else "")
            + ")"
        )
        if first_k_dense > 0:
            motifs.append(f"First {first_k_dense} Dense ({dense_intermediate_size:,})")
    elif gated_mlp:
        glu_name = "GeGLU" if act_op == "gelu" else ("ReLU²-GLU" if act_op == "relu2" else "SwiGLU")
        motifs.append(f"{glu_name} gated MLP")
    else:
        motifs.append(f"2-layer {act_label} MLP")
    if num_kv_shared:
        motifs.append(f"Shared KV cache (last {num_kv_shared} layers)")
    if ple_dim:
        motifs.append(f"Per-layer embedding injection ({ple_dim})")
    if softcap:
        motifs.append(f"Logit softcapping ({softcap})")

    trace.append({
        "step": "Architecture",
        "title": "Inferred architectural blocks",
        "detail": " · ".join(motifs),
        "fields": {"motifs": motifs},
    })

    schedule = _infer_layer_schedule(
        num_layers, cfg, model_type, sliding_window, num_kv_shared, first_k_dense, is_moe, global_every_n=global_every_n
    )
    use_representative = num_layers > 4

    variants: list[dict[str, Any]] = []
    if not use_representative:
        for entry in schedule:
            idx = entry["layer"]
            variants.append({
                "layer": idx,
                "source_layer": idx,
                "label": f"Layer {idx + 1}",
                "attention": entry["attention"],
                "kv": entry["kv"],
                "ffn": entry["ffn"],
                "engram": False,
            })
    else:
        seen_sigs: set[tuple[str, str, str]] = set()
        for entry in schedule:
            sig = (entry["attention"], entry["kv"], entry["ffn"])
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            src_idx = entry["layer"]
            attn_kind = entry["attention"]
            ffn_kind = entry["ffn"]
            parts: list[str] = []
            if is_moe and ffn_kind == "dense" and first_k_dense > 0 and src_idx < first_k_dense:
                dense_tag = "L1 · Dense" if first_k_dense == 1 else f"L1–L{first_k_dense} · Dense"
                if attn_kind == "sliding":
                    attn_tag = f"SWA-{sliding_window} RoPE" if (sliding_window and uses_rope) else (f"SWA-{sliding_window}" if sliding_window else "Sliding")
                elif attn_kind == "kda":
                    attn_tag = "KDA Linear"
                elif attn_kind in ("deltanet", "delta"):
                    attn_tag = "DeltaNet"
                elif attn_kind == "ssm":
                    attn_tag = "Mamba-2 SSM"
                else:
                    attn_tag = "Global NoPE" if global_nope else "Full"
                label = f"{dense_tag}\n{attn_tag}"
            else:
                if entry["kv"] == "shared":
                    parts.append("Q-only")
                if attn_kind == "sliding":
                    parts.append(f"SWA-{sliding_window}" if (sliding_window and (global_every_n or is_moe)) else "Sliding")
                elif attn_kind == "kda":
                    parts.append("KDA Linear")
                elif attn_kind in ("deltanet", "delta"):
                    parts.append("DeltaNet")
                elif attn_kind == "ssm":
                    parts.append("Mamba-2 SSM")
                elif attn_kind == "sparse":
                    parts.append("Sparse")
                elif attn_kind == "mlp":
                    parts.append("MLP" if ffn_kind != "moe" else "MoE FFN")
                else:
                    parts.append("Global NoPE" if global_nope else "Full")
                if is_moe and ffn_kind == "moe" and attn_kind != "mlp":
                    parts.append(f"{num_experts} {act_label} MoE" if act_op == "relu2" else f"{num_experts} MoE")
                elif is_moe and ffn_kind == "dense":
                    parts.append("Dense")
                if len(parts) > 1:
                    label = "\n".join(parts)
                elif attn_kind in ("ssm", "kda", "deltanet", "delta", "mlp"):
                    label = parts[0]
                else:
                    label = f"{parts[0]} attention"
            variants.append({
                "layer": src_idx,
                "source_layer": src_idx,
                "label": label,
                "attention": attn_kind,
                "kv": entry["kv"],
                "ffn": ffn_kind,
                "engram": False,
            })

    b = SkeletonBuilder(seq_len=seq_len)
    T_text = b.T
    extra_modal_tensors: list[str] = []
    modal_names: list[str] = ["text"]
    modal_counts: list[int] = [T_text]
    extra_cfg_meta: dict[str, Any] = {}

    if vision_cfg is not None:
        v_proj, t_vis, v_meta = _attach_vision_encoder(b, vision_cfg, hidden_size)
        extra_modal_tensors.append(v_proj)
        modal_names.append("vision")
        modal_counts.append(t_vis)
        extra_cfg_meta.update(v_meta)

    if audio_cfg is not None:
        a_proj, t_aud, a_meta = _attach_audio_encoder(b, audio_cfg, hidden_size)
        extra_modal_tensors.append(a_proj)
        modal_names.append("audio")
        modal_counts.append(t_aud)
        extra_cfg_meta.update(a_meta)

    T = sum(modal_counts)

    tok_weight = b.param("model.embed_tokens.weight", [vocab_size, hidden_size])
    tokens = b.add_tensor("input.tokens", [T_text], "input", "Token ids")
    embed = b.add_tensor("embed.output", [T_text, hidden_size], "activation", "Token embedding")
    b.node("embed.lookup", "embedding_lookup", "Token embedding", [tokens], embed, "embedding", -1, {
        "weight": tok_weight,
        "vocab_size": vocab_size,
        "embedding_dim": hidden_size,
    })

    if not uses_rope:
        pos_weight = b.param("model.wpe.weight", [block_size, hidden_size])
        positions = b.add_tensor("input.positions", [T_text], "input", "Position ids")
        pos_emb = b.add_tensor("embed.position", [T_text, hidden_size], "activation", "Position embedding")
        b.node("embed.pos_lookup", "embedding_lookup", "Position embedding", [positions], pos_emb, "embedding", -1, {
            "weight": pos_weight,
            "block_size": block_size,
            "embedding_dim": hidden_size,
        })
        embed_sum = b.add_tensor("embed.sum", [T_text, hidden_size], "activation", "Token + Pos embedding")
        b.node("embed.add", "add", "Embedding add", [embed, pos_emb], embed_sum, "embedding", -1, {
            "operation": "token_embedding + position_embedding",
        })
        text_stream = embed_sum
    else:
        text_stream = embed

    if extra_modal_tensors:
        merged = b.add_tensor("embed.merged", [T, hidden_size], "activation", f"Merged {'+'.join(modal_names)} stream")
        b.node("embed.modality_merge", "modality_merge", "Modality merge", [text_stream] + extra_modal_tensors,
               merged, "embedding", -1, {
                   "mode": "concat",
                   "modalities": modal_names,
                   "token_counts": modal_counts,
               })
        stream_start = merged
    else:
        stream_start = text_stream

    producer_kv_nodes: dict[str, tuple[str, str, str, str]] = {}
    prev_out_node: str | None = None
    prev_out_tensor: str | None = None
    last_tensor = stream_start

    for v_pos, v in enumerate(variants):
        layer = v["layer"]
        source_layer = v.get("source_layer", layer)
        prefix = f"L{layer}"
        attn_kind = v["attention"]
        is_sliding = attn_kind == "sliding"
        is_ssm_layer = attn_kind == "ssm"
        is_mlp_only = attn_kind == "mlp"
        is_shared_kv = v["kv"] == "shared"
        is_moe_layer = v["ffn"] == "moe"
        has_ffn = v["ffn"] != "none"
        layer_uses_rope = uses_rope and not (global_nope and attn_kind == "full")
        layer_dense_inter = (
            dense_intermediate_size
            if (not is_moe_layer and (is_moe or source_layer < first_k_dense or dense_inter_raw is not None))
            else intermediate_size
        )
        hdim = head_dim if is_sliding else global_head_dim
        q_dim = num_heads * hdim
        kv_dim = num_kv_heads * hdim
        res_op = "gated_residual" if use_gated_residual else "residual_add"
        res_attn_label = "Gated residual" if use_gated_residual else "Attn residual"
        res_ffn_label = "Gated residual" if use_gated_residual else "FFN residual"

        if v_pos == 0:
            residual_id = stream_start
        else:
            in_sec = "ssm" if is_ssm_layer else ("mlp" if is_mlp_only else "attention")
            residual_id = b.add_tensor(f"{prefix}.input", [T, hidden_size], "input", f"{v['label'].replace(chr(10), ' ')} residual input")
            b.node(f"{prefix}.input_node", "input", f"{v['label'].replace(chr(10), ' ')} residual in", [], residual_id, in_sec, layer, {})
            if prev_out_node and prev_out_tensor:
                b.edges.append({
                    "from": prev_out_node,
                    "to": f"{prefix}.input_node",
                    "tensor": prev_out_tensor,
                    "kind": "residual",
                    "representative": use_representative,
                })

        if is_ssm_layer:
            # Hybrid Mamba-2 SSD layer (e.g., Nemotron-H / Jamba)
            m_expand = int(_pick(cfg, "mamba_expand", "expand", default=2)[0] or 2)
            m_d_state = int(_pick(cfg, "ssm_state_size", "mamba_d_state", "state_size", "d_state", default=128)[0] or 128)
            m_d_conv = int(_pick(cfg, "mamba_d_conv", "conv_kernel", "d_conv", default=4)[0] or 4)
            m_n_groups = max(1, int(_pick(cfg, "n_groups", "mamba_n_groups", "ngroups", default=8)[0] or 8))
            m_head_dim = max(1, int(_pick(cfg, "mamba_head_dim", "headdim", default=64)[0] or 64))
            m_raw_heads = _pick(cfg, "mamba_num_heads", "mamba_n_heads", default=None)[0]
            m_n_heads = int(m_raw_heads) if isinstance(m_raw_heads, (int, float)) and int(m_raw_heads) > 0 else max(1, (hidden_size * m_expand) // m_head_dim)
            m_d_inner = m_n_heads * m_head_dim
            m_conv_dim = m_d_inner + 2 * m_n_groups * m_d_state
            m_in_proj_dim = m_d_inner + m_conv_dim + m_n_heads

            ssm_norm = b.norm(
                f"{prefix}.norm", norm_op, "Pre-SSM RMSNorm", residual_id, hidden_size,
                f"backbone.layers.{layer}.norm.weight", "ssm", layer, f"{prefix}.norm_out", epsilon=norm_eps,
            )
            zxbcdt = b.linear(
                f"{prefix}.in_proj", "SSM in projection", ssm_norm, m_in_proj_dim, hidden_size,
                f"backbone.layers.{layer}.mixer.in_proj.weight", "ssm", layer, f"{prefix}.zxbcdt",
            )
            z_t = b.add_tensor(f"{prefix}.z", [T, m_d_inner], "activation", "Gate Z")
            b.node(f"{prefix}.z_slice", "slice", "Z gate slice", [zxbcdt], z_t, "ssm", layer, {"start": 0, "stop": m_d_inner})
            xbc_t = b.add_tensor(f"{prefix}.xbc", [T, m_conv_dim], "activation", "X, B, C stream")
            b.node(f"{prefix}.xbc_slice", "slice", "X/B/C slice", [zxbcdt], xbc_t, "ssm", layer, {"start": m_d_inner, "stop": m_d_inner + m_conv_dim})
            dt_t = b.add_tensor(f"{prefix}.dt", [T, m_n_heads], "activation", "Step size Δt")
            b.node(f"{prefix}.dt_slice", "slice", "Δt slice", [zxbcdt], dt_t, "ssm", layer, {"start": m_d_inner + m_conv_dim, "stop": m_in_proj_dim})
            conv_w = b.param(f"backbone.layers.{layer}.mixer.conv1d.weight", [m_conv_dim, 1, m_d_conv])
            xbc_conv = b.add_tensor(f"{prefix}.xbc_conv", [T, m_conv_dim], "activation", "Causal Conv1D")
            b.node(f"{prefix}.conv1d", "conv1d", "Causal Conv1D", [xbc_t], xbc_conv, "ssm", layer, {
                "weight": conv_w, "kernel_size": m_d_conv, "groups": m_conv_dim, "stride": 1, "padding": m_d_conv - 1, "causal": True,
            })
            xbc_act = b.add_tensor(f"{prefix}.xbc_silu", [T, m_conv_dim], "activation", "SiLU(Conv1D)")
            b.node(f"{prefix}.conv_silu", "silu", "SiLU", [xbc_conv], xbc_act, "ssm", layer, {})
            x_ssm = b.add_tensor(f"{prefix}.x", [T, m_d_inner], "activation", "SSM input X")
            b.node(f"{prefix}.x_slice", "slice", "X slice", [xbc_act], x_ssm, "ssm", layer, {"start": 0, "stop": m_d_inner})
            b_ssm = b.add_tensor(f"{prefix}.b", [T, m_n_groups * m_d_state], "activation", "SSM B")
            b.node(f"{prefix}.b_slice", "slice", "B slice", [xbc_act], b_ssm, "ssm", layer, {"start": m_d_inner, "stop": m_d_inner + m_n_groups * m_d_state})
            c_ssm = b.add_tensor(f"{prefix}.c", [T, m_n_groups * m_d_state], "activation", "SSM C")
            b.node(f"{prefix}.c_slice", "slice", "C slice", [xbc_act], c_ssm, "ssm", layer, {"start": m_d_inner + m_n_groups * m_d_state, "stop": m_conv_dim})
            a_log = b.param(f"backbone.layers.{layer}.mixer.A_log", [m_n_heads])
            y_ssm = b.add_tensor(f"{prefix}.ssm_y", [T, m_d_inner], "activation", "SSD scan output Y")
            b.node(f"{prefix}.ssm_scan", "ssm_scan", "SSD selective scan", [x_ssm, b_ssm, c_ssm, dt_t], y_ssm, "ssm", layer, {
                "weight": a_log, "n_heads": m_n_heads, "head_dim": m_head_dim, "d_state": m_d_state, "n_groups": m_n_groups, "chunk_size": 256,
            })
            z_act = b.add_tensor(f"{prefix}.z_silu", [T, m_d_inner], "activation", "SiLU(Z)")
            b.node(f"{prefix}.z_silu_op", "silu", "Gate SiLU", [z_t], z_act, "ssm", layer, {})
            gated_y = b.add_tensor(f"{prefix}.gated", [T, m_d_inner], "activation", "Y × SiLU(Z)")
            b.node(f"{prefix}.gate_mul", "multiply", "Gated Y × Z", [y_ssm, z_act], gated_y, "ssm", layer, {})
            normed_y = b.norm(
                f"{prefix}.gated_norm", "rmsnorm", "Gated RMSNorm", gated_y, m_d_inner,
                f"backbone.layers.{layer}.mixer.norm.weight", "ssm", layer, f"{prefix}.gated_norm_out", epsilon=norm_eps,
            )
            ssm_out = b.linear(
                f"{prefix}.out_proj", "SSM out projection", normed_y, hidden_size, m_d_inner,
                f"backbone.layers.{layer}.mixer.out_proj.weight", "ssm", layer, f"{prefix}.out",
            )
            mid_stream = b.add_tensor(f"{prefix}.ssm_residual", [T, hidden_size], "activation", "SSM block residual")
            b.node(f"{prefix}.ssm_residual_add", res_op, "SSM residual", [residual_id, ssm_out], mid_stream, "ssm", layer, {})
            if not has_ffn:
                prev_out_node = f"{prefix}.ssm_residual_add"
                prev_out_tensor = mid_stream
                last_tensor = mid_stream
                continue
        elif is_mlp_only:
            mid_stream = residual_id
        else:
            pre_attn = b.norm(
                f"{prefix}.pre_attn_norm",
                norm_op,
                f"Pre-attn {'RMSNorm' if use_rmsnorm else 'LayerNorm'}",
                residual_id,
                hidden_size,
                f"model.layers.{layer}.input_layernorm.weight",
                "attention",
                layer,
                f"{prefix}.pre_attn",
                epsilon=norm_eps,
            )

            if q_lora_rank > 0:
                q_a = b.linear(
                    f"{prefix}.wq_a", "Q down-projection", pre_attn, q_lora_rank, hidden_size,
                    f"model.layers.{layer}.self_attn.q_a_proj.weight", "attention", layer, f"{prefix}.q_a"
                )
                q_a_n = b.norm(
                    f"{prefix}.q_norm_a", norm_op, "Q latent RMSNorm", q_a, q_lora_rank,
                    f"model.layers.{layer}.self_attn.q_a_layernorm.weight", "attention", layer, f"{prefix}.q_a_norm",
                    epsilon=norm_eps,
                )
                q = b.linear(
                    f"{prefix}.q_proj", "Q up-projection", q_a_n, q_dim, q_lora_rank,
                    f"model.layers.{layer}.self_attn.q_b_proj.weight", "attention", layer, f"{prefix}.q"
                )
            else:
                q = b.linear(
                    f"{prefix}.q_proj", "Q projection", pre_attn, q_dim, hidden_size,
                    f"model.layers.{layer}.self_attn.q_proj.weight", "attention", layer, f"{prefix}.q"
                )

            q_heads = b.add_tensor(f"{prefix}.q_heads", [num_heads, T, hdim], "activation", "Q heads")
            b.node(f"{prefix}.q_reshape", "reshape_heads", "Q heads", [q], q_heads, "attention", layer, {
                "heads": num_heads, "head_dim": hdim,
            })
            q_cur = q_heads
            if qk_norm:
                q_cur = b.norm(
                    f"{prefix}.q_norm", norm_op, "Q RMSNorm", q_cur, hdim,
                    f"model.layers.{layer}.self_attn.q_norm.weight", "attention", layer, f"{prefix}.q_norm",
                    epsilon=norm_eps, extra_attrs={"heads": num_heads, "head_dim": hdim},
                )
            if layer_uses_rope:
                q_rot = b.add_tensor(f"{prefix}.q_rope", [num_heads, T, hdim], "activation", "Q after RoPE")
                b.node(f"{prefix}.q_rope_op", "rope", "Q RoPE", [q_cur], q_rot, "attention", layer, {
                    "theta": rope_theta, "heads": num_heads, "head_dim": hdim,
                })
                q_cur = q_rot

            if is_shared_kv and v["attention"] in producer_kv_nodes:
                k_heads = b.add_tensor(f"{prefix}.k_cache", [num_kv_heads, T, hdim], "input", "Shared K")
                v_heads = b.add_tensor(f"{prefix}.v_cache", [num_kv_heads, T, hdim], "input", "Shared V")
                b.node(f"{prefix}.k_read", "cache_read", "Shared K", [], k_heads, "attention", layer, {
                    "heads": num_kv_heads, "head_axis": 0, "head_dim": hdim,
                })
                b.node(f"{prefix}.v_read", "cache_read", "Shared V", [], v_heads, "attention", layer, {
                    "heads": num_kv_heads, "head_axis": 0, "head_dim": hdim,
                })
                k_src_node, k_src_tensor, v_src_node, v_src_tensor = producer_kv_nodes[v["attention"]]
                b.edges.append({
                    "from": k_src_node, "to": f"{prefix}.k_read", "tensor": k_src_tensor,
                    "kind": "shared_kv", "representative": True,
                })
                b.edges.append({
                    "from": v_src_node, "to": f"{prefix}.v_read", "tensor": v_src_tensor,
                    "kind": "shared_kv", "representative": True,
                })
                k_cur, v_cur = k_heads, v_heads
            else:
                if kv_lora_rank > 0:
                    kv_a = b.linear(
                        f"{prefix}.wkv_a", "KV down-projection", pre_attn, kv_lora_rank, hidden_size,
                        f"model.layers.{layer}.self_attn.kv_a_proj.weight", "attention", layer, f"{prefix}.kv_a"
                    )
                    kv_a_n = b.norm(
                        f"{prefix}.kv_norm", norm_op, "KV latent RMSNorm", kv_a, kv_lora_rank,
                        f"model.layers.{layer}.self_attn.kv_a_layernorm.weight", "attention", layer, f"{prefix}.kv_a_norm",
                        epsilon=norm_eps,
                    )
                    k_flat = b.linear(
                        f"{prefix}.k_proj", "K up-projection", kv_a_n, kv_dim, kv_lora_rank,
                        f"model.layers.{layer}.self_attn.k_b_proj.weight", "attention", layer, f"{prefix}.k"
                    )
                    v_flat = b.linear(
                        f"{prefix}.v_proj", "V up-projection", kv_a_n, kv_dim, kv_lora_rank,
                        f"model.layers.{layer}.self_attn.v_b_proj.weight", "attention", layer, f"{prefix}.v"
                    )
                else:
                    k_flat = b.linear(
                        f"{prefix}.k_proj", "K projection", pre_attn, kv_dim, hidden_size,
                        f"model.layers.{layer}.self_attn.k_proj.weight", "attention", layer, f"{prefix}.k"
                    )
                    v_flat = b.linear(
                        f"{prefix}.v_proj", "V projection", pre_attn, kv_dim, hidden_size,
                        f"model.layers.{layer}.self_attn.v_proj.weight", "attention", layer, f"{prefix}.v"
                    )
                k_h = b.add_tensor(f"{prefix}.k_heads", [num_kv_heads, T, hdim], "activation", "K heads")
                v_h = b.add_tensor(f"{prefix}.v_heads", [num_kv_heads, T, hdim], "activation", "V heads")
                b.node(f"{prefix}.k_reshape", "reshape_heads", "K heads", [k_flat], k_h, "attention", layer, {
                    "heads": num_kv_heads, "head_dim": hdim,
                })
                b.node(f"{prefix}.v_reshape", "reshape_heads", "V heads", [v_flat], v_h, "attention", layer, {
                    "heads": num_kv_heads, "head_dim": hdim,
                })
                k_cur, v_cur = k_h, v_h
                k_node_id, v_node_id = f"{prefix}.k_reshape", f"{prefix}.v_reshape"
                if qk_norm:
                    k_cur = b.norm(
                        f"{prefix}.k_norm", norm_op, "K RMSNorm", k_cur, hdim,
                        f"model.layers.{layer}.self_attn.k_norm.weight", "attention", layer, f"{prefix}.k_norm",
                        epsilon=norm_eps, extra_attrs={"heads": num_kv_heads, "head_dim": hdim},
                    )
                    k_node_id = f"{prefix}.k_norm"
                if layer_uses_rope:
                    k_rot = b.add_tensor(f"{prefix}.k_rope", [num_kv_heads, T, hdim], "activation", "K after RoPE")
                    b.node(f"{prefix}.k_rope_op", "rope", "K RoPE", [k_cur], k_rot, "attention", layer, {
                        "theta": rope_theta, "heads": num_kv_heads, "head_dim": hdim,
                    })
                    k_cur = k_rot
                    k_node_id = f"{prefix}.k_rope_op"
                if v["kv"] == "producer":
                    producer_kv_nodes[v["attention"]] = (k_node_id, k_cur, v_node_id, v_cur)

            if num_kv_heads < num_heads and num_heads % num_kv_heads == 0:
                groups = num_heads // num_kv_heads
                k_exp = b.add_tensor(f"{prefix}.k_expanded", [num_heads, T, hdim], "activation", "K repeated for GQA")
                v_exp = b.add_tensor(f"{prefix}.v_expanded", [num_heads, T, hdim], "activation", "V repeated for GQA")
                b.node(f"{prefix}.k_repeat", "repeat_kv", "Repeat K heads", [k_cur], k_exp, "attention", layer, {
                    "groups": groups, "heads": num_heads, "head_dim": hdim,
                })
                b.node(f"{prefix}.v_repeat", "repeat_kv", "Repeat V heads", [v_cur], v_exp, "attention", layer, {
                    "groups": groups, "heads": num_heads, "head_dim": hdim,
                })
                k_attn, v_attn = k_exp, v_exp
            else:
                k_attn, v_attn = k_cur, v_cur

            scores = b.add_tensor(f"{prefix}.scores", [num_heads, T, T], "activation", "QK scores")
            b.node(f"{prefix}.qk_dot", "qk_dot", "QKᵀ", [q_cur, k_attn], scores, "attention", layer, {
                "heads": num_heads, "head_dim": hdim,
            })
            scaled = b.add_tensor(f"{prefix}.scores_scaled", [num_heads, T, T], "activation", "Scaled scores")
            b.node(f"{prefix}.scale", "scale", "Scale 1/√d", [scores], scaled, "attention", layer, {
                "factor": 1.0 / (hdim ** 0.5), "head_dim": hdim, "heads": num_heads,
            })
            masked = b.add_tensor(f"{prefix}.scores_masked", [num_heads, T, T], "activation", "Masked scores")
            b.node(
                f"{prefix}.mask", "causal_mask",
                f"Sliding mask ({sliding_window})" if (is_sliding and sliding_window) else "Causal mask",
                [scaled], masked, "attention", layer,
                {"sliding_window": sliding_window if is_sliding else None, "heads": num_heads},
            )
            probs = b.add_tensor(f"{prefix}.probs", [num_heads, T, T], "activation", "Attention probabilities")
            b.node(f"{prefix}.softmax", "softmax", "Attention softmax", [masked], probs, "attention", layer, {
                "axis": -1, "heads": num_heads,
            })
            weighted = b.add_tensor(f"{prefix}.weighted", [num_heads, T, hdim], "activation", "Weighted values")
            b.node(f"{prefix}.weighted_values", "weighted_values", "A · V", [probs, v_attn], weighted, "attention", layer, {
                "heads": num_heads, "head_dim": hdim,
            })
            concat = b.add_tensor(f"{prefix}.concat", [T, q_dim], "activation", "Concatenated heads")
            b.node(f"{prefix}.concat_heads", "concat_heads", "Concat heads", [weighted], concat, "attention", layer, {
                "heads": num_heads, "head_dim": hdim,
            })
            attn_out = b.linear(
                f"{prefix}.o_proj", "Attn output", concat, hidden_size, q_dim,
                f"model.layers.{layer}.self_attn.o_proj.weight", "attention", layer, f"{prefix}.attn_out"
            )
            attn_branch = attn_out
            if sandwich_norm:
                attn_branch = b.norm(
                    f"{prefix}.post_attn_norm", norm_op, "Post-attn RMSNorm", attn_out, hidden_size,
                    f"model.layers.{layer}.post_attention_layernorm.weight", "attention", layer, f"{prefix}.post_attn",
                    epsilon=norm_eps,
                )
            attn_res = b.add_tensor(f"{prefix}.attn_residual", [T, hidden_size], "activation", "Attention residual")
            b.node(f"{prefix}.attn_residual_add", res_op, res_attn_label, [residual_id, attn_branch],
                   attn_res, "attention", layer, {})

            mid_stream = attn_res
            if ple_dim > 0:
                ple = b.add_tensor(f"{prefix}.ple", [T, hidden_size], "activation", "Per-layer embedding injection")
                b.node(f"{prefix}.ple_inject", "per_layer_embedding", "PLE inject", [attn_res], ple, "attention", layer, {
                    "per_layer_dim": ple_dim, "num_layers": num_layers,
                })
                mid_stream = ple

            if not has_ffn:
                prev_out_node = f"{prefix}.ple_inject" if ple_dim > 0 else f"{prefix}.attn_residual_add"
                prev_out_tensor = mid_stream
                last_tensor = mid_stream
                continue

        pre_ffn = b.norm(
            f"{prefix}.pre_ffn_norm", norm_op, f"Pre-FFN {'RMSNorm' if use_rmsnorm else 'LayerNorm'}",
            mid_stream, hidden_size,
            f"model.layers.{layer}.{'pre_feedforward_layernorm' if sandwich_norm else 'post_attention_layernorm'}.weight",
            "mlp", layer, f"{prefix}.pre_ffn", epsilon=norm_eps,
        )

        if is_moe_layer:
            router_logits = b.linear(
                f"{prefix}.moe_gate", "MoE router", pre_ffn, num_experts, hidden_size,
                f"model.layers.{layer}.block_sparse_moe.gate.weight", "mlp", layer, f"{prefix}.moe_logits"
            )
            route = b.add_tensor(f"{prefix}.moe_route", [T, experts_per_tok], "activation", f"Top-{experts_per_tok} weights")
            b.node(f"{prefix}.route", "topk", f"Top-{experts_per_tok} router", [router_logits], route, "mlp", layer, {
                "experts": num_experts, "top_k": experts_per_tok,
            })
            routed = b.add_tensor(f"{prefix}.moe_routed", [T, hidden_size], "activation", "Routed experts output")
            moe_act_name = (
                "ReLU²-GLU" if (gated_mlp and act_op == "relu2")
                else ("GeGLU" if (gated_mlp and act_op == "gelu") else ("SwiGLU" if gated_mlp else act_label))
            )
            moe_attrs: dict[str, Any] = {
                "experts": num_experts,
                "active": experts_per_tok,
                "expert_dim": moe_inter,
                "activation": moe_act_name,
            }
            if latent_moe_dim > 0:
                moe_attrs["latent_dim"] = latent_moe_dim
            b.node(f"{prefix}.experts", "moe_experts", f"{num_experts} {act_label} experts · top-{experts_per_tok}",
                   [pre_ffn, route], routed, "mlp", layer, moe_attrs)
            if shared_experts > 0:
                if shared_is_gated:
                    sg = b.linear(f"{prefix}.shared_gate", "Shared expert gate", pre_ffn, shared_inter, hidden_size,
                                  f"model.layers.{layer}.mlp.shared_expert.gate_proj.weight", "mlp", layer, f"{prefix}.shared_gate")
                    su = b.linear(f"{prefix}.shared_up", "Shared expert up", pre_ffn, shared_inter, hidden_size,
                                  f"model.layers.{layer}.mlp.shared_expert.up_proj.weight", "mlp", layer, f"{prefix}.shared_up")
                    if act_op == "silu":
                        sa = b.add_tensor(f"{prefix}.shared_act", [T, shared_inter], "activation", f"{act_label}(gate) × up")
                        b.node(f"{prefix}.shared_act", "swiglu", f"{act_label}(gate) × up", [sg, su], sa, "mlp", layer, {})
                    else:
                        sg_act = b.add_tensor(f"{prefix}.shared_gate_act", [T, shared_inter], "activation", f"{act_label}(gate)")
                        b.node(f"{prefix}.shared_act_op", act_op, f"Shared {act_label}", [sg], sg_act, "mlp", layer, {})
                        sa = b.add_tensor(f"{prefix}.shared_act", [T, shared_inter], "activation", f"{act_label}(gate) × up")
                        b.node(f"{prefix}.shared_act_mul", "multiply", "Shared gate × up", [sg_act, su], sa, "mlp", layer, {})
                else:
                    su = b.linear(f"{prefix}.shared_up", "Shared expert up", pre_ffn, shared_inter, hidden_size,
                                  f"model.layers.{layer}.mlp.shared_expert.up_proj.weight", "mlp", layer, f"{prefix}.shared_up")
                    sa = b.add_tensor(f"{prefix}.shared_act", [T, shared_inter], "activation", act_label)
                    b.node(f"{prefix}.shared_act_op", act_op, act_label, [su], sa, "mlp", layer, {})
                sd = b.linear(f"{prefix}.shared_down", "Shared expert down", sa, hidden_size, shared_inter,
                              f"model.layers.{layer}.mlp.shared_expert.down_proj.weight", "mlp", layer, f"{prefix}.shared_down")
                ffn_out = b.add_tensor(f"{prefix}.moe_out", [T, hidden_size], "activation", "MoE output")
                b.node(f"{prefix}.moe_add", "add", "Routed + shared", [routed, sd], ffn_out, "mlp", layer, {})
            else:
                ffn_out = routed
        elif gated_mlp:
            gate = b.linear(
                f"{prefix}.gate_proj", "Gate projection", pre_ffn, layer_dense_inter, hidden_size,
                f"model.layers.{layer}.mlp.gate_proj.weight", "mlp", layer, f"{prefix}.gate"
            )
            up = b.linear(
                f"{prefix}.up_proj", "Up projection", pre_ffn, layer_dense_inter, hidden_size,
                f"model.layers.{layer}.mlp.up_proj.weight", "mlp", layer, f"{prefix}.up"
            )
            act_t = b.add_tensor(f"{prefix}.act", [T, layer_dense_inter], "activation", f"{act_label}(gate)")
            b.node(f"{prefix}.act_op", act_op, act_label, [gate], act_t, "mlp", layer, {})
            fused = b.add_tensor(f"{prefix}.fused", [T, layer_dense_inter], "activation", f"{act_label}(gate) × up")
            b.node(f"{prefix}.multiply", "multiply", "Gate × up", [act_t, up], fused, "mlp", layer, {})
            ffn_out = b.linear(
                f"{prefix}.down_proj", "Down projection", fused, hidden_size, layer_dense_inter,
                f"model.layers.{layer}.mlp.down_proj.weight", "mlp", layer, f"{prefix}.down"
            )
        else:
            up = b.linear(
                f"{prefix}.fc_in", "MLP up", pre_ffn, layer_dense_inter, hidden_size,
                f"model.layers.{layer}.mlp.c_fc.weight", "mlp", layer, f"{prefix}.fc_in"
            )
            act_t = b.add_tensor(f"{prefix}.act", [T, layer_dense_inter], "activation", act_label)
            b.node(f"{prefix}.act_op", act_op, act_label, [up], act_t, "mlp", layer, {})
            ffn_out = b.linear(
                f"{prefix}.fc_out", "MLP down", act_t, hidden_size, layer_dense_inter,
                f"model.layers.{layer}.mlp.c_proj.weight", "mlp", layer, f"{prefix}.fc_out"
            )

        ffn_branch = ffn_out
        if sandwich_norm:
            ffn_branch = b.norm(
                f"{prefix}.post_ffn_norm", norm_op, "Post-FFN RMSNorm", ffn_out, hidden_size,
                f"model.layers.{layer}.post_feedforward_layernorm.weight", "mlp", layer, f"{prefix}.post_ffn",
                epsilon=norm_eps,
            )
        ffn_res = b.add_tensor(f"{prefix}.ffn_residual", [T, hidden_size], "activation", "FFN residual")
        b.node(f"{prefix}.ffn_residual_add", res_op, res_ffn_label, [mid_stream, ffn_branch],
               ffn_res, "mlp", layer, {})

        prev_out_node = f"{prefix}.ffn_residual_add"
        prev_out_tensor = ffn_res
        last_tensor = ffn_res

    final_norm = b.norm(
        "final.norm", norm_op, f"Final {'RMSNorm' if use_rmsnorm else 'LayerNorm'}",
        last_tensor, hidden_size, "model.norm.weight", "output", -1, "final.norm.out", epsilon=norm_eps,
    )
    lm_weight_name = "model.embed_tokens.weight" if tie_embeddings else "lm_head.weight"
    logits = b.linear(
        "final.lm_head", "LM head", final_norm, vocab_size, hidden_size,
        lm_weight_name, "output", -1, "final.logits", extra_attrs={"tied": tie_embeddings},
    )
    if softcap:
        capped = b.add_tensor("final.logits_capped", [T, vocab_size], "activation", "Softcapped logits")
        b.node("final.softcap", "softcap", "Logit softcap", [logits], capped, "output", -1, {
            "softcap": softcap, "formula": f"tanh(x / {softcap}) * {softcap}",
        })

    pretty_name = repo_id.split("/")[-1]
    layer_labels = {str(v["layer"]): v["label"] for v in variants}
    layer_details = {
        str(v["layer"]): {
            "attention": v["attention"],
            "kv": v["kv"],
            "ffn": v["ffn"],
            **({"dense": v["ffn"] == "dense"} if is_moe else {}),
            "engram": False,
        }
        for v in variants
    }
    model_cfg: dict[str, Any] = {
        "model_type": model_type,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "global_head_dim": global_head_dim,
        "intermediate_size": intermediate_size,
        "vocab_size": vocab_size,
        "sliding_window": sliding_window,
        "num_kv_shared_layers": num_kv_shared,
        "n_routed_experts": num_experts,
        "num_experts_per_tok": experts_per_tok,
        "tie_word_embeddings": tie_embeddings,
        "hidden_act": act_op,
    }
    if global_every_n:
        model_cfg["global_attention_every_n_layers"] = global_every_n
    if global_nope:
        model_cfg["global_nope"] = True
    if raw_max_pos:
        model_cfg["max_position_embeddings"] = int(raw_max_pos)
    model_cfg["uses_rope"] = bool(uses_rope)
    if uses_rope:
        model_cfg["rope_theta"] = float(rope_theta)
        if isinstance(rp_full, dict) and rp_full.get("rope_theta"):
            try:
                g_theta = float(rp_full["rope_theta"])
                if g_theta != float(rope_theta):
                    model_cfg["rope_theta_global"] = g_theta
            except (TypeError, ValueError):
                pass
        p_rot = _pick(cfg, "partial_rotary_factor")[0]
        if p_rot is None and isinstance(rp_full, dict):
            p_rot = rp_full.get("partial_rotary_factor")
        if p_rot is None and isinstance(rp_dict, dict):
            p_rot = rp_dict.get("partial_rotary_factor")
        if isinstance(p_rot, (int, float)) and float(p_rot) > 0:
            model_cfg["partial_rotary_factor"] = float(p_rot)
        rs_raw = cfg.get("rope_scaling")
        if not isinstance(rs_raw, dict) and isinstance(rp_full, dict) and rp_full.get("factor"):
            rs_raw = rp_full
        if isinstance(rs_raw, dict):
            rs_compact: dict[str, Any] = {}
            r_type = rs_raw.get("type") or rs_raw.get("rope_type")
            if r_type:
                rs_compact["type"] = str(r_type)
            if isinstance(rs_raw.get("factor"), (int, float)):
                rs_compact["factor"] = float(rs_raw["factor"])
            if isinstance(rs_raw.get("original_max_position_embeddings"), (int, float)):
                rs_compact["original_max_position_embeddings"] = int(rs_raw["original_max_position_embeddings"])
            if rs_compact:
                model_cfg["rope_scaling"] = rs_compact
    if qk_norm:
        model_cfg["qk_norm"] = True
    if first_k_dense > 0:
        model_cfg["first_k_dense_replace"] = first_k_dense
    if first_dense_inter_raw is not None or (first_k_dense > 0 and dense_intermediate_size != intermediate_size):
        model_cfg["first_dense_intermediate_size"] = dense_intermediate_size
    elif dense_inter_raw is not None:
        model_cfg["dense_intermediate_size"] = dense_intermediate_size
    if is_moe:
        model_cfg["num_experts"] = num_experts
        model_cfg["moe_intermediate_size"] = moe_inter
    if shared_experts > 0:
        model_cfg["n_shared_experts"] = shared_experts
    if latent_moe_dim > 0:
        model_cfg["latent_moe_dim"] = latent_moe_dim
    if q_lora_rank > 0:
        model_cfg["q_lora_rank"] = q_lora_rank
    if kv_lora_rank > 0:
        model_cfg["kv_lora_rank"] = kv_lora_rank
    model_cfg.update(extra_cfg_meta)

    layer_map_title = (
        f"{num_layers}-layer forward order ({global_every_n - 1}:1 "
        f"{f'SWA-{sliding_window}' if sliding_window else 'Sliding'} + {'Global NoPE' if global_nope else 'Full'})"
        if (global_every_n and global_every_n > 1)
        else f"{num_layers}-layer forward order"
    )

    if global_every_n and global_every_n > 1:
        swa_part = f"SWA-{sliding_window} RoPE" if (sliding_window and uses_rope) else (f"SWA-{sliding_window}" if sliding_window else "Sliding")
        glob_part = "Global NoPE" if global_nope else "Full"
        line1 = f"{num_layers} layers ({global_every_n - 1}:1 {swa_part} + {glob_part}) · {num_heads} Q / {num_kv_heads} KV heads"
    elif any(s["attention"] == "ssm" for s in schedule):
        ssm_cnt = sum(1 for s in schedule if s["attention"] == "ssm")
        attn_cnt = sum(1 for s in schedule if s["attention"] in ("full", "sliding"))
        line1 = f"{num_layers} hybrid layers ({ssm_cnt} SSM · {attn_cnt} Attn) · {num_heads} Q / {num_kv_heads} KV heads"
    else:
        line1 = f"{num_layers} layers · {num_heads} Q / {num_kv_heads} KV heads (head_dim {head_dim})"

    if is_moe:
        dense_part = (
            f"L1 Dense {dense_intermediate_size:,} · L2–{num_layers} "
            if first_k_dense == 1
            else (f"L1–{first_k_dense} Dense {dense_intermediate_size:,} · L{first_k_dense + 1}–{num_layers} " if first_k_dense > 1 else "")
        )
        shared_part = f" + {shared_experts} shared" if shared_experts else ""
        line2 = f"hidden {hidden_size:,} · {dense_part}MoE: {num_experts} {act_label} experts (top-{experts_per_tok}{shared_part})"
    else:
        line2 = f"hidden {hidden_size:,} · FFN {dense_intermediate_size:,} ({'gated ' if gated_mlp else ''}{act_label}) · vocab {vocab_size:,}"

    traits: list[str] = []
    if vision_cfg:
        traits.append("Vision ViT")
    if audio_cfg:
        traits.append("Audio Conformer")
    if use_gated_residual:
        traits.append("Gated residuals")
    if qk_norm:
        traits.append("QK RMSNorm")
    if q_lora_rank or kv_lora_rank:
        traits.append("MLA")
    if num_kv_shared:
        traits.append(f"{num_kv_shared} shared-KV")
    if raw_max_pos:
        traits.append(f"{_format_ctx_len(int(raw_max_pos))} context")
    if is_moe:
        traits.append(f"vocab {vocab_size:,}")
    elif not traits:
        traits.append("RoPE" if uses_rope else "Learned pos emb")
        traits.append(f"{'RMSNorm' if use_rmsnorm else 'LayerNorm'}")
    card_lines = [line1, line2, " · ".join(traits[:4])]

    skeleton: dict[str, Any] = {
        "schema_version": "0.1.0",
        "format": "llm-dataflow-skeleton",
        "mode": "structure",
        "model": {
            "id": re.sub(r"[^a-zA-Z0-9._-]+", "-", repo_id.lower()),
            "name": pretty_name,
            "architecture": arch_name,
            "config": model_cfg,
            "layer_mode": "representative" if use_representative else "full",
            "layer_labels": layer_labels,
            "layer_schedule": schedule if use_representative else None,
            "layer_details": layer_details if use_representative else None,
            "layer_map_title": layer_map_title,
            "layer_map_subtitle": " · ".join(motifs[:3]),
            "card_lines": card_lines,
            "precision": str(cfg.get("torch_dtype") or raw_config.get("torch_dtype") or "float32"),
            "batch_size": 1,
            "sequence_length": T,
            "source": {
                "huggingface_repo": repo_id,
                "huggingface_url": f"https://huggingface.co/{repo_id}",
                "revision": revision,
                "files_read": files_read or ["config.json"],
                "generated_by": "generate_from_hf.py",
            },
        },
        "input": {
            "prompt": "",
            "tokens": [0] * T_text,
            "positions": list(range(T)),
            "batch_size": 1,
            "sequence_length": T,
        },
        "graph": {"nodes": b.nodes, "edges": b.edges},
        "tensors": b.tensors,
        "notes": {
            "mode": "structure-only",
            "desc": f"Generated statically from Hugging Face `{repo_id}` config.json via Python (`generate_from_hf.py`).",
            "layer_count": num_layers,
        },
    }
    if not use_representative:
        skeleton["model"].pop("layer_schedule", None)
        skeleton["model"].pop("layer_details", None)

    auto_map_warning = _detect_auto_map_warning(raw_config, model_type, hf_weight_keys, hf_weight_shapes)
    return _finalize_result(
        skeleton, trace, variants, b, use_representative, hf_weight_shapes, hf_weight_keys, auto_map_warning
    )


def _fetch_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "llm-visualizer-skeleton-gen/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a static skeleton JSON from a Hugging Face model URL.")
    parser.add_argument("url", help="Hugging Face URL or repo ID (e.g. meta-llama/Llama-3.1-8B)")
    parser.add_argument("-o", "--output", help="Output JSON path (defaults to stdout)")
    parser.add_argument("--seq-len", type=int, default=8, help="Representative sequence length T (default: 8)")
    args = parser.parse_args()

    repo_id, revision = parse_hf_url(args.url)
    cfg_url = f"https://huggingface.co/{repo_id}/resolve/{revision}/config.json"
    print(f"Fetching {cfg_url} ...", file=sys.stderr)
    raw_cfg = _fetch_json(cfg_url)

    files_read = ["config.json"]
    weight_keys: list[str] | None = None
    weight_shapes: dict[str, list[int]] | None = None
    try:
        idx_url = f"https://huggingface.co/{repo_id}/resolve/{revision}/model.safetensors.index.json"
        idx_json = _fetch_json(idx_url)
        if isinstance(idx_json, dict) and isinstance(idx_json.get("weight_map"), dict):
            weight_keys = list(idx_json["weight_map"].keys())
            files_read.append("model.safetensors.index.json")
        if isinstance(idx_json, dict) and isinstance(idx_json.get("weight_shapes"), dict):
            weight_shapes = idx_json["weight_shapes"]
    except Exception:
        pass

    result = build_skeleton_from_hf_data(
        repo_id=repo_id,
        raw_config=raw_cfg,
        revision=revision,
        seq_len=args.seq_len,
        hf_weight_shapes=weight_shapes,
        hf_weight_keys=weight_keys,
        files_read=files_read,
    )
    for item in result["trace"]:
        print(f"  [{item['step']}] {item['title']}: {item['detail']}", file=sys.stderr)

    text = json.dumps(result["skeleton"], indent=2) + "\n"
    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"Wrote {out_path}", file=sys.stderr)
    else:
        print(text)
    return 0 if result["verification"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
