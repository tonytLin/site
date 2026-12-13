#!/usr/bin/env python3
"""Comprehensive static architecture and data-flow verifier for LLM skeletons.

Verifies:
1. Graph & edge integrity (canonical edges, unique producers, weight refs, DAG)
2. Data-flow reachability & dead-end detection (no orphaned or unconsumed ops)
3. Mathematical tensor shape propagation at every operation & cross-layer edge
4. Model config & layer-schedule consistency
5. Optional cross-check against Hugging Face checkpoint weight shapes
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from collections import deque
from typing import Any

_HERE = pathlib.Path(__file__).resolve()
ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else _HERE.parent
SKELETONS = ROOT / "tools/llm/assets/skeletons"
KINDS = {"data", "residual", "shared_kv"}


def _shape(tensors: dict[str, dict], tid: str | None) -> list[int] | None:
    if not tid or tid not in tensors:
        return None
    s = tensors[tid].get("shape")
    return list(s) if isinstance(s, list) else None


def _pair(val: Any, default: int = 1) -> tuple[int, int]:
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return int(val[0]), int(val[1])
    if isinstance(val, int):
        return val, val
    return default, default


def _check_op_shapes(
    node: dict[str, Any],
    tensors: dict[str, dict],
) -> tuple[list[str], list[str]]:
    """Verify mathematical input -> output tensor shape rules for a single node."""
    errors: list[str] = []
    warnings: list[str] = []
    nid = node.get("id", "<unnamed>")
    op = node.get("op", "")
    attrs = node.get("attrs") or {}
    in_ids = node.get("inputs") or []
    in_shapes = [_shape(tensors, i) for i in in_ids]
    out_shape = _shape(tensors, node.get("output"))
    w_id = attrs.get("weight")
    w_shape = _shape(tensors, w_id) if w_id else None

    if out_shape is None:
        errors.append(f"{nid} ({op}): missing output tensor shape")
        return errors, warnings

    if any(s is None for s in in_shapes):
        errors.append(f"{nid} ({op}): one or more input tensors lack a shape")
        return errors, warnings

    if op == "embedding_lookup":
        if len(in_shapes) >= 1 and w_shape and len(w_shape) == 2:
            expected = list(in_shapes[0]) + [w_shape[1]]
            if out_shape != expected:
                errors.append(f"{nid} (embedding_lookup): expected {expected} from in={in_shapes[0]} & W={w_shape}, got {out_shape}")

    elif op == "linear":
        if len(in_shapes) >= 1 and w_shape:
            x = in_shapes[0]
            groups = attrs.get("groups")
            if groups and len(x) >= 2 and x[-2] == groups:
                # Grouped linear: x=[..., G, K], W=[G*N, K] or [G, N, K] -> out=[..., G, N]
                if len(w_shape) == 2:
                    in_f = w_shape[1]
                    out_f = w_shape[0] // groups
                elif len(w_shape) == 3:
                    in_f = w_shape[2]
                    out_f = w_shape[1]
                else:
                    errors.append(f"{nid} (grouped linear): unexpected weight rank {w_shape}")
                    return errors, warnings
                if x[-1] != in_f:
                    errors.append(f"{nid} (grouped linear): input dim {x[-1]} != weight in_features {in_f}")
                expected = x[:-1] + [out_f]
                if out_shape != expected:
                    errors.append(f"{nid} (grouped linear): expected {expected}, got {out_shape}")
            elif len(w_shape) == 2:
                out_f, in_f = w_shape
                if x[-1] != in_f:
                    errors.append(f"{nid} (linear): input last dim {x[-1]} != W in_features {in_f} (in={x}, W={w_shape})")
                expected = x[:-1] + [out_f]
                if out_shape != expected:
                    errors.append(f"{nid} (linear): expected {expected} from in={x} @ W^T({w_shape}), got {out_shape}")

    elif op in ("rmsnorm", "layernorm"):
        if len(in_shapes) >= 1:
            x = in_shapes[0]
            if out_shape != x:
                errors.append(f"{nid} ({op}): output {out_shape} != input {x}")
            if w_shape and w_shape != [x[-1]]:
                errors.append(f"{nid} ({op}): weight {w_shape} does not match last dim {x[-1]}")

    elif op == "slice":
        if len(in_shapes) >= 1:
            x = in_shapes[0]
            if out_shape[:-1] != x[:-1]:
                errors.append(f"{nid} (slice): leading dims {out_shape[:-1]} != {x[:-1]}")
            start, stop = attrs.get("start"), attrs.get("stop")
            if isinstance(start, int) and isinstance(stop, int) and out_shape[-1] != (stop - start):
                errors.append(f"{nid} (slice): channel width {out_shape[-1]} != stop-start ({stop - start})")

    elif op == "reshape_heads":
        if len(in_shapes) >= 1:
            x = in_shapes[0]
            if math.prod(x) != math.prod(out_shape):
                errors.append(f"{nid} (reshape_heads): element count {math.prod(x)} != {math.prod(out_shape)} ({x} -> {out_shape})")
            heads, head_dim = attrs.get("heads"), attrs.get("head_dim")
            if isinstance(heads, int) and isinstance(head_dim, int):
                if len(out_shape) != 3 or out_shape[0] != heads or out_shape[2] != head_dim:
                    errors.append(f"{nid} (reshape_heads): expected [{heads}, T, {head_dim}], got {out_shape}")

    elif op == "repeat_kv":
        if len(in_shapes) >= 1:
            x = in_shapes[0]
            groups = attrs.get("groups")
            if len(x) == 3 and len(out_shape) == 3:
                if x[1:] != out_shape[1:]:
                    errors.append(f"{nid} (repeat_kv): trailing dims {x[1:]} != {out_shape[1:]}")
                if isinstance(groups, int) and out_shape[0] != x[0] * groups:
                    errors.append(f"{nid} (repeat_kv): heads {out_shape[0]} != {x[0]} * {groups}")

    elif op == "qk_dot":
        if len(in_shapes) >= 2:
            q, k = in_shapes[0], in_shapes[1]
            if len(q) == 3 and len(k) == 3:
                if q[0] != k[0] or q[2] != k[2]:
                    errors.append(f"{nid} (qk_dot): incompatible Q={q} and K={k}")
                expected = [q[0], q[1], k[1]]
                if out_shape != expected:
                    errors.append(f"{nid} (qk_dot): expected {expected}, got {out_shape}")
            elif len(q) == 3 and len(k) == 2:
                if q[2] != k[1]:
                    errors.append(f"{nid} (qk_dot): head dim mismatch Q={q} vs K={k}")
                expected = [q[0], q[1], k[0]]
                if out_shape != expected:
                    errors.append(f"{nid} (qk_dot): expected {expected}, got {out_shape}")

    elif op == "sparse_attention":
        if len(in_shapes) >= 2:
            q, kv = in_shapes[0], in_shapes[1]
            if len(q) == 3 and len(kv) == 2:
                if q[2] != kv[1]:
                    errors.append(f"{nid} (sparse_attention): head dim {q[2]} != KV dim {kv[1]}")
                expected = [q[0], q[1], kv[0]]
                if out_shape != expected:
                    errors.append(f"{nid} (sparse_attention): expected {expected}, got {out_shape}")

    elif op == "weighted_values":
        if len(in_shapes) >= 2:
            a, v = in_shapes[0], in_shapes[1]
            if len(a) == 3 and len(v) == 3:
                if a[0] != v[0] or a[2] != v[1]:
                    errors.append(f"{nid} (weighted_values): incompatible A={a} and V={v}")
                expected = [a[0], a[1], v[2]]
                if out_shape != expected:
                    errors.append(f"{nid} (weighted_values): expected {expected}, got {out_shape}")
            elif len(a) == 3 and len(v) == 2:
                if a[2] != v[0]:
                    errors.append(f"{nid} (weighted_values): seq length mismatch A={a} vs V={v}")
                expected = [a[0], a[1], v[1]]
                if out_shape != expected:
                    errors.append(f"{nid} (weighted_values): expected {expected}, got {out_shape}")

    elif op in ("concat_heads", "reshape_groups"):
        if len(in_shapes) >= 1:
            x = in_shapes[0]
            if math.prod(x) != math.prod(out_shape):
                errors.append(f"{nid} ({op}): element count {math.prod(x)} != {math.prod(out_shape)} ({x} -> {out_shape})")

    elif op in ("scale", "causal_mask", "softmax", "gelu", "silu", "relu", "relu2", "sigmoid", "tanh", "softcap", "rope", "per_layer_embedding", "loop_blend"):
        if len(in_shapes) >= 1 and out_shape != in_shapes[0]:
            errors.append(f"{nid} ({op}): output {out_shape} != input {in_shapes[0]}")

    elif op in ("add", "residual_add", "gated_residual", "multiply", "swiglu"):
        if len(in_shapes) >= 2:
            if in_shapes[0] != in_shapes[1]:
                errors.append(f"{nid} ({op}): mismatched operand shapes {in_shapes[0]} vs {in_shapes[1]}")
            if out_shape != in_shapes[0]:
                errors.append(f"{nid} ({op}): output {out_shape} != operand {in_shapes[0]}")

    elif op == "concat_kv":
        if in_shapes:
            total_t = sum(s[0] for s in in_shapes)
            dims = {tuple(s[1:]) for s in in_shapes}
            if len(dims) != 1:
                errors.append(f"{nid} (concat_kv): trailing dims mismatch across {in_shapes}")
            else:
                expected = [total_t] + list(next(iter(dims)))
                if out_shape != expected:
                    errors.append(f"{nid} (concat_kv): expected {expected}, got {out_shape}")

    elif op == "compress_pool":
        if len(in_shapes) >= 2:
            ratio = attrs.get("compress_ratio")
            if in_shapes[0] != in_shapes[1]:
                errors.append(f"{nid} (compress_pool): value {in_shapes[0]} != gate {in_shapes[1]}")
            if isinstance(ratio, int) and ratio > 0:
                expected = [in_shapes[0][0] // ratio] + in_shapes[0][1:]
                if out_shape != expected:
                    errors.append(f"{nid} (compress_pool): expected {expected}, got {out_shape}")

    elif op == "expand_copies":
        if len(in_shapes) >= 1:
            copies = attrs.get("copies")
            if isinstance(copies, int):
                expected = [in_shapes[0][0], copies, in_shapes[0][1]]
                if out_shape != expected:
                    errors.append(f"{nid} (expand_copies): expected {expected}, got {out_shape}")

    elif op == "hc_pre":
        if len(in_shapes) >= 1 and len(in_shapes[0]) == 3:
            expected = [in_shapes[0][0], in_shapes[0][2]]
            if out_shape != expected:
                errors.append(f"{nid} (hc_pre): expected {expected}, got {out_shape}")

    elif op == "hc_post":
        if len(in_shapes) >= 2:
            if out_shape != in_shapes[1]:
                errors.append(f"{nid} (hc_post): output {out_shape} != residual stream {in_shapes[1]}")
            if in_shapes[0][0] != in_shapes[1][0] or in_shapes[0][-1] != in_shapes[1][-1]:
                errors.append(f"{nid} (hc_post): sublayer {in_shapes[0]} incompatible with stream {in_shapes[1]}")

    elif op in ("topk", "lookahead_index"):
        k = attrs.get("top_k") or attrs.get("topk")
        if isinstance(k, int) and out_shape[-1] != k:
            errors.append(f"{nid} ({op}): trailing dim {out_shape[-1]} != k={k}")

    elif op == "delta_scan":
        if len(in_shapes) >= 3:
            if out_shape != in_shapes[0]:
                errors.append(f"{nid} (delta_scan): output {out_shape} != query shape {in_shapes[0]}")
            if in_shapes[1] != in_shapes[0] or in_shapes[2] != in_shapes[0]:
                errors.append(f"{nid} (delta_scan): mismatched Q/K/V shapes {in_shapes[:3]}")

    elif op == "moe_experts":
        if len(in_shapes) >= 2:
            if out_shape != in_shapes[0]:
                errors.append(f"{nid} (moe_experts): output {out_shape} != hidden input {in_shapes[0]}")
            if in_shapes[1][0] != in_shapes[0][0]:
                errors.append(f"{nid} (moe_experts): routing tokens {in_shapes[1][0]} != input tokens {in_shapes[0][0]}")

    elif op == "engram_lookup":
        if len(in_shapes) >= 1:
            expected = [in_shapes[0][0], in_shapes[0][-1]]
            if out_shape != expected:
                errors.append(f"{nid} (engram_lookup): expected {expected}, got {out_shape}")

    elif op == "engram_add":
        if len(in_shapes) >= 2:
            if out_shape != in_shapes[0]:
                errors.append(f"{nid} (engram_add): output {out_shape} != residual {in_shapes[0]}")
            if in_shapes[1] != [in_shapes[0][0], in_shapes[0][-1]]:
                errors.append(f"{nid} (engram_add): engram value {in_shapes[1]} incompatible with residual {in_shapes[0]}")

    elif op == "argmax":
        if len(in_shapes) >= 1 and out_shape != in_shapes[0][:-1]:
            errors.append(f"{nid} (argmax): expected {in_shapes[0][:-1]}, got {out_shape}")

    elif op == "patch_embed":
        if len(in_shapes) >= 1 and w_shape:
            x = in_shapes[0]
            if len(w_shape) == 4 and len(x) == 3:
                out_c, in_c, kh, kw = w_shape
                if x[0] != in_c:
                    errors.append(f"{nid} (patch_embed): input channels {x[0]} != weight in_channels {in_c}")
                sh, sw = _pair(attrs.get("stride") or attrs.get("patch_size"), kh)
                ph, pw = _pair(attrs.get("padding"), 0)
                h_out = (x[1] + 2 * ph - kh) // sh + 1
                w_out = (x[2] + 2 * pw - kw) // sw + 1
                expected_seq = [h_out * w_out, out_c]
                expected_3d = [out_c, h_out, w_out]
                if out_shape != expected_seq and out_shape != expected_3d:
                    errors.append(
                        f"{nid} (patch_embed): expected {expected_seq} (or {expected_3d}) "
                        f"from in={x} & W={w_shape}, got {out_shape}"
                    )
            elif len(w_shape) == 2 and len(x) == 2:
                out_f, in_f = w_shape
                if x[1] != in_f:
                    errors.append(f"{nid} (patch_embed): patch dim {x[1]} != weight in_features {in_f}")
                expected = [x[0], out_f]
                if out_shape != expected:
                    errors.append(f"{nid} (patch_embed): expected {expected}, got {out_shape}")

    elif op == "conv2d":
        if len(in_shapes) >= 1 and w_shape and len(w_shape) == 4 and len(in_shapes[0]) == 3:
            x = in_shapes[0]
            out_c, in_c_g, kh, kw = w_shape
            groups = int(attrs.get("groups") or 1)
            if x[0] % groups != 0 or x[0] // groups != in_c_g:
                errors.append(
                    f"{nid} (conv2d): input channels {x[0]} incompatible with weight {w_shape} (groups={groups})"
                )
            sh, sw = _pair(attrs.get("stride"), 1)
            ph, pw = _pair(attrs.get("padding"), 0)
            dh, dw = _pair(attrs.get("dilation"), 1)
            h_out = (x[1] + 2 * ph - dh * (kh - 1) - 1) // sh + 1
            w_out = (x[2] + 2 * pw - dw * (kw - 1) - 1) // sw + 1
            expected_3d = [out_c, h_out, w_out]
            expected_seq = [h_out * w_out, out_c]
            if attrs.get("flatten"):
                if out_shape != expected_seq:
                    errors.append(f"{nid} (conv2d): expected flattened {expected_seq}, got {out_shape}")
            elif out_shape != expected_3d:
                errors.append(f"{nid} (conv2d): expected {expected_3d} from in={x} & W={w_shape}, got {out_shape}")

    elif op in ("conv1d", "depthwise_conv"):
        if len(in_shapes) >= 1 and w_shape and len(w_shape) == 3 and len(in_shapes[0]) == 2:
            x = in_shapes[0]
            out_c, in_c_g, k = w_shape
            layout = attrs.get("layout", "TC")
            t_in, c_in = (x[1], x[0]) if layout == "CT" else (x[0], x[1])
            groups = int(attrs.get("groups") or (c_in if op == "depthwise_conv" else 1))
            if op == "depthwise_conv" and (groups != c_in or out_c != c_in or in_c_g != 1):
                errors.append(
                    f"{nid} (depthwise_conv): expected depthwise weight [{c_in}, 1, {k}], got {w_shape} (groups={groups})"
                )
            elif c_in % groups != 0 or c_in // groups != in_c_g:
                errors.append(
                    f"{nid} ({op}): input channels {c_in} incompatible with weight {w_shape} (groups={groups})"
                )
            stride = int(attrs.get("stride") or 1)
            dilation = int(attrs.get("dilation") or 1)
            padding = attrs.get("padding", 0)
            if attrs.get("causal") or padding == "same":
                t_out = (t_in + stride - 1) // stride
            else:
                pad = int(padding)
                t_out = (t_in + 2 * pad - dilation * (k - 1) - 1) // stride + 1
            expected = [out_c, t_out] if layout == "CT" else [t_out, out_c]
            if out_shape != expected:
                errors.append(f"{nid} ({op}): expected {expected} from in={x} & W={w_shape}, got {out_shape}")

    elif op == "pool2d":
        if len(in_shapes) >= 1:
            x = in_shapes[0]
            kh, kw = _pair(attrs.get("kernel_size") or attrs.get("pool_factor"), 2)
            sh, sw = _pair(attrs.get("stride"), kh)
            ph, pw = _pair(attrs.get("padding"), 0)
            if len(x) == 3:
                h_out = (x[1] + 2 * ph - kh) // sh + 1
                w_out = (x[2] + 2 * pw - kw) // sw + 1
                expected = [x[0], h_out, w_out]
                if out_shape != expected:
                    errors.append(f"{nid} (pool2d): expected {expected}, got {out_shape}")
            elif len(x) == 2:
                gh = attrs.get("grid_h")
                gw = attrs.get("grid_w")
                if isinstance(gh, int) and isinstance(gw, int):
                    if gh * gw != x[0]:
                        errors.append(f"{nid} (pool2d): grid {gh}x{gw} != sequence tokens {x[0]}")
                    h_out = (gh + 2 * ph - kh) // sh + 1
                    w_out = (gw + 2 * pw - kw) // sw + 1
                    expected = [h_out * w_out, x[1]]
                else:
                    factor = kh * kw
                    if x[0] % factor != 0:
                        errors.append(f"{nid} (pool2d): token count {x[0]} not divisible by {kh}x{kw}")
                    expected = [x[0] // factor, x[1]]
                if out_shape != expected:
                    errors.append(f"{nid} (pool2d): expected {expected} from in={x}, got {out_shape}")

    elif op == "ssm_scan":
        if len(in_shapes) >= 1:
            x = in_shapes[0]
            if out_shape != x:
                errors.append(f"{nid} (ssm_scan): output {out_shape} != input x {x}")
            t_seq = x[0]
            for idx, sh in enumerate(in_shapes[1:], start=1):
                if sh[0] != t_seq:
                    errors.append(f"{nid} (ssm_scan): input[{idx}] seq len {sh[0]} != {t_seq}")
            n_heads = attrs.get("n_heads")
            head_dim = attrs.get("head_dim")
            if isinstance(n_heads, int) and isinstance(head_dim, int) and len(x) == 2:
                if x[1] != n_heads * head_dim:
                    errors.append(f"{nid} (ssm_scan): d_inner {x[1]} != n_heads({n_heads}) * head_dim({head_dim})")
            d_state = attrs.get("d_state")
            n_groups = int(attrs.get("n_groups") or 1)
            if isinstance(d_state, int) and len(in_shapes) >= 3:
                expected_bc = n_groups * d_state
                if in_shapes[1][-1] != expected_bc:
                    errors.append(f"{nid} (ssm_scan): B width {in_shapes[1][-1]} != n_groups*d_state ({expected_bc})")
                if in_shapes[2][-1] != expected_bc:
                    errors.append(f"{nid} (ssm_scan): C width {in_shapes[2][-1]} != n_groups*d_state ({expected_bc})")
            if isinstance(n_heads, int) and len(in_shapes) >= 4:
                if in_shapes[3][-1] not in (n_heads, x[-1]):
                    errors.append(f"{nid} (ssm_scan): dt width {in_shapes[3][-1]} != n_heads ({n_heads})")

    elif op == "modality_merge":
        if len(in_shapes) >= 2:
            hidden = in_shapes[0][-1]
            for idx, sh in enumerate(in_shapes):
                if len(sh) != 2 or sh[-1] != hidden:
                    errors.append(f"{nid} (modality_merge): input[{idx}] shape {sh} hidden dim != {hidden}")
            mode = attrs.get("mode", "concat")
            if mode == "replace":
                expected = list(in_shapes[0])
                if out_shape != expected:
                    errors.append(f"{nid} (modality_merge/replace): expected {expected}, got {out_shape}")
            else:
                expected = [sum(s[0] for s in in_shapes), hidden]
                if out_shape != expected:
                    errors.append(f"{nid} (modality_merge/concat): expected {expected}, got {out_shape}")

    elif op == "cross_attention":
        if len(in_shapes) >= 3:
            q, k, v = in_shapes[0], in_shapes[1], in_shapes[2]
            if len(q) == 3 and len(k) == 3 and len(v) == 3:
                if q[0] != k[0] or k[0] != v[0]:
                    errors.append(f"{nid} (cross_attention): head count mismatch Q={q}, K={k}, V={v}")
                if q[2] != k[2] or k[1] != v[1]:
                    errors.append(f"{nid} (cross_attention): dim/seq mismatch Q={q}, K={k}, V={v}")
                expected = [q[0], q[1], v[2]]
                if out_shape != expected:
                    errors.append(f"{nid} (cross_attention): expected {expected}, got {out_shape}")
        elif len(in_shapes) == 2:
            q, enc = in_shapes[0], in_shapes[1]
            if len(q) == 3 and len(enc) == 3:
                if q[0] != enc[0] or q[2] != enc[2]:
                    errors.append(f"{nid} (cross_attention): incompatible Q={q} and K={enc}")
                expected = [q[0], q[1], enc[1]]
                if out_shape != expected:
                    errors.append(f"{nid} (cross_attention): expected {expected}, got {out_shape}")
            elif len(q) == 2 and len(enc) == 2:
                if q[1] != enc[1]:
                    errors.append(f"{nid} (cross_attention): hidden dim mismatch {q} vs {enc}")
                if out_shape != q:
                    errors.append(f"{nid} (cross_attention): expected {q}, got {out_shape}")

    return errors, warnings


def verify_skeleton(
    data: dict[str, Any],
    hf_weight_shapes: dict[str, list[int]] | None = None,
    hf_weight_keys: list[str] | set[str] | None = None,
) -> dict[str, Any]:
    """Run all architecture & data-flow verification checks and return a structured report."""
    errors: list[str] = []
    warnings: list[str] = []
    checks: list[dict[str, Any]] = []

    nodes = data.get("graph", {}).get("nodes", [])
    edges = data.get("graph", {}).get("edges", [])
    tensors = data.get("tensors", {})
    node_by_id = {node["id"]: node for node in nodes}

    # --- Check 1: Graph & Edge Integrity ---
    graph_errors: list[str] = []
    if len(node_by_id) != len(nodes):
        graph_errors.append("duplicate node ids")

    producer: dict[str, str] = {}
    for node in nodes:
        output = node.get("output")
        if not output:
            graph_errors.append(f"{node.get('id')}: missing output")
            continue
        if output in producer:
            graph_errors.append(f"tensor {output} has multiple producers")
        producer[output] = node["id"]

    edge_keys: set[tuple[str, str, str]] = set()
    edges_by_target: dict[tuple[str, str], list[dict]] = {}
    counts: dict[str, int] = {}
    for edge in edges:
        source_id = edge.get("from")
        target_id = edge.get("to")
        tensor_id = edge.get("tensor")
        kind = edge.get("kind", "data")
        counts[kind] = counts.get(kind, 0) + 1
        label = f"{source_id} -> {target_id} [{tensor_id}]"
        if kind not in KINDS:
            graph_errors.append(f"{label}: unknown kind {kind!r}")
        if source_id not in node_by_id:
            graph_errors.append(f"{label}: source node missing")
            continue
        if target_id not in node_by_id:
            graph_errors.append(f"{label}: target node missing")
            continue
        if tensor_id not in tensors:
            graph_errors.append(f"{label}: tensor missing")
        if producer.get(tensor_id) != source_id:
            graph_errors.append(f"{label}: tensor producer is {producer.get(tensor_id)}, not source")
        key = (source_id, target_id, tensor_id)
        if key in edge_keys:
            graph_errors.append(f"{label}: duplicate edge")
        edge_keys.add(key)
        edges_by_target.setdefault((target_id, tensor_id), []).append(edge)

        target = node_by_id[target_id]
        if kind == "data":
            if tensor_id not in target.get("inputs", []):
                graph_errors.append(f"{label}: target does not consume tensor")
        elif kind == "residual":
            if target.get("op") != "input":
                graph_errors.append(f"{label}: residual edge must target an input node")
            if tensor_id in target.get("inputs", []):
                graph_errors.append(f"{label}: residual target unexpectedly consumes tensor")
        elif kind == "shared_kv":
            if target.get("op") != "cache_read":
                graph_errors.append(f"{label}: shared_kv edge must target a cache_read node")
            if target.get("inputs"):
                graph_errors.append(f"{label}: cache_read target should not have inputs")

    external_inputs: set[str] = set()
    for node in nodes:
        if node.get("op") == "input":
            continue
        for tensor_id in node.get("inputs", []):
            if tensor_id not in producer:
                external_inputs.add(tensor_id)
                continue
            incoming = edges_by_target.get((node["id"], tensor_id), [])
            if len(incoming) != 1:
                graph_errors.append(f"{node['id']}: input {tensor_id} has {len(incoming)} incoming edges")
            expected = producer.get(tensor_id)
            if expected and incoming and incoming[0].get("from") != expected:
                graph_errors.append(f"{node['id']}: input {tensor_id} edge source mismatch")

    for node in nodes:
        op = node.get("op")
        if op == "input":
            incoming = [e for e in edges if e.get("to") == node["id"] and e.get("kind") == "residual"]
            if not incoming:
                graph_errors.append(f"{node['id']}: input node has no residual edge")
        if op == "cache_read":
            incoming = [e for e in edges if e.get("to") == node["id"] and e.get("kind") == "shared_kv"]
            if not incoming:
                graph_errors.append(f"{node['id']}: cache_read node has no shared_kv edge")

    param_refs = 0
    for node in nodes:
        weight = (node.get("attrs") or {}).get("weight")
        if weight:
            param_refs += 1
            tensor = tensors.get(weight)
            if not tensor:
                graph_errors.append(f"{node['id']}: missing weight tensor {weight}")
            elif tensor.get("role") != "parameter":
                graph_errors.append(f"{node['id']}: weight tensor {weight} is not a parameter")

    adjacency: dict[str, set[str]] = {node["id"]: set() for node in nodes}
    indegree: dict[str, int] = {node["id"]: 0 for node in nodes}
    for edge in edges:
        source, target = edge.get("from"), edge.get("to")
        if source in adjacency and target in adjacency and target not in adjacency[source]:
            adjacency[source].add(target)
            indegree[target] += 1
    queue = [node_id for node_id, degree in indegree.items() if degree == 0]
    visited = 0
    while queue:
        current = queue.pop()
        visited += 1
        for nxt in adjacency[current]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    if visited != len(nodes):
        graph_errors.append("graph contains a cycle")

    errors.extend(graph_errors)
    checks.append({
        "id": "graph_integrity",
        "title": "Graph & edge integrity (DAG)",
        "ok": not graph_errors,
        "detail": f"{len(nodes)} nodes, {len(edges)} edges, {param_refs} weight refs, acyclic",
        "errors": graph_errors,
    })

    # --- Check 2: Data-flow reachability & dead-end ops ---
    flow_errors: list[str] = []
    roots = [n["id"] for n in nodes if not any(e.get("to") == n["id"] for e in edges)]
    reachable: set[str] = set()
    bfs = deque(roots)
    while bfs:
        cur = bfs.popleft()
        if cur in reachable:
            continue
        reachable.add(cur)
        for nxt in adjacency.get(cur, ()):
            if nxt not in reachable:
                bfs.append(nxt)

    unreachable = [n["id"] for n in nodes if n["id"] not in reachable]
    if unreachable:
        flow_errors.append(f"unreachable nodes: {', '.join(unreachable[:6])}")

    out_degree = {n["id"]: len(adjacency.get(n["id"], ())) for n in nodes}
    dead_ends = [
        n["id"] for n in nodes
        if out_degree[n["id"]] == 0 and n.get("section") != "output"
    ]
    if dead_ends:
        flow_errors.append(f"non-output dead-end nodes (never consumed): {', '.join(dead_ends)}")

    output_nodes = [n["id"] for n in nodes if n.get("section") == "output"]
    if output_nodes and not any(nid in reachable for nid in output_nodes):
        flow_errors.append("output section is not reachable from input/embedding")

    errors.extend(flow_errors)
    checks.append({
        "id": "dataflow_reachability",
        "title": "Data-flow reachability & continuity",
        "ok": not flow_errors,
        "detail": f"{len(reachable)}/{len(nodes)} nodes reachable from {len(roots)} root(s), 0 dead-ends" if not flow_errors else f"{len(flow_errors)} connectivity issue(s)",
        "errors": flow_errors,
    })

    # --- Check 3: Tensor shape propagation & cross-layer matching ---
    shape_errors: list[str] = []
    checked_ops = 0
    for node in nodes:
        checked_ops += 1
        op_errs, op_warns = _check_op_shapes(node, tensors)
        shape_errors.extend(op_errs)
        warnings.extend(op_warns)

    for edge in edges:
        kind = edge.get("kind", "data")
        if kind in ("residual", "shared_kv"):
            src = node_by_id.get(edge.get("from", ""))
            dst = node_by_id.get(edge.get("to", ""))
            if src and dst:
                s_sh = _shape(tensors, src.get("output"))
                d_sh = _shape(tensors, dst.get("output"))
                if s_sh != d_sh:
                    shape_errors.append(
                        f"{edge['from']} -> {edge['to']} ({kind}): shape mismatch {s_sh} != {d_sh}"
                    )

    errors.extend(shape_errors)
    checks.append({
        "id": "shape_propagation",
        "title": "Tensor shape & matrix math propagation",
        "ok": not shape_errors,
        "detail": f"Verified tensor algebra across all {checked_ops} ops & cross-layer links" if not shape_errors else f"{len(shape_errors)} shape mismatch(es)",
        "errors": shape_errors,
    })

    # --- Check 4: Model config & layer-schedule alignment ---
    config_errors: list[str] = []
    model = data.get("model") or {}
    config = model.get("config") or {}
    schedule = model.get("layer_schedule")
    layers = config.get("num_logical_passes") or config.get("num_hidden_layers") or config.get("n_layer")
    if isinstance(schedule, list) and isinstance(layers, int) and len(schedule) != layers:
        config_errors.append(f"layer schedule has {len(schedule)} entries, config says {layers}")
    if isinstance(schedule, list):
        details = model.get("layer_details") or {}
        if details:
            sigs = {
                f"{d.get('attention', '')}|{d.get('kv', 'none')}|{bool(d.get('engram'))}"
                for d in details.values()
            }
            attn_types = {d.get("attention") for d in details.values()}
            missing_variants = {
                entry.get("attention")
                for entry in schedule
                if f"{entry.get('attention', '')}|{entry.get('kv', 'none')}|{bool(entry.get('engram'))}" not in sigs
                and entry.get("attention") not in attn_types
            }
            if missing_variants:
                config_errors.append(f"schedule variants missing representative column: {sorted(missing_variants)}")

    hidden_cfg = config.get("hidden_size") or config.get("n_embd")
    vocab_cfg = config.get("vocab_size")
    if isinstance(hidden_cfg, int):
        embed_nodes = [n for n in nodes if n.get("op") == "embedding_lookup"]
        for en in embed_nodes:
            sh = _shape(tensors, en.get("output"))
            if sh and sh[-1] != hidden_cfg:
                config_errors.append(f"{en['id']} dim {sh[-1]} != config hidden_size {hidden_cfg}")
    if isinstance(vocab_cfg, int):
        lm_nodes = [n for n in nodes if n.get("section") == "output" and n.get("op") == "linear"]
        for ln in lm_nodes:
            sh = _shape(tensors, ln.get("output"))
            if sh and sh[-1] != vocab_cfg:
                config_errors.append(f"{ln['id']} vocab {sh[-1]} != config vocab_size {vocab_cfg}")

    errors.extend(config_errors)
    checks.append({
        "id": "config_alignment",
        "title": "Config & layer-schedule alignment",
        "ok": not config_errors,
        "detail": (
            f"{layers or '?'} layers, hidden={hidden_cfg or '?'}, vocab={vocab_cfg or '?'}"
            + (f", schedule={len(schedule)} entries" if isinstance(schedule, list) else "")
        ),
        "errors": config_errors,
    })

    # --- Check 5: Optional HF safetensors checkpoint weight cross-check ---
    if hf_weight_shapes is not None:
        wf_errors: list[str] = []
        matched = 0
        checked = 0
        for tid, tinfo in tensors.items():
            if tinfo.get("role") != "parameter":
                continue
            pname = tid.removeprefix("param.")
            if pname in hf_weight_shapes:
                checked += 1
                actual = hf_weight_shapes[pname]
                if list(actual) == list(tinfo.get("shape") or []):
                    matched += 1
                else:
                    wf_errors.append(f"{pname}: skeleton {tinfo.get('shape')} != checkpoint {actual}")
        errors.extend(wf_errors)
        checks.append({
            "id": "checkpoint_shapes",
            "title": "HF checkpoint tensor shapes",
            "ok": not wf_errors,
            "detail": f"{matched}/{checked} overlapping checkpoint weights matched exactly",
            "errors": wf_errors,
        })
    elif hf_weight_keys is not None:
        key_set = set(hf_weight_keys)
        param_names = [
            tid.removeprefix("param.")
            for tid, tinfo in tensors.items()
            if tinfo.get("role") == "parameter"
        ]
        # Match either exact name or suffix (handles language_model.model.* prefixes in VLMs)
        matched = 0
        for pname in param_names:
            if pname in key_set or any(k.endswith("." + pname) or k == pname for k in key_set):
                matched += 1
        checks.append({
            "id": "checkpoint_keys",
            "title": "HF safetensors index weight map",
            "ok": True,
            "detail": f"{matched}/{len(param_names)} skeleton parameter tensors found in model.safetensors.index.json ({len(key_set)} checkpoint tensors)",
            "errors": [],
        })

    return {
        "ok": len(errors) == 0,
        "nodes": len(nodes),
        "edges": len(edges),
        "edge_counts": counts,
        "external_inputs": len(external_inputs),
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
    }


def validate(path: pathlib.Path, hf_shapes: dict[str, list[int]] | None = None) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    report = verify_skeleton(data, hf_shapes)
    counts = report["edge_counts"]
    status = "OK" if report["ok"] else f"{len(report['errors'])} errors"
    print(
        f"{path.name}: {report['nodes']} nodes, {report['edges']} edges "
        f"({', '.join(f'{k}={v}' for k, v in sorted(counts.items()))}), "
        f"{report['external_inputs']} external inputs, "
        f"{sum(1 for c in report['checks'] if c['ok'])}/{len(report['checks'])} checks passed -> {status}"
    )
    return report["errors"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate LLM data-flow skeleton JSON files.")
    parser.add_argument("files", nargs="*", help="Skeleton JSON files (defaults to all in assets/skeletons/)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output structured JSON report")
    args = parser.parse_args()

    paths = [pathlib.Path(p) for p in args.files] if args.files else sorted(SKELETONS.glob("*.json"))
    if not paths:
        print(f"no skeletons found in {SKELETONS}", file=sys.stderr)
        return 1
    failed = False
    reports = {}
    for path in paths:
        if args.as_json:
            rep = verify_skeleton(json.loads(path.read_text(encoding="utf-8")))
            reports[path.name] = rep
            failed = failed or not rep["ok"]
        else:
            errors = validate(path)
            for error in errors:
                print(f"  ERROR: {error}", file=sys.stderr)
            failed = failed or bool(errors)
    if args.as_json:
        print(json.dumps(reports, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
