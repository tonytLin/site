#!/usr/bin/env python3
"""Zero-dependency mock/replay HTTP + SSE server for llama-viz-bridge.

Speaks the exact same HTTP + SSE + CORS/Private-Network protocol as the native
C++ `llama_viz_bridge` binary so the browser visualizer can be tested live
immediately without compiling llama.cpp or downloading a GGUF checkpoint.

Endpoints:
  GET  /health
  GET  /graph
  POST /infer   (Server-Sent Events: tokens, layer, generated, done)
  GET  /tensor?node=<nodeId>&token=<pos>

Example:
  python3 tools/llm/llama-viz-bridge/mock_bridge.py --port 8081 --skeleton amazon-ergo
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import sys
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
SKELETONS_DIR = HERE.parent / "assets" / "skeletons"

CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Allow-Private-Network": "true",
}

DEFAULT_PROMPT = "The quick brown fox"

# Deterministic vocabulary snippets for plausible Logit Lens progression
EARLY_TOKENS = [" the", " of", " a", " and", " to", " in", " is", " for"]
MID_FALLBACK_TOKENS = [" quickly", " model", " token", " layer", " next", " vector", " state", " context"]


def _seeded_rng(seed_key: str):
    """Deterministic lightweight PRNG (SplitMix64-like) returning floats in [0, 1)."""
    h = hashlib.sha256(seed_key.encode("utf-8")).digest()
    state = int.from_bytes(h[:8], "little") or 0x9E3779B97F4A7C15

    def next_u64() -> int:
        nonlocal state
        state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)

    def rand() -> float:
        return (next_u64() >> 11) * (1.0 / (1 << 53))

    return rand


def _gauss(rand) -> float:
    u1 = max(1e-12, rand())
    u2 = rand()
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def _token_id_for_text(text: str, vocab_size: int) -> int:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=4).digest()
    raw = int.from_bytes(digest, "little")
    cap = max(3, int(vocab_size or 32000))
    return raw % cap


def tokenize_prompt(prompt: str, vocab_size: int = 128000) -> list[dict[str, Any]]:
    """Split prompt into realistic BPE-style pieces with deterministic token IDs."""
    text = prompt if prompt and prompt.strip() else DEFAULT_PROMPT
    pieces = re.findall(r"\s*[A-Za-z0-9_]+|\s*[^\sA-Za-z0-9_]", text)
    if not pieces:
        pieces = [text]
    tokens: list[dict[str, Any]] = []
    for pos, piece in enumerate(pieces):
        tokens.append({
            "id": _token_id_for_text(piece, vocab_size),
            "text": piece,
            "pos": pos,
        })
    return tokens


def choose_continuation(prompt: str) -> tuple[list[str], list[str]]:
    """Pick plausible continuation tokens + runner-up candidates for Logit Lens."""
    low = (prompt or DEFAULT_PROMPT).strip().lower()
    if "fox" in low:
        return (
            [" jumps", " over", " the", " lazy", " dog", "."],
            [" leaps", " runs", " darts", " swiftly", " over"],
        )
    if "capital" in low and "france" in low:
        return (
            [" Paris", ",", " which", " is", " known", " for"],
            [" Lyon", " France", " Europe", " located", " the"],
        )
    if any(k in low for k in ("def ", "python", "function", "code", "return")):
        return (
            [" return", " result", "\n", "    ", "value", ")"],
            [" yield", " print", " None", " True", " x"],
        )
    if any(k in low for k in ("transformer", "attention", "neural", "llm", "token")):
        return (
            [" predicts", " the", " next", " token", " distribution", "."],
            [" computes", " attends", " projects", " encodes", " generates"],
        )
    return (
        [" continues", " with", " high", " confidence", " across", " layers"],
        [" moves", " flows", " shifts", " predicts", " emerges"],
    )


def build_logit_lens(
    layer_idx: int,
    n_layers: int,
    target_token: str,
    runners: list[str],
    seed_prefix: str,
) -> list[dict[str, Any]]:
    """Generate a smooth, realistic top-5 Logit Lens progression across layers."""
    rand = _seeded_rng(f"logit_lens:{seed_prefix}:L{layer_idx}:{target_token}")
    progress = (layer_idx + 1) / max(1, n_layers)

    if progress < 0.25:
        cands = [EARLY_TOKENS[(layer_idx + i) % len(EARLY_TOKENS)] for i in range(4)]
        cands.append(runners[layer_idx % len(runners)])
        raw_logits = [1.4 - 0.18 * i + 0.2 * rand() for i in range(5)]
    elif progress < 0.65:
        cands = [
            runners[0],
            target_token,
            runners[1 % len(runners)],
            EARLY_TOKENS[layer_idx % len(EARLY_TOKENS)],
            MID_FALLBACK_TOKENS[layer_idx % len(MID_FALLBACK_TOKENS)],
        ]
        target_boost = 0.6 + 2.2 * ((progress - 0.25) / 0.40)
        raw_logits = [
            1.9 + 0.15 * rand(),
            target_boost + 0.15 * rand(),
            1.4 + 0.15 * rand(),
            0.9 + 0.15 * rand(),
            0.6 + 0.15 * rand(),
        ]
    else:
        cands = [target_token] + [r for r in runners if r != target_token][:4]
        while len(cands) < 5:
            cands.append(EARLY_TOKENS[len(cands) % len(EARLY_TOKENS)])
        sharp = 2.6 + 2.4 * ((progress - 0.65) / 0.35)
        raw_logits = [
            sharp + 0.12 * rand(),
            1.8 - 0.3 * progress + 0.1 * rand(),
            1.2 - 0.2 * progress + 0.1 * rand(),
            0.7 + 0.1 * rand(),
            0.3 + 0.1 * rand(),
        ]

    # Deduplicate candidate strings while keeping order
    dedup: list[tuple[str, float]] = []
    seen: set[str] = set()
    for tok, score in zip(cands, raw_logits):
        if tok not in seen:
            seen.add(tok)
            dedup.append((tok, score))

    max_l = max(s for _, s in dedup)
    exps = [(tok, math.exp(s - max_l)) for tok, s in dedup]
    denom = sum(v for _, v in exps) or 1.0
    probs = [{"token": tok, "prob": round(v / denom, 4)} for tok, v in exps]
    probs.sort(key=lambda item: item["prob"], reverse=True)
    return probs[:5]


LM_HEAD_FALLBACK_POOL = [
    " over", " across", " through", " into", " and", " then", " quickly",
    " toward", " away", " smoothly", " rapidly", " cleanly", " carefully",
    " while", " before", " after", " around", " onto", " near", " beside",
    " the", " a", " that", " which", " with", " in", " at", " to", " for",
]


def build_top_next_tokens(
    target_token: str,
    runners: list[str],
    seed_prefix: str,
    vocab_size: int = 32000,
    k: int = 20,
) -> list[dict[str, Any]]:
    """Build a realistic top-k (default 20) LM head next-token distribution."""
    rand = _seeded_rng(f"top_next:{seed_prefix}:{target_token}")
    cands: list[str] = [target_token]
    for r in runners:
        if r not in cands:
            cands.append(r)
    for tok in LM_HEAD_FALLBACK_POOL:
        if len(cands) >= k + 4:
            break
        if tok not in cands:
            cands.append(tok)

    raw_logits: list[float] = []
    for idx in range(len(cands)):
        if idx == 0:
            raw_logits.append(12.4 + rand() * 0.4)
        elif idx < 5:
            raw_logits.append(10.8 - 0.52 * (idx - 1) + rand() * 0.25)
        else:
            raw_logits.append(8.9 - 0.28 * (idx - 4) + rand() * 0.18)

    max_l = max(raw_logits)
    exps = [math.exp(l - max_l) for l in raw_logits]
    denom = sum(exps) or 1.0
    items = [
        {
            "id": _token_id_for_text(tok, vocab_size),
            "token": tok,
            "prob": round(e / denom, 4),
            "logit": round(logit, 3),
        }
        for tok, logit, e in zip(cands, raw_logits, exps)
    ]
    items.sort(key=lambda item: item["prob"], reverse=True)
    return items[:k]


def resolve_skeleton_path(spec: str) -> pathlib.Path:
    direct = pathlib.Path(spec)
    if direct.is_file():
        return direct
    stem = spec[:-5] if spec.endswith(".json") else spec
    candidate = SKELETONS_DIR / f"{stem}.json"
    if candidate.is_file():
        return candidate
    available = sorted(p.stem for p in SKELETONS_DIR.glob("*.json"))
    raise FileNotFoundError(
        f"Skeleton '{spec}' not found. Available built-ins: {', '.join(available)}"
    )


class MockBridgeState:
    """Holds loaded skeleton metadata and deterministic replay state."""

    def __init__(self, skeleton_path: pathlib.Path, n_ctx: int = 2048, flash_attn: bool = False, delay_ms: int = -1):
        self.skeleton_path = skeleton_path
        self.skeleton: dict[str, Any] = json.loads(skeleton_path.read_text(encoding="utf-8"))
        self.skeleton_bytes: bytes = json.dumps(self.skeleton, separators=(",", ":")).encode("utf-8")
        self.n_ctx = n_ctx
        self.flash_attn = flash_attn

        model = self.skeleton.get("model") or {}
        config = model.get("config") or {}
        self.model_name: str = str(model.get("name") or skeleton_path.stem)
        self.architecture: str = str(model.get("architecture") or config.get("model_type") or "transformer")
        self.vocab_size: int = int(config.get("vocab_size") or 32000)

        schedule = model.get("layer_schedule") or []
        cfg_layers = (
            config.get("num_logical_passes")
            or config.get("num_hidden_layers")
            or config.get("n_layer")
        )
        nodes = (self.skeleton.get("graph") or {}).get("nodes") or []
        node_layers = sorted({int(n["layer"]) for n in nodes if isinstance(n.get("layer"), int) and n["layer"] >= 0})

        self.n_layers: int = int(len(schedule) or cfg_layers or (max(node_layers) + 1 if node_layers else 1))
        self.schedule: list[dict[str, Any]] = schedule
        self.node_layers: list[int] = node_layers
        self.nodes_by_id: dict[str, dict[str, Any]] = {n["id"]: n for n in nodes}
        self.tensors: dict[str, dict[str, Any]] = self.skeleton.get("tensors") or {}

        # Group nodes by layer / role
        self.pre_nodes: list[dict[str, Any]] = [
            n for n in nodes if n.get("layer", -1) < 0 and n.get("section") != "output"
        ]
        self.output_nodes: list[dict[str, Any]] = [
            n for n in nodes if n.get("section") == "output"
        ]
        self.nodes_by_layer: dict[int, list[dict[str, Any]]] = {}
        for n in nodes:
            ly = n.get("layer", -1)
            if isinstance(ly, int) and ly >= 0:
                self.nodes_by_layer.setdefault(ly, []).append(n)

        # Map each schedule layer -> representative graph layer column
        self.layer_details: dict[str, dict[str, Any]] = model.get("layer_details") or {}
        self.rep_layer_for_schedule: dict[int, int] = self._build_rep_layer_map()

        # MoE configuration
        self.num_experts: int = int(
            config.get("num_experts")
            or config.get("n_routed_experts")
            or config.get("num_local_experts")
            or 0
        )
        self.num_experts_per_tok: int = int(
            config.get("num_experts_per_tok")
            or config.get("num_selected_experts")
            or (8 if self.num_experts >= 64 else (2 if self.num_experts > 0 else 0))
        )

        # Auto-tuned default streaming delay so UI animations stay crisp (< 0.8s total)
        if delay_ms >= 0:
            self.delay_s = delay_ms / 1000.0
        else:
            self.delay_s = 0.008 if self.n_layers > 24 else 0.022

        # Mutable last-run state (protected by lock) so GET /tensor reflects the latest prompt
        self._lock = threading.Lock()
        self.last_prompt: str = DEFAULT_PROMPT
        self.last_tokens: list[dict[str, Any]] = tokenize_prompt(DEFAULT_PROMPT, self.vocab_size)
        self.last_top_probs: list[dict[str, Any]] = []
        self.last_layer_idx: int = max(0, self.n_layers - 1)

    def _build_rep_layer_map(self) -> dict[int, int]:
        mapping: dict[int, int] = {}
        if not self.node_layers:
            return mapping
        detail_sigs: dict[str, int] = {}
        detail_attn: dict[str, int] = {}
        for k, d in self.layer_details.items():
            try:
                li = int(k)
            except ValueError:
                continue
            sig = f"{d.get('attention', '')}|{d.get('kv', 'none')}|{bool(d.get('dense'))}|{bool(d.get('engram'))}"
            detail_sigs.setdefault(sig, li)
            if d.get("attention"):
                detail_attn.setdefault(str(d["attention"]), li)

        for layer_idx in range(self.n_layers):
            if layer_idx in self.nodes_by_layer:
                mapping[layer_idx] = layer_idx
                continue
            if layer_idx < len(self.schedule):
                entry = self.schedule[layer_idx]
                sig = f"{entry.get('attention', '')}|{entry.get('kv', 'none')}|{bool(entry.get('dense'))}|{bool(entry.get('engram'))}"
                if sig in detail_sigs:
                    mapping[layer_idx] = detail_sigs[sig]
                    continue
                attn = str(entry.get("attention", ""))
                if attn in detail_attn:
                    mapping[layer_idx] = detail_attn[attn]
                    continue
            mapping[layer_idx] = self.node_layers[min(layer_idx, len(self.node_layers) - 1)]
        return mapping

    def health_payload(self) -> dict[str, Any]:
        return {
            "ok": True,
            "mode": "mock",
            "model_name": self.model_name,
            "architecture": self.architecture,
            "n_layers": self.n_layers,
            "n_ctx": self.n_ctx,
            "flash_attn": self.flash_attn,
            "source": "mock_replay",
        }

    def set_last_run(
        self,
        prompt: str,
        tokens: list[dict[str, Any]],
        top_probs: list[dict[str, Any]] | None = None,
    ) -> None:
        with self._lock:
            self.last_prompt = prompt
            self.last_tokens = list(tokens)
            if top_probs is not None:
                self.last_top_probs = list(top_probs)

    def get_last_run(self) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        with self._lock:
            return self.last_prompt, list(self.last_tokens), list(self.last_top_probs)

    def _is_moe_node(self, node: dict[str, Any]) -> bool:
        op = str(node.get("op") or "")
        nid = str(node.get("id") or "").lower()
        if op in ("moe_experts", "topk"):
            return True
        if self.num_experts > 0 and any(k in nid for k in ("moe", "router", "expert")):
            return True
        return False

    def _is_attn_node(self, node: dict[str, Any]) -> bool:
        op = str(node.get("op") or "")
        if op in ("softmax", "qk_dot", "weighted_values", "causal_mask", "sparse_attention", "cross_attention"):
            return True
        return node.get("section") == "attention" and any(
            k in str(node.get("id") or "").lower() for k in ("softmax", "qk", "attn", "av", "score")
        )

    def _compute_experts(self, seed: str, node: dict[str, Any]) -> list[dict[str, Any]]:
        attrs = node.get("attrs") or {}
        n_exp = int(attrs.get("num_experts") or self.num_experts or 64)
        top_k = int(attrs.get("top_k") or attrs.get("topk") or self.num_experts_per_tok or 4)
        top_k = max(1, min(top_k, n_exp, 16))
        rand = _seeded_rng(f"experts:{seed}")
        chosen: set[int] = set()
        while len(chosen) < top_k:
            chosen.add(int(rand() * n_exp) % n_exp)
        raw = [0.6 + 2.4 * rand() for _ in range(top_k)]
        total = sum(raw) or 1.0
        pairs = [
            {"id": eid, "weight": round(w / total, 4)}
            for eid, w in zip(sorted(chosen), sorted(raw, reverse=True))
        ]
        pairs.sort(key=lambda item: item["weight"], reverse=True)
        return pairs

    def _compute_attention_scores(
        self, seed: str, tokens: list[dict[str, Any]], token_pos: int
    ) -> tuple[list[str], list[float]]:
        if not tokens:
            tokens = tokenize_prompt(DEFAULT_PROMPT, self.vocab_size)
        clamped_pos = max(0, min(token_pos, len(tokens) - 1))
        visible = tokens[: clamped_pos + 1]
        rand = _seeded_rng(f"attn:{seed}:pos={clamped_pos}")
        logits: list[float] = []
        for idx in range(len(visible)):
            # Classic transformer pattern: attention sink at pos 0 + local recency bias
            sink_bonus = 1.15 if idx == 0 else 0.0
            recency_bonus = 0.95 * ((idx + 1) / max(1, len(visible)))
            logits.append(sink_bonus + recency_bonus + 0.75 * rand())
        max_l = max(logits)
        exps = [math.exp(x - max_l) for x in logits]
        denom = sum(exps) or 1.0
        scores = [round(v / denom, 4) for v in exps]
        labels = [str(t["text"]) for t in visible]
        return labels, scores

    def compute_node_tensor_detail(
        self,
        node_id: str,
        token_pos: int,
        prompt: str | None = None,
        tokens: list[dict[str, Any]] | None = None,
        layer_override: int | None = None,
    ) -> dict[str, Any] | None:
        node = self.nodes_by_id.get(node_id)
        if node is None:
            return None

        last_top_probs: list[dict[str, Any]] = []
        if prompt is None or tokens is None:
            last_p, last_t, last_top_probs = self.get_last_run()
            prompt = prompt if prompt is not None else last_p
            tokens = tokens if tokens is not None else last_t
        else:
            _, _, last_top_probs = self.get_last_run()

        clamped_pos = max(0, min(int(token_pos), max(0, len(tokens) - 1)))
        op = str(node.get("op") or "linear")
        layer = layer_override if layer_override is not None else int(node.get("layer", 0))
        depth_scale = 1.0 + 0.015 * max(0, layer)

        # Op-aware magnitude scaling so RMS/sparsity reflect real neural activation stats
        if op in ("rmsnorm", "layernorm"):
            sigma, mean_bias, zero_thresh = 1.0, 0.0, 0.02
        elif op == "softmax":
            sigma, mean_bias, zero_thresh = 0.28, 0.14, 0.08
        elif op in ("relu", "relu2", "silu", "gelu"):
            sigma, mean_bias, zero_thresh = 0.85 * depth_scale, 0.22, 0.42
        elif op == "embedding_lookup":
            sigma, mean_bias, zero_thresh = 0.45, 0.0, 0.03
        elif op in ("residual_add", "gated_residual", "add"):
            sigma, mean_bias, zero_thresh = 1.35 * depth_scale, 0.02, 0.02
        elif op == "moe_experts":
            sigma, mean_bias, zero_thresh = 1.18 * depth_scale, 0.01, 0.35
        else:
            sigma, mean_bias, zero_thresh = 0.95 * depth_scale, 0.0, 0.05

        seed = f"{self.model_name}|{prompt}|{node_id}|pos={clamped_pos}|L={layer}"
        rand = _seeded_rng(seed)

        samples: list[float] = []
        zeros = 0
        for _ in range(32):
            v = mean_bias + sigma * _gauss(rand)
            if op == "softmax":
                v = max(0.0, min(1.0, abs(v) * 0.5))
            elif op in ("relu", "relu2") and v < 0.0:
                v = 0.0
            elif op in ("silu", "gelu") and v < -0.15:
                v = v * 0.05
            if abs(v) < zero_thresh:
                zeros += 1
            samples.append(round(v, 4))

        if op == "softmax":
            s_sum = sum(samples) or 1.0
            samples = [round(v / s_sum, 4) for v in samples]

        n = len(samples)
        mean_val = sum(samples) / n
        rms_val = math.sqrt(sum(v * v for v in samples) / n)
        min_val = min(samples)
        max_val = max(samples)
        sparsity = round(zeros / n, 4)

        out_tid = node.get("output")
        t_meta = self.tensors.get(out_tid, {}) if out_tid else {}
        shape = list(t_meta.get("shape") or [len(tokens) or 1, 1])
        dtype = str(t_meta.get("dtype") or "bf16")

        result: dict[str, Any] = {
            "ok": True,
            "node_id": node_id,
            "token_pos": clamped_pos,
            "shape": shape,
            "dtype": dtype,
            "rms": round(rms_val, 4),
            "min": round(min_val, 4),
            "max": round(max_val, 4),
            "mean": round(mean_val, 4),
            "sparsity": sparsity,
            "sample_values": samples,
        }

        if self._is_moe_node(node):
            result["active_experts"] = self._compute_experts(seed, node)

        if self._is_attn_node(node) and not self.flash_attn:
            tok_labels, scores = self._compute_attention_scores(seed, tokens, clamped_pos)
            result["attn_weights"] = {
                "tokens": tok_labels,
                "scores": scores,
            }

        nid_low = node_id.lower()
        if (
            node.get("section") == "output"
            or "lm_head" in nid_low
            or "logits" in nid_low
            or "softcap" in nid_low
            or "argmax" in nid_low
        ):
            if not last_top_probs:
                cont, runners = choose_continuation(prompt or " ".join(t["text"] for t in tokens))
                last_top_probs = build_top_next_tokens(cont[0], runners, prompt or "default", self.vocab_size, k=20)
            result["top_tokens"] = last_top_probs

        return result

    def summarize_node_for_sse(self, detail: dict[str, Any]) -> dict[str, Any]:
        stat: dict[str, Any] = {
            "rms": detail["rms"],
            "min": detail["min"],
            "max": detail["max"],
            "mean": detail["mean"],
        }
        if "active_experts" in detail:
            stat["active_experts"] = [e["id"] for e in detail["active_experts"]]
        if "attn_weights" in detail:
            scores = detail["attn_weights"]["scores"]
            ranked = sorted(enumerate(scores), key=lambda kv: kv[1], reverse=True)[:4]
            stat["attn_top"] = [{"from_pos": pos, "weight": w} for pos, w in ranked]
        return stat


def make_handler(state: MockBridgeState):
    class BridgeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write(f"[mock_bridge] {self.address_string()} - {format % args}\n")

        def _send_cors_headers(self) -> None:
            for k, v in CORS_HEADERS.items():
                self.send_header(k, v)

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _write_sse(self, event: str, payload: dict[str, Any]) -> bool:
            chunk = f"event: {event}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n".encode("utf-8")
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path.rstrip("/") or "/"

            if path == "/health":
                self._send_json(HTTPStatus.OK, state.health_payload())
                return

            if path == "/graph":
                self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", state.skeleton_bytes)
                return

            if path == "/tensor":
                qs = urllib.parse.parse_qs(parsed.query)
                node_id = (qs.get("node") or [""])[0].strip()
                if not node_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Missing required query parameter 'node'"})
                    return
                try:
                    token_pos = int((qs.get("token") or ["0"])[0])
                except ValueError:
                    token_pos = 0

                detail = state.compute_node_tensor_detail(node_id, token_pos)
                if detail is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown node_id: {node_id}"})
                    return
                self._send_json(HTTPStatus.OK, detail)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Not found: {path}"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path.rstrip("/") or "/"

            if path != "/infer":
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Not found: {path}"})
                return

            content_len = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON body"})
                return

            prompt = str(body.get("prompt") or DEFAULT_PROMPT)
            try:
                max_tokens = int(body.get("max_tokens", 1))
            except (TypeError, ValueError):
                max_tokens = 1
            max_tokens = max(1, min(max_tokens, 16))
            want_logit_lens = bool(body.get("logit_lens", True))

            tokens = tokenize_prompt(prompt, state.vocab_size)
            state.set_last_run(prompt, tokens)

            # Begin SSE stream
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()

            if not self._write_sse("tokens", {"tokens": tokens}):
                return

            continuation, runners = choose_continuation(prompt)
            generated_pieces: list[str] = []
            running_tokens = list(tokens)

            for step in range(max_tokens):
                token_pos = len(running_tokens) - 1
                target_tok = continuation[step % len(continuation)]
                seed_prefix = f"{prompt}|step={step}"

                for layer_idx in range(state.n_layers):
                    nodes_for_event: list[dict[str, Any]] = []
                    if layer_idx == 0:
                        nodes_for_event.extend(state.pre_nodes)

                    rep_layer = state.rep_layer_for_schedule.get(layer_idx, layer_idx)
                    if rep_layer in state.nodes_by_layer:
                        nodes_for_event.extend(state.nodes_by_layer[rep_layer])

                    if layer_idx == state.n_layers - 1:
                        nodes_for_event.extend(state.output_nodes)

                    node_stats: dict[str, Any] = {}
                    for n in nodes_for_event:
                        detail = state.compute_node_tensor_detail(
                            n["id"],
                            token_pos,
                            prompt=prompt,
                            tokens=running_tokens,
                            layer_override=layer_idx,
                        )
                        if detail is not None:
                            node_stats[n["id"]] = state.summarize_node_for_sse(detail)

                    layer_event: dict[str, Any] = {
                        "layer": layer_idx,
                        "token_pos": token_pos,
                        "node_stats": node_stats,
                    }
                    if want_logit_lens:
                        layer_event["logit_lens"] = build_logit_lens(
                            layer_idx, state.n_layers, target_tok, runners, seed_prefix
                        )

                    if not self._write_sse("layer", layer_event):
                        return

                    if state.delay_s > 0:
                        time.sleep(state.delay_s)

                top_probs = build_top_next_tokens(
                    target_tok, runners, seed_prefix, state.vocab_size, k=20
                )
                chosen_text = top_probs[0]["token"] if top_probs else target_tok
                gen_tok = {
                    "id": _token_id_for_text(chosen_text, state.vocab_size),
                    "text": chosen_text,
                    "pos": len(running_tokens),
                }
                running_tokens.append(gen_tok)
                generated_pieces.append(chosen_text)

                if not self._write_sse("generated", {"token": gen_tok, "top_probs": top_probs}):
                    return

            state.set_last_run(prompt, running_tokens, top_probs)
            self._write_sse(
                "done",
                {
                    "ok": True,
                    "total_tokens": len(running_tokens),
                    "generated_text": "".join(generated_pieces),
                },
            )

    return BridgeHandler


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Zero-dependency local mock/replay server for llama-viz-bridge."
    )
    parser.add_argument(
        "--skeleton",
        "--model",
        dest="skeleton",
        default="amazon-ergo",
        help="Built-in skeleton name (e.g. amazon-ergo, gemma-4-e4b, nano-gpt, kimi-k3) or path to JSON (default: amazon-ergo)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8081, help="Bind port (default: 8081)")
    parser.add_argument("--ctx", type=int, default=2048, help="Reported context window (default: 2048)")
    parser.add_argument(
        "--delay",
        type=int,
        default=-1,
        help="Per-layer SSE stream delay in milliseconds (-1 = auto, 0 = instant)",
    )
    parser.add_argument(
        "--flash-attn",
        action="store_true",
        default=False,
        help="Simulate FlashAttention enabled (omits explicit attn_weights)",
    )
    parser.add_argument(
        "--no-flash-attn",
        action="store_false",
        dest="flash_attn",
        help="Disable FlashAttention so explicit attention weights are served (default)",
    )
    args = parser.parse_args()

    try:
        skel_path = resolve_skeleton_path(args.skeleton)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    state = MockBridgeState(
        skel_path,
        n_ctx=args.ctx,
        flash_attn=args.flash_attn,
        delay_ms=args.delay,
    )

    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(
        f"[mock_bridge] serving '{state.model_name}' ({state.architecture}, {state.n_layers} layers) "
        f"from {skel_path.name} on http://{args.host}:{args.port}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[mock_bridge] shutting down.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
