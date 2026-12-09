#!/usr/bin/env python3
"""Strip a trace into a static, values-free data-flow skeleton.

This does not run a model. It converts an already-recorded trace into the
format accepted by the visualizer's Skeleton mode. For very large models, a
structure tracer should emit this format directly without allocating weights.
"""
from __future__ import annotations

import argparse
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_IN = ROOT / "assets/llm/traces/nano-gpt-cbabbc.json"
DEFAULT_OUT = ROOT / "assets/llm/skeletons/nano-gpt.json"
DROP_ATTRS = {"mean_tensor", "variance_tensor", "mask_tensor"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=pathlib.Path, default=DEFAULT_IN)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8") as f:
        trace = json.load(f)

    nodes = []
    for node in trace["graph"]["nodes"]:
        attrs = {key: value for key, value in node.get("attrs", {}).items() if key not in DROP_ATTRS}
        nodes.append({
            "id": node["id"],
            "op": node["op"],
            "label": node["label"],
            "section": node["section"],
            "layer": node["layer"],
            "inputs": node["inputs"],
            "output": node["output"],
            "attrs": attrs,
        })

    tensors = {}
    for tensor_id, tensor in trace["tensors"].items():
        tensors[tensor_id] = {
            "id": tensor["id"],
            "label": tensor.get("label", tensor_id),
            "shape": tensor["shape"],
            "dtype": tensor["dtype"],
            "role": tensor.get("role", "activation"),
        }

    edges = [
        edge for edge in trace["graph"]["edges"]
        if edge["tensor"] in tensors
    ]

    sequence_length = int(trace.get("input", {}).get("sequence_length", 0))
    batch_size = int(trace.get("input", {}).get("batch_size", 1))
    skeleton = {
        "schema_version": "0.1.0",
        "format": "llm-dataflow-skeleton",
        "trace_mode": "structure",
        "model": {
            "id": trace["model"].get("id", ""),
            "name": trace["model"].get("name", ""),
            "architecture": trace["model"].get("architecture", ""),
            "config": trace["model"].get("config", {}),
            "source": trace["model"].get("source", {}),
            "precision": trace["model"].get("precision", "float32"),
            "batch_size": batch_size,
            "sequence_length": sequence_length,
        },
        "input": {
            "prompt": "",
            "tokens": [0] * sequence_length,
            "positions": list(range(sequence_length)),
            "batch_size": batch_size,
            "sequence_length": sequence_length,
        },
        "graph": {"nodes": nodes, "edges": edges},
        "tensors": tensors,
        "notes": {
            "mode": "structure-only",
            "desc": "Operation graph and tensor shapes only. No weights, tokenizer, values, or final inference result.",
            "source_trace": args.input.name,
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(skeleton, f, indent=2)
        f.write("\n")
    print(f"wrote {args.out}")
    print(f"nodes={len(nodes)} edges={len(edges)} tensors={len(tensors)} size={args.out.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
