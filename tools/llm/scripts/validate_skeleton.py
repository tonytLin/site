#!/usr/bin/env python3
"""Validate the explicit edge graph in every skeleton JSON.

Checks that edges are canonical: every edge names a real producer, a real
consumer, and a tensor that actually flows between them. Residual and shared-KV
edges are also checked against the nodes they enter.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
SKELETONS = ROOT / "tools/llm/assets/skeletons"
KINDS = {"data", "residual", "shared_kv"}


def validate(path: pathlib.Path) -> list[str]:
    errors: list[str] = []
    data = json.loads(path.read_text())
    nodes = data.get("graph", {}).get("nodes", [])
    edges = data.get("graph", {}).get("edges", [])
    tensors = data.get("tensors", {})
    node_by_id = {node["id"]: node for node in nodes}
    if len(node_by_id) != len(nodes):
        errors.append("duplicate node ids")

    producer: dict[str, str] = {}
    for node in nodes:
        output = node.get("output")
        if not output:
            errors.append(f"{node.get('id')}: missing output")
            continue
        if output in producer:
            errors.append(f"tensor {output} has multiple producers")
        producer[output] = node["id"]

    edge_keys: set[tuple[str, str, str]] = set()
    edges_by_target: dict[tuple[str, str], list[dict]] = {}
    for edge in edges:
        source_id = edge.get("from")
        target_id = edge.get("to")
        tensor_id = edge.get("tensor")
        kind = edge.get("kind", "data")
        label = f"{source_id} -> {target_id} [{tensor_id}]"
        if kind not in KINDS:
            errors.append(f"{label}: unknown kind {kind!r}")
        if source_id not in node_by_id:
            errors.append(f"{label}: source node missing")
            continue
        if target_id not in node_by_id:
            errors.append(f"{label}: target node missing")
            continue
        if tensor_id not in tensors:
            errors.append(f"{label}: tensor missing")
        if producer.get(tensor_id) != source_id:
            errors.append(f"{label}: tensor producer is {producer.get(tensor_id)}, not source")
        key = (source_id, target_id, tensor_id)
        if key in edge_keys:
            errors.append(f"{label}: duplicate edge")
        edge_keys.add(key)
        edges_by_target.setdefault((target_id, tensor_id), []).append(edge)

        source = node_by_id[source_id]
        target = node_by_id[target_id]
        if kind == "data":
            if tensor_id not in target.get("inputs", []):
                errors.append(f"{label}: target does not consume tensor")
        elif kind == "residual":
            if target.get("op") != "input":
                errors.append(f"{label}: residual edge must target an input node")
            if tensor_id in target.get("inputs", []):
                errors.append(f"{label}: residual target unexpectedly consumes tensor")
        elif kind == "shared_kv":
            if target.get("op") != "cache_read":
                errors.append(f"{label}: shared_kv edge must target a cache_read node")
            if target.get("inputs"):
                errors.append(f"{label}: cache_read target should not have inputs")

    # Every computation input must have exactly one explicit incoming edge.
    # Tensors with no producer are external inputs (token ids, position ids,
    # constant masks); they have no source arrow and are allowed here.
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
                errors.append(f"{node['id']}: input {tensor_id} has {len(incoming)} incoming edges")
            expected = producer.get(tensor_id)
            if expected and incoming and incoming[0].get("from") != expected:
                errors.append(f"{node['id']}: input {tensor_id} edge source mismatch")

    # Input and cache_read nodes need the structural edge that feeds them.
    for node in nodes:
        op = node.get("op")
        if op == "input":
            incoming = [e for e in edges if e.get("to") == node["id"] and e.get("kind") == "residual"]
            if not incoming:
                errors.append(f"{node['id']}: input node has no residual edge")
        if op == "cache_read":
            incoming = [e for e in edges if e.get("to") == node["id"] and e.get("kind") == "shared_kv"]
            if not incoming:
                errors.append(f"{node['id']}: cache_read node has no shared_kv edge")

    # Weight references must resolve to a parameter tensor.
    for node in nodes:
        weight = (node.get("attrs") or {}).get("weight")
        if weight:
            tensor = tensors.get(weight)
            if not tensor:
                errors.append(f"{node['id']}: missing weight tensor {weight}")
            elif tensor.get("role") != "parameter":
                errors.append(f"{node['id']}: weight tensor {weight} is not a parameter")

    # The edge graph must be acyclic.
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
        errors.append("graph contains a cycle")

    schedule = (data.get("model") or {}).get("layer_schedule")
    layers = ((data.get("model") or {}).get("config") or {}).get("num_hidden_layers")
    if isinstance(schedule, list) and isinstance(layers, int) and len(schedule) != layers:
        errors.append(f"layer schedule has {len(schedule)} entries, config says {layers}")

    counts: dict[str, int] = {}
    for edge in edges:
        kind = edge.get("kind", "data")
        counts[kind] = counts.get(kind, 0) + 1
    print(
        f"{path.name}: {len(nodes)} nodes, {len(edges)} edges "
        f"({', '.join(f'{k}={v}' for k, v in sorted(counts.items()))}), "
        f"{len(external_inputs)} external inputs, "
        f"{'OK' if not errors else f'{len(errors)} errors'}"
    )
    return errors


def main() -> int:
    paths = sorted(SKELETONS.glob("*.json"))
    if not paths:
        print(f"no skeletons found in {SKELETONS}", file=sys.stderr)
        return 1
    failed = False
    for path in paths:
        errors = validate(path)
        for error in errors:
            print(f"  ERROR: {error}", file=sys.stderr)
        failed = failed or bool(errors)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
