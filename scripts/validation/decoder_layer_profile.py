#!/usr/bin/env python3
"""Summarize opt-in decoder-layer QNN diagnostics, not benchmark latency.

Unit/event constants are from QAIRT 2.48 QnnProfile.h and HTP/QnnHtpProfile.h.
Inclusive graph events and alternate profiling trees are never added to node
cycles. Even disjoint op work cycles can overlap in wall time on the HTP.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

PREFIX = "DECODER_LAYER_PROFILE_"
UNITS = {0: "unspecified", 1: "microseconds", 2: "bytes", 3: "cycles",
         4: "count", 5: "object", 6: "none"}
EVENT_TYPES = {
    100: "init", 300: "finalize", 400: "execute", 404: "node",
    405: "queue_wait", 406: "preprocess", 407: "device", 408: "postprocess",
    500: "deinit", 600: "trace", 1002: "context_host_rpc",
    1003: "context_htp_rpc", 1004: "context_accelerator",
    3001: "host_rpc", 3002: "htp_rpc", 3003: "accelerator_cycles",
    3004: "accelerator_including_wait", 3005: "accelerator_misc",
    3006: "yield_release", 3007: "yield_wait", 3008: "yield_restore",
    3009: "yield_count", 3010: "vtcm_acquire", 3011: "resource_power_up",
    3012: "accelerator_excluding_wait", 5001: "node_wait",
    4001: "deinit_host_rpc", 4002: "deinit_htp_rpc", 4003: "deinit_accelerator",
    5002: "node_overlap", 5003: "node_wait_overlap", 5004: "node_resource_mask",
    5005: "critical_background_op", 5006: "wait_background_op",
    6001: "critical_path_cycles", 8001: "hvx_threads",
}
EXECUTE_FIELDS = {"layer", "position", "rows", "sequence_length", "level", "graph_ns", "status"}
SUMMARY_FIELDS = {"layer", "position", "rows", "events", "collection_ns", "complete"}
EVENT_FIELDS = {"layer", "position", "rows", "id", "parent", "depth", "type", "unit", "value", "identifier"}
MAX_EVENTS = 16384
WORK_CATEGORIES = ("projection", "mlp", "encode_append_attention", "other_glue",
                   "conversions_layout_io", "unknown")
NODE_CATEGORY = {
    **dict.fromkeys(("q_proj", "k_proj", "v_proj", "o_proj"), "projection"),
    **dict.fromkeys(("gate_proj", "up_proj", "down_proj", "silu_multiply"), "mlp"),
    "encode_attention": "encode_append_attention",
    **dict.fromkeys(("attention_norm_node", "q_rope", "k_rope", "residual_norm",
                    "output_residual"), "other_glue"),
    **dict.fromkeys(("v_cast", "context_cast", "attention_norm_2d", "q_proj_4d", "k_proj_4d",
                    "v_proj_4d", "context_2d", "o_proj_4d", "mlp_norm_2d", "gate_proj_4d",
                    "up_proj_4d", "gated_2d", "down_proj_4d"), "conversions_layout_io"),
}


def node_category(identifier: str | None) -> tuple[str | None, str]:
    """Match graph-composer names, not broad substrings in backend-generated ops."""
    if identifier is None:
        return None, "unknown"
    name = re.sub(r"(?::OpId_[0-9]+)? \((?:cycles|us|microseconds)\)$", "", identifier)
    if re.fullmatch(r"(?:Input|Output) OpId_[0-9]+", name):
        return name, "conversions_layout_io"
    return name, NODE_CATEGORY.get(name, "unknown")


def node_work_groups(events: list[dict]) -> list[dict]:
    """Independent tree/unit groups; sums describe node work, never wall latency."""
    by_id = {event["id"]: event for event in events}
    nonleaf = set()
    for event in events:
        if event["type"] == 404:
            parent = event["parent"]
            while parent is not None:
                nonleaf.add(parent)
                parent = by_id[parent]["parent"]
    groups = {}
    for event in events:
        if event["type"] != 404 or event["id"] in nonleaf or event["unit"] not in (1, 3):
            continue
        ancestor, scope = event, event
        while ancestor["parent"] is not None:
            ancestor = by_id[ancestor["parent"]]
            scope = ancestor
            if scope["type"] in (3003, 3004, 3012, 6001):
                break
        group = groups.setdefault((scope["id"], event["unit"]), {
            "scope_event_id": scope["id"], "scope_category": scope["category"],
            "scope_identifier": scope["identifier"],
            "unit": event["unit"], "unit_name": event["unit_name"], "nodes": [],
            "work_by_category": dict.fromkeys(WORK_CATEGORIES, 0)})
        name, category = node_category(event["identifier"])
        group["nodes"].append({"event_id": event["id"], "identifier": event["identifier"],
                               "composer_node": name, "category": category, "value": event["value"]})
        group["work_by_category"][category] += event["value"]
    for group in groups.values():
        total = sum(group["work_by_category"].values())
        group["leaf_node_work_sum"] = total
        group["work_share_by_category"] = {
            key: value / total if total else None for key, value in group["work_by_category"].items()}
        group["share_scope"] = "same-tree same-unit leaf-node work; not wall-time contribution"
    return list(groups.values())


def _uint(value: object, label: str, maximum: int = 2**64 - 1) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{label} must be an unsigned integer")
    return value


def _pairs(text: str, fields: set[str]) -> dict:
    result = {}
    for token in text.split():
        match = re.fullmatch(r"([a-z_]+)=([0-9]+)", token)
        if not match or match[1] in result:
            raise ValueError("malformed or duplicate profile key/value")
        result[match[1]] = _uint(int(match[2]), match[1])
    if set(result) != fields:
        raise ValueError("unexpected or missing profile fields")
    return result


def _json_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate event field: {key}")
        result[key] = value
    return result


def _event(text: str, invocation: dict, ancestors: list[int], seen: set[int]) -> dict:
    event = json.loads(text, object_pairs_hook=_json_object)
    if not isinstance(event, dict) or set(event) != EVENT_FIELDS:
        raise ValueError("unexpected or missing event fields")
    for key in EVENT_FIELDS - {"parent", "identifier"}:
        _uint(event[key], key, 2**64 - 1 if key in {"id", "value"} else 2**32 - 1)
    if event["parent"] is not None:
        _uint(event["parent"], "parent")
    if event["identifier"] is not None and not isinstance(event["identifier"], str):
        raise ValueError("event identifier must be string or null")
    if event["identifier"] is not None and len(event["identifier"]) > 65536:
        raise ValueError("event identifier exceeds diagnostic limit")
    if any(event[key] != invocation[key] for key in ("layer", "position", "rows")):
        raise ValueError("event identity differs from active invocation")
    depth = event["depth"]
    if event["id"] in seen or depth > 32 or depth > len(ancestors):
        raise ValueError("invalid event tree: duplicate id or depth")
    expected_parent = ancestors[depth - 1] if depth else None
    if event["parent"] != expected_parent:
        raise ValueError("invalid event tree: parent/depth or traversal mismatch")
    ancestors[depth:] = [event["id"]]
    seen.add(event["id"])
    event["unit_name"] = UNITS.get(event["unit"], f"backend_{event['unit']}")
    # The generic API explicitly defines a microsecond default for these four
    # types only. Do not invent units for unspecified backend/node events.
    event["effective_unit_name"] = (
        "microseconds" if event["unit"] == 0 and event["type"] in {100, 300, 400, 500}
        else event["unit_name"]
    )
    event["category"] = EVENT_TYPES.get(event["type"], f"backend_event_{event['type']}")
    return event


def _finish(invocation: dict, summary: dict) -> dict:
    if any(summary[key] != invocation[key] for key in ("layer", "position", "rows")):
        raise ValueError("summary identity differs from active invocation")
    events = invocation["events"]
    if summary["complete"] != 1 or summary["events"] != len(events) or not events:
        raise ValueError("incomplete profile summary or event count mismatch")
    by_id = {event["id"]: event for event in events}
    # Exclude a cycle NODE if it has any descendant NODE, even when a child
    # uses microseconds: adding that parent would mix an inclusive measure.
    nonleaf_nodes = set()
    for event in events:
        if event["type"] == 404:
            parent = event["parent"]
            while parent is not None:
                nonleaf_nodes.add(parent)
                parent = by_id[parent]["parent"]
    groups: dict[int, list[dict]] = {}
    for event in events:
        if event["type"] != 404 or event["unit"] != 3 or event["id"] in nonleaf_nodes:
            continue
        # Keep alternate accelerator/critical-path representations separate.
        scope = event
        ancestor = event
        while ancestor["parent"] is not None:
            ancestor = by_id[ancestor["parent"]]
            scope = ancestor
            if ancestor["type"] in {3003, 6001}:
                break
        groups.setdefault(scope["id"], []).append(event)
    cycle_groups = []
    for scope_id, leaves in groups.items():
        cycle_groups.append({
            "scope_event_id": scope_id,
            "scope_category": by_id[scope_id]["category"],
            "leaf_node_count": len(leaves),
            "leaf_node_work_cycles": sum(event["value"] for event in leaves),
            "high_cost_leaf_nodes": sorted(leaves, key=lambda event: event["value"], reverse=True)[:20],
        })
    categories: dict[str, list[int]] = {}
    for event in events:
        categories.setdefault(event["category"], []).append(event["id"])
    return {
        **invocation, "collection_ns": summary["collection_ns"], "complete": True,
        "event_ids_by_category": categories,
        "per_op_events_present": any(event["type"] == 404 for event in events),
        "per_op_cycle_leaves_present": bool(cycle_groups),
        "node_cycle_groups": cycle_groups,
        "node_work_groups": node_work_groups(events),
    }


def parse_profile(log: str) -> dict:
    """Reject partial diagnostics; accept unrelated ordinary runner log lines."""
    invocations = []
    contexts = []
    active = None
    ancestors: list[int] = []
    seen: set[int] = set()
    for line_number, line in enumerate(log.splitlines(), 1):
        if PREFIX not in line:
            continue
        # Native diagnostics are full lines. Embedded markers indicate a
        # truncated/interleaved stream and must not silently become evidence.
        if not line.startswith(PREFIX):
            raise ValueError(f"line {line_number}: malformed profile marker")
        kind, separator, payload = line[len(PREFIX):].partition(" ")
        try:
            if not separator:
                raise ValueError("profile marker lacks payload")
            if kind == "EXECUTE":
                if active is not None:
                    raise ValueError("execute before previous summary")
                active = _pairs(payload, EXECUTE_FIELDS)
                if (active["status"] != 0 or active["level"] not in {1, 2, 7001}
                        or active["rows"] == 0 or active["graph_ns"] == 0
                        or active["sequence_length"] != active["position"] + active["rows"]):
                    raise ValueError("failed or invalid profile execution")
                active.update(invocation_index=len(invocations), events=[])
                ancestors, seen = [], set()
            elif kind == "EVENT":
                if active is None or len(active["events"]) >= MAX_EVENTS:
                    raise ValueError("event outside execute or too many events")
                active["events"].append(_event(payload, active, ancestors, seen))
            elif kind == "SUMMARY":
                if active is None:
                    raise ValueError("summary outside execute")
                invocations.append(_finish(active, _pairs(payload, SUMMARY_FIELDS)))
                active = None
            elif kind == "CONTEXT":
                if active is not None:
                    raise ValueError("context record interrupts execution")
                context = _pairs(payload, {"context", "first_layer", "graph_count", "create_ns", "status"})
                if context["status"] != 0 or context["graph_count"] == 0:
                    raise ValueError("failed or invalid context creation")
                contexts.append(context)
            else:
                raise ValueError(f"unknown or failed profile marker: {kind}")
        except (ValueError, TypeError) as error:
            raise ValueError(f"line {line_number}: {error}") from error
    if active is not None or not invocations:
        raise ValueError("incomplete or absent decoder-layer profiling")
    return {
        "schema_version": 1,
        "scope": "diagnostic_full_decoder_layer_graph",
        "warning": "Profiled graph wall time includes QNN overhead. Node work cycles may overlap; inclusive and alternate trees are not summed.",
        "unit_source": "QAIRT 2.48 QnnProfile.h and HTP/QnnHtpProfile.h",
        "invocation_count": len(invocations),
        "graph_wall_ns_total": sum(item["graph_ns"] for item in invocations),
        "collection_ns_total": sum(item["collection_ns"] for item in invocations),
        "contexts": contexts,
        "invocations": invocations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner-log", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if (args.runner_log.resolve() == args.output.resolve()
            or (args.output.exists() and args.runner_log.samefile(args.output))):
        parser.error("output must differ from runner log")
    raw = args.runner_log.read_bytes()
    try:
        report = parse_profile(raw.decode("utf-8"))
    except (ValueError, UnicodeError) as error:
        parser.error(str(error))
    report["provenance"] = {
        "runner_log": str(args.runner_log.resolve()),
        "runner_log_bytes": len(raw),
        "runner_log_sha256": hashlib.sha256(raw).hexdigest(),
        "analyzer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
