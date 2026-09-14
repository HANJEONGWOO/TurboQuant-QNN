from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from scripts.validation.decoder_layer_profile import main, node_category, parse_profile


def event(event_id: int, parent: int | None, depth: int, event_type: int,
          unit: int, value: int, name: str | None = "node") -> str:
    return "DECODER_LAYER_PROFILE_EVENT " + json.dumps({
        "layer": 0, "position": 0, "rows": 128, "id": event_id,
        "parent": parent, "depth": depth, "type": event_type,
        "unit": unit, "value": value, "identifier": name,
    }) + "\n"


def execution(events: list[str] | None = None) -> str:
    if events is None:
        events = [
            event(1, None, 0, 400, 1, 2000, "graph"),
            event(2, 1, 1, 3003, 3, 900000, "accelerator"),
            event(3, 2, 2, 404, 3, 100000, "q_proj"),
            event(4, 2, 2, 404, 3, 200000, "TqDecoderHeadNormRope"),
            event(5, 1, 1, 3004, 1, 1800, "accelerator us"),
            event(6, 1, 1, 3001, 1, 1950, "host RPC"),
        ]
    return (
        "DECODER_LAYER_PROFILE_EXECUTE layer=0 position=0 rows=128 "
        "sequence_length=128 level=2 graph_ns=2500000 status=0\n"
        + "".join(events)
        + "DECODER_LAYER_PROFILE_SUMMARY layer=0 position=0 rows=128 "
        f"events={len(events)} collection_ns=5000 complete=1\n"
    )


def test_realistic_hierarchy_inclusive_events_are_not_summed() -> None:
    result = parse_profile(execution())
    invocation = result["invocations"][0]
    assert result["graph_wall_ns_total"] == 2500000
    assert result["collection_ns_total"] == 5000
    assert invocation["node_cycle_groups"][0]["leaf_node_work_cycles"] == 300000
    assert invocation["node_cycle_groups"][0]["high_cost_leaf_nodes"][0]["identifier"] == "TqDecoderHeadNormRope"
    assert invocation["event_ids_by_category"]["host_rpc"] == [6]
    assert invocation["events"][4]["unit_name"] == "microseconds"


def test_repeated_identical_position_layer_and_event_ids_are_separate_invocations() -> None:
    result = parse_profile("ordinary runner output\n" + execution() + execution())
    assert result["invocation_count"] == 2
    assert [item["invocation_index"] for item in result["invocations"]] == [0, 1]
    assert result["graph_wall_ns_total"] == 5000000


def test_nested_nodes_and_alternate_trees_remain_disjoint() -> None:
    result = parse_profile(execution([
        event(1, None, 0, 400, 1, 900),
        event(2, 1, 1, 3003, 3, 9000),
        event(3, 2, 2, 404, 3, 3000, "inclusive"),
        event(4, 3, 3, 404, 3, 1000, "leaf"),
        event(5, 4, 4, 5004, 4, 1, "resource metadata"),
        event(6, 1, 1, 6001, 3, 5000, "alternate critical path"),
        event(7, 6, 2, 404, 3, 750, "leaf"),
    ]))
    groups = result["invocations"][0]["node_cycle_groups"]
    assert [group["leaf_node_work_cycles"] for group in groups] == [1000, 750]
    assert [group["scope_event_id"] for group in groups] == [2, 6]
    assert "node_cycles_total" not in result


def test_microsecond_child_excludes_inclusive_cycle_parent() -> None:
    result = parse_profile(execution([
        event(1, None, 0, 400, 1, 900),
        event(2, 1, 1, 404, 3, 3000),
        event(3, 2, 2, 404, 1, 1),
    ]))["invocations"][0]
    assert result["per_op_events_present"] is True
    assert result["per_op_cycle_leaves_present"] is False


def test_basic_profile_without_nodes_is_valid_and_reports_absent() -> None:
    result = parse_profile(execution([event(1, None, 0, 400, 1, 900)]).replace("level=2", "level=1"))
    assert result["invocations"][0]["node_cycle_groups"] == []
    assert result["invocations"][0]["per_op_events_present"] is False


def test_units_not_inferred_from_event_category_or_mixed_in_cycle_sum() -> None:
    result = parse_profile(execution([
        event(1, None, 0, 400, 0, 900),
        event(2, 1, 1, 404, 2, 2000, "bytes are not cycles"),
        event(3, 1, 1, 404, 0, 3000, "unspecified node"),
        event(4, 1, 1, 19001, 1001, 4000, None),
    ]))["invocations"][0]
    assert result["events"][0]["effective_unit_name"] == "microseconds"
    assert result["events"][2]["effective_unit_name"] == "unspecified"
    assert result["events"][3]["unit_name"] == "backend_1001"
    assert result["node_cycle_groups"] == []


@pytest.mark.parametrize("mutate", [
    lambda log: log[:log.index("DECODER_LAYER_PROFILE_SUMMARY")],
    lambda log: log.replace("complete=1", "complete=0"),
    lambda log: log.replace("events=6", "events=5"),
    lambda log: log.replace("status=0", "status=1"),
    lambda log: log.replace("graph_ns=2500000", "graph_ns=0"),
    lambda log: log.replace("sequence_length=128", "sequence_length=129"),
    lambda log: log.replace("level=2", "level=19"),
    lambda log: log.replace('"id": 3', '"id": 2'),
    lambda log: log.replace('"parent": 2', '"parent": 99', 1),
    lambda log: log.replace('"depth": 2', '"depth": 4', 1),
    lambda log: log.replace('"unit": 3', '"unit": true', 1),
    lambda log: log.replace('"value": 100000', '"value": -1'),
    lambda log: log.replace('"position": 0', '"position": 128', 1),
    lambda log: log.replace('"id": 3', '"id": 3, "id": 3'),
    lambda log: log.replace(" rows=128 ", " rows=128 rows=128 ", 1),
    lambda log: log.replace("DECODER_LAYER_PROFILE_EVENT {", "DECODER_LAYER_PROFILE_EVENT !", 1),
    lambda log: log.replace("DECODER_LAYER_PROFILE_EVENT", "oops DECODER_LAYER_PROFILE_EVENT", 1),
    lambda log: log + "DECODER_LAYER_PROFILE_ERROR operation=profileFree rc=1\n",
    lambda log: log + "DECODER_LAYER_PROFILE_UNKNOWN value=1\n",
])
def test_malformed_incomplete_failed_or_forged_evidence_is_rejected(mutate) -> None:
    with pytest.raises(ValueError):
        parse_profile(mutate(execution()))


def test_preorder_tree_cannot_reopen_finished_branch() -> None:
    with pytest.raises(ValueError, match="parent/depth"):
        parse_profile(execution([
            event(1, None, 0, 400, 1, 900),
            event(2, 1, 1, 404, 3, 200),
            event(3, 1, 1, 404, 3, 300),
            event(4, 2, 2, 404, 3, 50),
        ]))


@pytest.mark.parametrize("text", ["", "normal unprofiled run\n", execution([]),
                                       event(1, None, 0, 400, 1, 5),
                                       "DECODER_LAYER_PROFILE_SUMMARY complete=1\n"])
def test_missing_execution_or_empty_profile_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        parse_profile(text)


def test_context_preparation_is_separate_from_graph_wall_time() -> None:
    result = parse_profile(
        "DECODER_LAYER_PROFILE_CONTEXT context=0 first_layer=0 graph_count=4 create_ns=500000 status=0\n"
        + execution())
    assert result["contexts"][0]["create_ns"] == 500000
    assert result["graph_wall_ns_total"] == 2500000


def test_cli_records_exact_log_hash_and_writes_no_report_on_failure(tmp_path: Path) -> None:
    log = tmp_path / "runner.log"
    output = tmp_path / "profile.json"
    raw = execution().replace("\n", "\r\n").encode()
    log.write_bytes(raw)
    assert main(["--runner-log", str(log), "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["provenance"]["runner_log_sha256"] == hashlib.sha256(raw).hexdigest()
    assert report["provenance"]["runner_log_bytes"] == len(raw)
    assert len(report["provenance"]["analyzer_sha256"]) == 64
    before = output.read_bytes()
    log.write_text("incomplete\n")
    with pytest.raises(SystemExit):
        main(["--runner-log", str(log), "--output", str(output)])
    assert output.read_bytes() == before


def test_cli_cannot_overwrite_input(tmp_path: Path) -> None:
    log = tmp_path / "runner.log"
    log.write_text(execution())
    with pytest.raises(SystemExit):
        main(["--runner-log", str(log), "--output", str(log)])
    assert log.read_text() == execution()


def test_cli_cannot_overwrite_hardlinked_input(tmp_path: Path) -> None:
    log = tmp_path / "runner.log"
    output = tmp_path / "hardlink.json"
    log.write_text(execution())
    os.link(log, output)
    with pytest.raises(SystemExit):
        main(["--runner-log", str(log), "--output", str(output)])
    assert log.read_text() == execution()


@pytest.mark.parametrize("name,category", [
    ("q_proj:OpId_31 (cycles)", "projection"),
    ("q_proj_4d:OpId_42 (cycles)", "conversions_layout_io"),
    ("gate_proj:OpId_59 (cycles)", "mlp"),
    ("silu_multiply:OpId_68 (cycles)", "mlp"),
    ("encode_attention:OpId_48 (cycles)", "encode_append_attention"),
    ("q_rope:OpId_45 (cycles)", "other_glue"),
    ("Input OpId_2 (cycles)", "conversions_layout_io"),
    ("unknown_q_proj:OpId_31 (cycles)", "unknown"),
    (None, "unknown"),
])
def test_node_categories_match_composer_names_not_substrings(name, category) -> None:
    assert node_category(name)[1] == category


def test_node_work_categories_preserve_units_and_alternate_scopes() -> None:
    result = parse_profile(execution([
        event(1, None, 0, 3003, 3, 9000),
        event(2, 1, 1, 404, 3, 3000, "inclusive"),
        event(3, 2, 2, 404, 3, 1000, "q_proj:OpId_31 (cycles)"),
        event(4, 1, 1, 404, 3, 2000, "unmapped"),
        event(5, None, 0, 6001, 3, 5000),
        event(6, 5, 1, 404, 3, 750, "q_proj:OpId_31 (cycles)"),
        event(7, None, 0, 3004, 1, 100),
        event(8, 7, 1, 404, 1, 20, "q_proj:OpId_31 (us)"),
        event(9, None, 0, 4001, 1, 10),
    ]))["invocations"][0]
    groups = result["node_work_groups"]
    assert [(g["scope_category"], g["unit"], g["leaf_node_work_sum"]) for g in groups] == [
        ("accelerator_cycles", 3, 3000), ("critical_path_cycles", 3, 750),
        ("accelerator_including_wait", 1, 20)]
    assert groups[0]["work_by_category"]["projection"] == 1000
    assert groups[0]["work_by_category"]["unknown"] == 2000
    assert groups[0]["work_share_by_category"]["projection"] == pytest.approx(1 / 3)
    assert result["event_ids_by_category"]["deinit_host_rpc"] == [9]
