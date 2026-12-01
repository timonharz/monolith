"""Small parser fixtures are never admitted into the source training corpus."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from monolith.architecture_extraction import extract_observed_architecture, architecture_source_views
from monolith.architecture_graph import require_valid_architecture


@pytest.fixture
def source_design(tmp_path):
    source = tmp_path / "test-only.v"
    source.write_text("// Parser fixture only, not a research corpus source\n")
    raw = {"modules": {"top": {
        "ports": {"a": {"direction": "input", "bits": [2, 3]}, "b": {"direction": "input", "bits": [4, 5]},
                  "clk": {"direction": "input", "bits": [6]}, "y": {"direction": "output", "bits": [11, 12, 13, 14]}},
        "cells": {
            "mul": {"type": "$mul", "connections": {"A": [2, 3], "B": [4, 5], "Y": [7, 8, 9, 10]},
                    "port_directions": {"A": "input", "B": "input", "Y": "output"},
                    "parameters": {"A_SIGNED": "1", "B_SIGNED": "1"}, "attributes": {"src": "test-only.v:2"}},
            "pipeline": {"type": "$dff", "connections": {"D": [7, 8, 9, 10], "Q": [11, 12, 13, 14], "CLK": [6]},
                         "port_directions": {"D": "input", "Q": "output", "CLK": "input"}, "parameters": {}}},
        "netnames": {"product": {"bits": [7, 8, 9, 10]}}}}}
    path = tmp_path / "hierarchy.json"
    path.write_text(json.dumps(raw))
    return {"design_id": "fixture__top", "source_id": "fixture", "family": "fixture", "parent_design": "fixture",
            "top": "top", "hierarchical_json": str(path), "authentic_source": True, "augmentation": False,
            "training_eligible": False, "training_admitted": False, "source_commit": "test-only",
            "source_files": [{"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}]}


def test_source_width_hierarchy_register_and_bit_witnesses_are_preserved(source_design):
    graph = extract_observed_architecture(source_design)
    assert graph["mode"] == "observed" and "program" not in graph and "workload" not in graph
    assert graph["labels"] == {} and graph["training_eligible"] is False
    arithmetic = next(node for node in graph["nodes"] if node["kind"] == "mul")
    pipeline = next(node for node in graph["nodes"] if node["kind"] == "bank")
    assert arithmetic["input_bits"] == 2 and arithmetic["output_bits"] == 4 and arithmetic["signed"]
    assert arithmetic["latency"] == 0 and pipeline["latency"] == 1
    transfer = next(edge for edge in graph["edges"] if edge["src"] == arithmetic["id"] and edge["dst"] == pipeline["id"])
    assert transfer["width"] == 4 and transfer["port"] == "write"
    assert {row["net_bit"] for row in transfer["connections"]} == {7, 8, 9, 10}
    assert require_valid_architecture(graph)["symbolic_correct"] is None
    views = architecture_source_views(graph)
    assert len(views) == 1 and views[0]["independent_architecture"] is False
    assert views[0]["sample_kind"] == "authentic_architecture_view"


def test_source_integrity_and_authenticity_are_required(source_design):
    changed = copy.deepcopy(source_design)
    changed["augmentation"] = True
    with pytest.raises(ValueError, match="original"):
        extract_observed_architecture(changed)
    Path(source_design["source_files"][0]["path"]).write_text("changed")
    with pytest.raises(ValueError, match="bytes changed"):
        extract_observed_architecture(source_design)


def test_unknown_port_directions_are_not_guessed(source_design):
    path = Path(source_design["hierarchical_json"])
    raw = json.loads(path.read_text())
    raw["modules"]["top"]["cells"]["mul"]["port_directions"].pop("A")
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="unknown or bidirectional"):
        extract_observed_architecture(source_design)


def test_real_corpus_keeps_admission_and_family_holdout_separate():
    path = Path(__file__).resolve().parents[1] / "runs/monolith-v0.3/corpus/summary.json"
    if not path.exists():
        pytest.skip("Optional real v0.3 corpus not acquired")
    summary = json.loads(path.read_text())
    assert summary["independent_training_families"] == ["nvdla_cmac", "voldemoriarty_matmul"]
    assert summary["independent_heldout_families"] == ["alexforencich_dsp"]
    assert summary["split_leakage_audit"]["passed"]
    records = [json.loads(line) for line in Path(summary["records_path"]).read_text().splitlines()]
    assert records and all(row["training_eligible"] and row["training_admitted"] for row in records)
    assert all(row["mode"] == "observed" and "program" not in row for row in records)
    assert all(row["provenance"]["family"] != "tms_systolic" for row in records)
    assert all(row["provenance"].get("source_preparation_sha256") and row["provenance"].get("source_manifest_sha256") for row in records)
    assert any(row["family"] == "tms_systolic" for row in summary["external_reference_graphs"])


def test_preparation_resume_keeps_provenance_bytes_frozen(tmp_path):
    from monolith.architecture_sources import _freeze_preparation
    path = tmp_path / "preparation.json"
    first = {"source": {"commit": "fixed"}, "new_tool_invocations": 1,
             "job": {"output_sha256": "fixed", "reused": False, "new_tool_calls": 1}}
    _freeze_preparation(path, first)
    before = path.read_bytes()
    resumed = copy.deepcopy(first)
    resumed["new_tool_invocations"] = 0
    resumed["job"].update(reused=True, new_tool_calls=0)
    _freeze_preparation(path, resumed)
    assert path.read_bytes() == before
    resumed["job"]["output_sha256"] = "different"
    with pytest.raises(ValueError, match="Canonical"):
        _freeze_preparation(path, resumed)
