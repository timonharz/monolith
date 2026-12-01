"""Real-1 orchestration checks; artificial fixtures never enter research runs.

The optional source tests reuse read-only, pinned RTL already acquired locally.
They do not download sources, train a model, or invoke an EDA subprocess.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil

import pytest

from monolith import real_pipeline
from monolith.rtl_graph import extract_training_views, extract_yosys_graph, restore_yosys_json


REPOSITORY = Path(__file__).resolve().parents[1]


def _fixture_netlist(top):
    def inverter(source, target):
        return {"type": "$not", "parameters": {"A_WIDTH": "1", "Y_WIDTH": "1"},
                "attributes": {"src": "artificial-test-only.v:1"},
                "port_directions": {"A": "input", "Y": "output"},
                "connections": {"A": [source], "Y": [target]}}
    return {"creator": "artificial test fixture, not corpus evidence", "modules": {
        top: {"attributes": {"top": "1"},
              "ports": {"a": {"direction": "input", "bits": [2]},
                        "y": {"direction": "output", "bits": [4]}},
              "cells": {"original_one": inverter(2, 3), "original_two": inverter(3, 4)},
              "netnames": {"middle": {"bits": [3], "attributes": {}}}}}}


@pytest.fixture
def extracted(tmp_path, monkeypatch):
    """Exercise real extraction/audit, replacing only external elaboration."""
    from monolith import real_eda
    root = tmp_path / "isolated-fixture-run"
    root.mkdir()
    designs = []
    raw_by_top = {}
    for family, top in [("ibex", "ibex_a"), ("ibex", "ibex_b"),
                        ("picorv32", "pico_a"), ("serv", "serv_a"), ("aes", "aes_a")]:
        path = root / "fixture-sources" / (top + ".v")
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"// Artificial orchestration test, family={family}, top={top}\n")
        record = {"path": str(path), "relative_path": path.name, "sha256": real_pipeline._hash(path)}
        designs.append({"design_id": family + "__" + top, "top": top, "source_id": family,
                        "parent_design": family, "family": family, "split_group": family,
                        "commit": "test-fixture-only", "repo_url": "fixture://not-upstream",
                        "authentic_source": True, "augmentation": False,
                        "fixture": True, "files": [str(path)], "source_files": [record]})
        raw_by_top[top] = _fixture_netlist(top)
    sources = {"designs": designs, "fixture": True}
    real_pipeline._write(root / "sources/manifest.json", sources)
    calls = []

    def elaborate(files, top, directory, **kwargs):
        calls.append(top)
        path = Path(directory) / "hierarchical.json"
        real_pipeline._write(path, raw_by_top[top])
        result = {"status": "complete", "hierarchical_json": str(path),
                  "netlist_json": str(path), "tool_calls": 1, "new_tool_calls": 1,
                  "fixture": True}
        real_pipeline._write(Path(directory) / "result.json", result)
        return result

    monkeypatch.setattr(real_eda, "elaborate_rtl", elaborate)
    summary = real_pipeline.extract_corpus(root, sources, max_cells=8, max_views_per_module=3)
    return root, sources, summary, raw_by_top, calls


def test_extraction_preserves_parent_graphs_and_stratifies_shared_real_structure(extracted):
    _, _, result, raw_by_top, calls = extracted
    assert len(calls) == 5
    assert result["status"] == "complete"
    assert result["independent_parent_designs"] == 4
    assert result["elaborated_module_tops"] == 5
    assert result["deduplicated_views"] == 1
    assert result["views_by_split"] == {"train": 2, "validation": 1, "test": 1}
    audit = result["leakage_audit"]
    assert audit["passed"]
    assert audit["heldout_views_seen_in_training"] == 2
    assert audit["exact_attributed_module_overlap"]
    for design in result["designs"]:
        graph = json.loads(Path(design["graph_path"]).read_text())
        assert restore_yosys_json(graph) == raw_by_top[design["top"]]
        assert graph["provenance"]["design_id"] == design["design_id"]
        assert graph["provenance"]["commit"] == design["commit"]
        assert Path(graph["provenance"]["elaboration_result"]).is_file()
        assert graph["labels"] == {}


def test_candidate_target_uses_its_own_graph_even_when_all_its_views_were_deduplicated(extracted):
    _, _, result, _, _ = extracted
    views = [json.loads(line) for line in Path(result["views_path"]).read_text().splitlines()]
    missing_target = "ibex__ibex_b"
    assert all(row["provenance"]["design_id"] != missing_target for row in views)
    candidates = real_pipeline._candidate_designs(result, [missing_target])
    assert candidates[0]["views"]
    for view in candidates[0]["views"]:
        assert view["provenance"]["design_id"] == missing_target
        assert view["source_module"] == "ibex_b"
        assert view["source_cells"] == ["original_one", "original_two"]


def test_completed_extraction_resume_does_not_repeat_external_calls(extracted, monkeypatch):
    from monolith import real_eda
    root, sources, result, _, _ = extracted
    def forbidden(*args, **kwargs):
        raise AssertionError("Completed elaboration repeated")
    monkeypatch.setattr(real_eda, "elaborate_rtl", forbidden)
    resumed = real_pipeline.extract_corpus(root, sources, max_cells=8, max_views_per_module=3)
    assert resumed["new_elaboration_tool_calls_this_invocation"] == 0
    assert resumed["elaboration_tool_calls"] == result["elaboration_tool_calls"] == 5
    assert resumed["views_sha256"] == result["views_sha256"]
    with pytest.raises(ValueError, match="resume"):
        real_pipeline.extract_corpus(root, sources, max_cells=8, max_views_per_module=3, resume=False)
    with pytest.raises(ValueError, match="configuration"):
        real_pipeline.extract_corpus(root, sources, max_cells=4, max_views_per_module=3)


@pytest.mark.parametrize("artifact", ["views", "graph", "netlist"])
def test_extraction_resume_rejects_modified_artifacts(extracted, artifact):
    root, sources, result, _, _ = extracted
    path = Path(result["views_path"] if artifact == "views" else
                result["designs"][0]["graph_path" if artifact == "graph" else "netlist_json"])
    if artifact == "netlist":
        changed = json.loads(path.read_text())
        first_module = next(iter(changed["modules"].values()))
        first_module["cells"]["original_two"]["connections"]["A"] = ["0"]
        path.write_text(json.dumps(changed))
    else:
        path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum|integrity|changed|diverges"):
        real_pipeline.extract_corpus(root, sources, max_cells=8, max_views_per_module=3)


def test_legacy_output_directories_and_marked_archives_are_protected(tmp_path):
    for name in ("monolith-v0", "monolith-v0.1"):
        with pytest.raises(ValueError, match="protected"):
            real_pipeline.run_real1(REPOSITORY / "runs" / name / "must-not-be-created", stop_after="sources")
    (tmp_path / "research_index.json").write_text("{}")
    with pytest.raises(ValueError, match="v0.1"):
        real_pipeline.run_real1(tmp_path, stop_after="sources")


def test_stage_failure_is_recorded_and_successful_resume_clears_stale_error(tmp_path, monkeypatch):
    monkeypatch.setattr(real_pipeline, "_environment", lambda device: {"device_selected": device})
    sources = {"source_count": 4, "fixture": True}
    def fail(*args, **kwargs):
        raise RuntimeError("test-only interrupted acquisition")
    monkeypatch.setattr(real_pipeline, "_source_stage", fail)
    with pytest.raises(RuntimeError, match="test-only"):
        real_pipeline.run_real1(tmp_path, stop_after="sources", device="cpu")
    path = tmp_path / "real1_index.json"
    failed = json.loads(path.read_text())
    assert failed["status"] == "failed"
    assert "test-only interrupted acquisition" in failed["error"]
    monkeypatch.setattr(real_pipeline, "_source_stage", lambda *args: sources)
    result = real_pipeline.run_real1(tmp_path, stop_after="sources", device="cpu")
    assert result["completed_through"] == "sources"
    resumed = json.loads(path.read_text())
    assert resumed["status"] == "partial"
    assert "error" not in resumed
    assert resumed["sources"] == sources
    with pytest.raises(ValueError, match="configuration"):
        real_pipeline.run_real1(tmp_path, stop_after="sources", device="cpu", seed=23)


def test_keyboard_interrupt_preserves_stage_failure_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(real_pipeline, "_environment", lambda device: {})
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt()
    monkeypatch.setattr(real_pipeline, "_source_stage", interrupt)
    with pytest.raises(KeyboardInterrupt):
        real_pipeline.run_real1(tmp_path, stop_after="sources")
    saved = json.loads((tmp_path / "real1_index.json").read_text())
    assert saved["status"] == "interrupted"
    assert saved["error"].startswith("KeyboardInterrupt")


@pytest.fixture
def actual_manifest(tmp_path):
    from monolith.real_sources import acquire_sources
    path = REPOSITORY / "runs/monolith-real-1/sources/manifest.json"
    if not path.is_file():
        pytest.skip("Optional acquired authentic RTL corpus is absent")
    manifest = json.loads(path.read_text())
    destination = tmp_path / "read-only-upstream-copy"
    for source in manifest["sources"]:
        for record in source["source_files"]:
            copied = destination / "sources" / source["source_id"] / record["relative_path"]
            copied.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(record["path"], copied)
    return acquire_sources(destination, source_ids=manifest["specification"]["selected_sources"],
                           allow_download=False)


def test_reused_authentic_manifest_is_idempotent_and_verifies_bytes(tmp_path, actual_manifest):
    external = Path(actual_manifest["manifest_path"])
    root = tmp_path / "run"
    first = real_pipeline._source_stage(root, external)
    assert first["source_count"] == 4
    before = (root / "sources/manifest.json").read_bytes()
    second = real_pipeline._source_stage(root, external)
    assert second == first
    assert (root / "sources/manifest.json").read_bytes() == before
    changed = copy.deepcopy(actual_manifest)
    changed["sources"][0]["source_files"][0]["sha256"] = "0" * 64
    real_pipeline._write(external, changed)
    with pytest.raises(ValueError, match="integrity|checksum|SHA|sha256|metadata|manifest"):
        real_pipeline._source_stage(root, external)


@pytest.mark.parametrize("field,value", [("family", "wrong-family"), ("commit", "0" * 40),
                                         ("augmentation", True), ("authentic_source", False)])
def test_reuse_rejects_design_provenance_that_disagrees_with_its_verified_parent(
        tmp_path, actual_manifest, field, value):
    changed = copy.deepcopy(actual_manifest)
    changed["designs"][0][field] = value
    path = Path(actual_manifest["manifest_path"])
    real_pipeline._write(path, changed)
    with pytest.raises(ValueError, match="design|parent|provenance|authentic|catalog|source|metadata|manifest"):
        real_pipeline._source_stage(tmp_path / "run", path)


@pytest.mark.parametrize("field", ["files", "dependency_files"])
def test_reuse_rejects_unverified_compile_inputs(tmp_path, actual_manifest, field):
    changed = copy.deepcopy(actual_manifest)
    unverified = tmp_path / "not-from-pinned-upstream.v"
    unverified.write_text("// Artificial test-only source; never acquired from upstream\n")
    changed["designs"][0][field] = [str(unverified)]
    path = Path(actual_manifest["manifest_path"])
    real_pipeline._write(path, changed)
    with pytest.raises(ValueError, match="design|parent|provenance|unverified|catalog|source|compile|metadata|manifest"):
        real_pipeline._source_stage(tmp_path / "run", path)


def test_reusing_the_destination_manifest_does_not_hash_it_into_itself(tmp_path, actual_manifest):
    path = Path(actual_manifest["manifest_path"])
    root = path.parent.parent
    before = path.read_bytes()
    real_pipeline._source_stage(root, path.parent)
    real_pipeline._source_stage(root, path)
    assert path.read_bytes() == before


def test_actual_extracted_graph_tensors_exclude_source_identity_and_raw_bit_numbers():
    import torch
    from monolith.real_learning import _fit_metadata, encode_records
    path = REPOSITORY / "runs/monolith-real-1/extraction/graphs/serv__serv_alu.json"
    if not path.is_file():
        pytest.skip("Optional authentic SERV graph has not been extracted")
    graph = json.loads(path.read_text())
    view = next(row for row in extract_training_views(graph, max_cells=8, max_views_per_module=2)
                if row["trainable"] and row["edges"])
    view["split"] = "train"
    metadata = _fit_metadata([view], seed=11, hidden=32)
    changed = copy.deepcopy(view)
    changed.update(view_id="hidden-identity", source_module="hidden-name", source_cells=[],
                   topology_fingerprint="hidden-hash", attributed_fingerprint="hidden-hash",
                   parent_netlist_sha256="hidden-hash", overlap_to_train="hidden-value",
                   provenance={"family": "hidden-family", "design_id": "hidden-parent"},
                   nets=[], boundary={"all": "hidden-geometry"}, duplicate_origins=[])
    for node in changed["nodes"]:
        node.update(source_cell="hidden-cell", attributes={"src": "hidden-source.v"},
                    source_node_id=91823, hierarchical_definition_fingerprints={"attributed": "hidden-hash"})
        for port in node["ports"].values():
            port["bits"] = [100000 + i for i in range(port["width"])]
    for edge in changed["edges"]:
        edge["bit_pairs"] = []
    original, renamed = encode_records([view], metadata), encode_records([changed], metadata)
    assert original.keys() == renamed.keys()
    for key in original:
        assert torch.equal(original[key], renamed[key]), key
