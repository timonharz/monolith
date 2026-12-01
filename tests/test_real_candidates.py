"""Circuit fixtures here are test-only; never authentic training examples."""
import copy
import json
from pathlib import Path

import pytest

from monolith import real_candidates as candidates
from monolith.rtl_graph import extract_training_views, extract_yosys_graph


def cell(kind, a, b, y):
    return {"type": kind, "parameters": {"A_WIDTH": format(len(a), "032b"), "B_WIDTH": format(len(b), "032b"),
            "Y_WIDTH": format(len(y), "032b"), "A_SIGNED": "0", "B_SIGNED": "0"},
            "attributes": {"src": "test-fixture.v:1"}, "port_directions": {"A": "input", "B": "input", "Y": "output"},
            "connections": {"A": a, "B": b, "Y": y}}


def fixture_netlist(redundant=False):
    gates = {"g0": cell("$and", [2, 3], [2, 3] if redundant else [4, 5], [6, 7])}
    ports = {"a": {"direction": "input", "bits": [2, 3]}, "y": {"direction": "output", "bits": [6, 7]}}
    if not redundant:
        ports["b"] = {"direction": "input", "bits": [4, 5]}
        gates["g1"] = cell("$or", [6, 7], [4, 5], [8, 9])
        ports["y"]["bits"] = [8, 9]
    return {"modules": {"fixture": {"attributes": {"top": "1"}, "ports": ports, "cells": gates,
                                    "netnames": {name: {"bits": value["bits"].copy(), "hide_name": 0, "attributes": {}}
                                                 for name, value in ports.items()}}}}


def views(netlist):
    graph = extract_yosys_graph(netlist, {"family": "test-only", "design_id": "test-only", "source_id": "test-only"}, top="fixture")
    return extract_training_views(graph, min_cells=1)


def write_json(path, data):
    path.write_text(json.dumps(data))
    return path


def test_type_grammar_rejects_wrong_interfaces_and_does_not_modify_source():
    original = fixture_netlist()
    saved = copy.deepcopy(original)
    edit = {"kind": "cell_type", "cell": "g0", "replacement_type": "$xor"}
    changed = candidates.apply_edit(original, "fixture", edit)
    assert changed["modules"]["fixture"]["cells"]["g0"]["type"] == "$xor"
    assert original == saved
    with pytest.raises(ValueError):
        candidates.apply_edit(original, "fixture", {**edit, "replacement_type": "$mul"})
    assert candidates.compatible_types("$and", {"$and", "$or", "$add"}) == ["$and", "$or"]


def test_rewire_requires_exact_width_and_real_source_binding():
    original = fixture_netlist()
    edit = {"kind": "rewire", "cell": "g1", "port": "B", "source_cell": "g0", "source_port": "Y", "replacement_bits": [6, 7]}
    assert candidates.apply_edit(original, "fixture", edit)["modules"]["fixture"]["cells"]["g1"]["connections"]["B"] == [6, 7]
    with pytest.raises(ValueError):
        candidates.apply_edit(original, "fixture", {**edit, "replacement_bits": [6]})
    with pytest.raises(ValueError):
        candidates.apply_edit(original, "fixture", {**edit, "replacement_bits": [4, 5]})


def test_negative_control_updates_port_and_matching_alias():
    original = fixture_netlist()
    changed = candidates.negative_control(original, "fixture")
    module = changed["modules"]["fixture"]
    assert module["ports"]["y"]["bits"] == module["netnames"]["y"]["bits"]
    assert module["ports"]["y"]["bits"] != original["modules"]["fixture"]["ports"]["y"]["bits"]
    assert len(module["cells"]) == len(original["modules"]["fixture"]["cells"]) + 1


def test_finite_raw_budget_uses_learned_logits_without_fallback(monkeypatch):
    import monolith.real_learning as learning
    recorded = []
    def scores(checkpoint, view, node, **kwargs):
        recorded.append((checkpoint, kwargs))
        return {"cell_types": {"$and": -100., "$or": 100.}, "sources": {}}
    monkeypatch.setattr(learning, "edit_scores", scores)
    metadata = {"vocabulary": {"cell_types": ["$and", "$or"]}, "initial_checkpoint": "initial.pt"}
    original = fixture_netlist(redundant=True)
    result = candidates.propose_local_edits(original, views(original), 7, "trained", 11, "trained.pt", metadata=metadata)
    assert len(result) == len(recorded) == 7
    assert all(row["edit"]["replacement_type"] == "$or" and row["changed"] for row in result)
    assert all(options["mask_kind"] == "type" for _, options in recorded)
    candidates.propose_local_edits(original, views(original), 1, "untrained", 11, "trained.pt", metadata=metadata)
    assert recorded[-1][0] == "initial.pt"
    monkeypatch.setattr(learning, "edit_scores", lambda *a, **k: {"cell_types": {}, "sources": {}})
    invalid = candidates.propose_local_edits(original, views(original), 3, "trained", 11, "trained.pt", metadata=metadata)
    assert len(invalid) == 3 and all(not row["valid_edit"] for row in invalid)


def test_control_sampling_is_reproducible_and_noop_is_explicit():
    original = fixture_netlist(redundant=True)
    metadata = {"vocabulary": {"cell_types": ["$and", "$or"]}, "type_frequencies": {"$and": 1000000}, "initial_checkpoint": "initial.pt"}
    first = candidates.propose_local_edits(original, views(original), 8, "frequency", 23, "trained.pt", metadata=metadata)
    assert first == candidates.propose_local_edits(original, views(original), 8, "frequency", 23, "trained.pt", metadata=metadata)
    assert all(row["no_op"] for row in first)
    assert all(row["provenance_class"] == "control_generated" for row in first)


def test_combinational_cut_keeps_state_boundaries_and_exact_cells(tmp_path):
    original = fixture_netlist()
    module = original["modules"]["fixture"]
    module["cells"]["state"] = {"type": "$dff", "parameters": {"WIDTH": "10", "CLK_POLARITY": "1"},
          "port_directions": {"CLK": "input", "D": "input", "Q": "output"}, "connections": {"CLK": [10], "D": [8, 9], "Q": [4, 5]}}
    module["ports"]["clock"] = {"direction": "input", "bits": [10]}
    path = write_json(tmp_path / "parent.json", original)
    result = candidates.derive_combinational_target({"design_id": "test-only", "family": "test-only", "top": "fixture", "netlist_json": str(path)}, tmp_path / "cut")
    cut = json.loads(Path(result["netlist_json"]).read_text())["modules"][result["top"]]
    assert cut["cells"] == {k: module["cells"][k] for k in ("g0", "g1")}
    assert cut["ports"]["boundary_inputs"]["bits"] == [2, 3, 4, 5]
    assert cut["ports"]["boundary_outputs"]["bits"] == [8, 9]
    assert all(cut["netnames"][name]["bits"] == port["bits"] for name, port in cut["ports"].items())
    assert result["views"][0]["trainable"] is False
    assert result["derivation"]["training_eligible"] is False
    assert json.loads((tmp_path / "cut" / "parent-netlist.json").read_text()) == original
    altered = copy.deepcopy(original)
    altered["modules"]["fixture"]["cells"]["g0"]["type"] = "$xor"
    write_json(path, altered)
    with pytest.raises(ValueError, match="inputs changed"):
        candidates.derive_combinational_target({"design_id": "test-only", "family": "test-only", "top": "fixture", "netlist_json": str(path)}, tmp_path / "cut")
    assert json.loads((tmp_path / "cut" / "parent-netlist.json").read_text()) == original


def test_native_derived_cut_controls_and_cycle_rejection(tmp_path):
    from monolith import real_eda
    if not real_eda.discover_toolchain().get("available"):
        pytest.skip("Local official EDA toolchain is unavailable")
    original = fixture_netlist()
    path = write_json(tmp_path / "parent.json", original)
    design = candidates.derive_combinational_target({"design_id": "test-only", "family": "test-only", "top": "fixture", "netlist_json": str(path)}, tmp_path / "cut")
    source = json.loads(Path(design["netlist_json"]).read_text())
    negative = write_json(tmp_path / "negative.json", candidates.negative_control(source, design["top"]))
    def prove(candidate, folder):
        return real_eda.verify_equivalence(reference_json=design["netlist_json"], candidate_json=candidate,
                    reference_top=design["top"], candidate_top=design["top"], run_dir=tmp_path / folder)
    assert prove(design["netlist_json"], "positive")["equivalent"] is True
    wrong = prove(negative, "negative")
    assert wrong["equivalent"] is False and Path(wrong["counterexample_path"]).is_file()
    cyclic = candidates.apply_edit(source, design["top"], {"kind": "rewire", "cell": "g0", "port": "A",
                  "source_cell": "g1", "source_port": "Y", "replacement_bits": [8, 9]})
    cycle = prove(write_json(tmp_path / "cycle.json", cyclic), "cycle")
    assert cycle["equivalent"] is None and cycle["proof_status"] == "not_proven"


def test_native_end_to_end_proof_simulation_cost_and_resume(tmp_path, monkeypatch):
    from monolith import real_eda, real_learning
    if not real_eda.discover_toolchain().get("available"):
        pytest.skip("Local official EDA toolchain is unavailable")
    checkpoint, initial = tmp_path / "trained.pt", tmp_path / "initial.pt"
    checkpoint.write_text("test-only-mocked-scoring-checkpoint")
    initial.write_text("test-only-mocked-initial-checkpoint")
    metadata = {"vocabulary": {"cell_types": ["$and", "$or"]}, "initial_checkpoint": str(initial)}
    monkeypatch.setattr(real_learning, "load_real_checkpoint_metadata", lambda p: metadata)
    monkeypatch.setattr(real_learning, "edit_scores", lambda *a, **k: {"cell_types": {"$and": -100., "$or": 100.}, "sources": {}})
    original = fixture_netlist(redundant=True)
    path = write_json(tmp_path / "circuit.json", original)
    rtl = tmp_path / "original.v"
    rtl.write_text("module fixture(input [1:0] a, output [1:0] y); assign y=a&a; endmodule\n")
    designs = [{"design_id": "test-only", "family": "test-only", "top": "fixture", "netlist_json": str(path), "views": views(original), "files": [str(rtl)]}]
    first = candidates.run_candidate_experiment(tmp_path / "run", designs, checkpoint, budget=3, methods=("trained",), simulation_vectors=8, timing=False)
    baseline = first["targets"][0]["baseline"]
    assert baseline["controls_passed"]
    assert baseline["roundtrip"]["equivalent"] is True
    assert baseline["negative_control"]["equivalent"] is False
    assert baseline["simulation"]["simulation_passed"] is True
    assert baseline["negative_simulation"]["simulation_passed"] is False
    counts = first["targets"][0]["methods"]["trained"]["counts"]
    assert counts["raw_proposals"] == counts["changed"] == counts["formal_proven"] == 3
    assert counts["duplicate"] == 2 and counts["unique_verified_local_edits"] == 1
    assert counts["no_op"] == 0
    assert counts["formal_disproven"] == counts["formal_inconclusive"] == 0
    second = candidates.run_candidate_experiment(tmp_path / "run", designs, checkpoint, budget=3, methods=("trained",), simulation_vectors=8, timing=False)
    assert second["cost"]["new_tool_invocations_total_this_invocation"] == 0
    assert second["cost"]["recorded_tool_invocations"] == first["cost"]["recorded_tool_invocations"]
    assert second["cost"]["unique_jobs"] == first["cost"]["unique_jobs"]
    with pytest.raises(ValueError, match="changed"):
        candidates.run_candidate_experiment(tmp_path / "run", designs, checkpoint, budget=4, methods=("trained",), simulation_vectors=8, timing=False)


@pytest.mark.parametrize("simulation_vectors, expected_verified", [(8, False), (0, True)])
def test_requested_unavailable_simulation_is_not_verified_but_explicitly_disabled_is_allowed(
        tmp_path, monkeypatch, simulation_vectors, expected_verified):
    from monolith import real_eda, real_learning
    if not real_eda.discover_toolchain().get("available"):
        pytest.skip("Local official EDA toolchain is unavailable")
    checkpoint, initial = tmp_path / "trained.pt", tmp_path / "initial.pt"
    checkpoint.write_text("test-only-mocked-scoring-checkpoint")
    initial.write_text("test-only-mocked-initial-checkpoint")
    metadata = {"vocabulary": {"cell_types": ["$and", "$or"]}, "initial_checkpoint": str(initial)}
    monkeypatch.setattr(real_learning, "load_real_checkpoint_metadata", lambda p: metadata)
    monkeypatch.setattr(real_learning, "edit_scores", lambda *a, **k: {"cell_types": {"$and": -100., "$or": 100.}, "sources": {}})
    actual_simulate = real_eda.simulate_iverilog
    def simulate(files, top, run_dir, **kwargs):
        assert simulation_vectors > 0, "Explicitly disabled simulations must never invoke Icarus"
        if "evaluations" in Path(run_dir).parts:
            return {"status": "unavailable", "reason": "test-only injected tool unavailability"}
        return actual_simulate(files, top, run_dir, **kwargs)
    monkeypatch.setattr(real_eda, "simulate_iverilog", simulate)
    original = fixture_netlist(redundant=True)
    path = write_json(tmp_path / "circuit.json", original)
    designs = [{"design_id": "test-only", "family": "test-only", "top": "fixture",
                "netlist_json": str(path), "views": views(original), "files": []}]
    result = candidates.run_candidate_experiment(tmp_path / "run", designs, checkpoint, budget=1,
                    methods=("trained",), simulation_vectors=simulation_vectors, timing=False)
    row = json.loads(Path(result["artifacts"]["proposals"]).read_text().strip())
    assert row["formal"]["equivalent"] is True and row["synthesis"]["status"] == "complete"
    assert "simulation_passed" not in row["simulation"]
    assert row["verified_local_edit"] is expected_verified
    assert row["simulation"]["status"] == ("unavailable" if simulation_vectors else "disabled")
    assert result["targets"][0]["methods"]["trained"]["counts"]["unique_verified_local_edits"] == int(expected_verified)


@pytest.mark.parametrize("failure", ["positive_unavailable", "negative_compile_failure"])
def test_baseline_simulation_controls_require_positive_pass_and_real_negative_mismatch(tmp_path, monkeypatch, failure):
    from monolith import real_eda, real_learning
    if not real_eda.discover_toolchain().get("available"):
        pytest.skip("Local official EDA toolchain is unavailable")
    checkpoint, initial = tmp_path / "trained.pt", tmp_path / "initial.pt"
    checkpoint.write_text("test-only-mocked-scoring-checkpoint")
    initial.write_text("test-only-mocked-initial-checkpoint")
    metadata = {"vocabulary": {"cell_types": ["$and", "$or"]}, "initial_checkpoint": str(initial)}
    monkeypatch.setattr(real_learning, "load_real_checkpoint_metadata", lambda p: metadata)
    monkeypatch.setattr(real_learning, "edit_scores", lambda *a, **k: {"cell_types": {"$and": -100., "$or": 100.}, "sources": {}})
    actual_simulate = real_eda.simulate_iverilog
    def simulate(files, top, run_dir, **kwargs):
        assert "evaluations" not in Path(run_dir).parts, "Failed baseline controls must prevent candidate evaluation"
        if failure == "positive_unavailable" and "roundtrip_simulation" in Path(run_dir).parts:
            return {"status": "unavailable", "reason": "test-only injected missing simulator"}
        if failure == "negative_compile_failure" and "negative_simulation" in Path(run_dir).parts:
            log = tmp_path / "negative-compile-error.log"
            log.write_text("iverilog: syntax error in test-only fixture; simulation did not execute\n")
            return {"status": "failed", "simulation_passed": False, "log_path": str(log)}
        return actual_simulate(files, top, run_dir, **kwargs)
    monkeypatch.setattr(real_eda, "simulate_iverilog", simulate)
    original = fixture_netlist(redundant=True)
    path = write_json(tmp_path / "circuit.json", original)
    designs = [{"design_id": "test-only", "family": "test-only", "top": "fixture",
                "netlist_json": str(path), "views": views(original), "files": []}]
    result = candidates.run_candidate_experiment(tmp_path / "run", designs, checkpoint, budget=1,
                    methods=("trained",), simulation_vectors=8, timing=False)
    assert result["status"] == "partial"
    baseline = result["targets"][0]["baseline"]
    assert baseline["formal_controls_passed"] is True
    assert baseline["simulation_controls_passed"] is False and baseline["controls_passed"] is False
    assert baseline["negative_simulation_mismatch_detected"] is (failure == "positive_unavailable")
    row = json.loads(Path(result["artifacts"]["proposals"]).read_text().strip())
    assert row["verified_local_edit"] is False and row.get("not_evaluated_reason")
    assert "formal" not in row and "synthesis" not in row
    counts = result["targets"][0]["methods"]["trained"]["counts"]
    assert counts["formal_proven"] == counts["unique_verified_local_edits"] == 0
    # Loading saved controls must preserve the failure without retrying EDA.
    monkeypatch.setattr(real_eda, "simulate_iverilog", lambda *a, **k: pytest.fail("A cached failed control must not silently retry"))
    resumed = candidates.run_candidate_experiment(tmp_path / "run", designs, checkpoint, budget=1,
                    methods=("trained",), simulation_vectors=8, timing=False)
    assert resumed["status"] == "partial" and resumed["cost"]["new_tool_invocations_total_this_invocation"] == 0
