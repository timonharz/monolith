"""Generated-only inspection fixtures; no training or actual EDA results here."""
import copy
import json
from pathlib import Path

import pytest

from monolith import architecture_inspection as inspection
from monolith.architecture_graph import build_architecture, matmul_workload, require_valid_architecture


def _graph(strategy="mac", size=4):
    partitions = {"mac": [[size]]*(size*size), "reduction": [[1]*size]*(size*size),
                  "mixed": [[2, 1, 1]]*(size*size),
                  "heterogeneous": [[size]] + [[1]*size]*(size*size-1)}
    return build_architecture(size, {"chunk_sizes": partitions[strategy],
        "unit_counts": {"mul": 2, "mac": 2, "add": 2},
        "bank_counts": {"A": 2, "B": 2, "C": 2, "temp": 2}})


def _observed_fixture(strategy, kind):
    # This object is injected AFTER the authentic-source loader in unit tests.
    # It is never saved as an admitted source or presented to model training.
    graph = _graph(strategy)
    graph.update(mode="observed", split="train", view_id="generated-test-fixture-"+strategy,
                 source_group="test-only", provenance={"family": "test-only-"+strategy, "authentic_source": False})
    graph.pop("program")
    graph.pop("workload")
    graph["hierarchy"][0]["kind"] = kind
    return graph


@pytest.fixture
def source_mock(monkeypatch):
    sources = {"records": [_observed_fixture("mac", "mac_region"), _observed_fixture("reduction", "dot_product")],
               "external": [], "inputs": {}, "errors": [], "complete": True,
               "independent_training_families": ["test-only-mac", "test-only-reduction"]}
    monkeypatch.setattr(inspection, "_load_sources", lambda root: copy.deepcopy(sources))
    return sources


def _save_candidate(root, method, index, graph, execution_ns, *, closed=True, verified=True, library="same-fixture-library"):
    directory = root / "architecture-benchmarks/main/N4/seed11" / method
    directory.mkdir(parents=True, exist_ok=True)
    config = {"method": method, "workload": matmul_workload(4), "seed": 11}
    (directory / "campaign.json").write_text(json.dumps(config))
    hardware = root / "fixture-evidence" / f"{method}-{index}"
    hardware.mkdir(parents=True, exist_ok=True)
    (hardware / "hardware-specification.json").write_text(json.dumps({
        "library_sha256": library, "mapping_options": {}, "constraints": {}, "toolchain": "fixture-only"}))
    cycles = require_valid_architecture(graph)["cycles"]+4
    record = {"phase": "completed", "method": method, "proposal_index": index, "seed": 100+index,
              "architecture": graph, "evaluation_requested": True,
              "evaluation": {"status": "complete", "functional_passed": verified, "synthesized": True,
                  "mapped_resource_budget_passed": True, "timing": {"measurement_status": "measured" if closed else "unclosed"},
                  "metrics": {"latency_cycles": cycles, "operating_period_ns": execution_ns/cycles,
                              "estimated_execution_time_ns": execution_ns, "cell_area_library_units": 100+index},
                  "artifacts": {"hardware_directory": str(hardware)}, "request": {"timing_options": {}}}}
    path = directory / "proposals" / f"{index:05d}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(record))
    return path


def test_selects_fastest_and_separate_unseen_strategy_without_running_new_work(tmp_path, source_mock):
    paths = [
        _save_candidate(tmp_path, "trained", 0, _graph("mac"), 10),
        _save_candidate(tmp_path, "trained", 1, _graph("mixed"), 20),
        _save_candidate(tmp_path, "trained", 2, _graph("mixed"), 1, closed=False),
        _save_candidate(tmp_path, "trained", 3, _graph("mixed"), .5, verified=False),
        _save_candidate(tmp_path, "random", 0, _graph("reduction"), 16),
        _save_candidate(tmp_path, "empirical", 0, _graph("reduction"), 14),
    ]
    before = {str(path): path.read_bytes() for path in paths}
    summary = inspection.inspect_architecture_discoveries(tmp_path)
    assert summary["status"] == "complete"
    assert summary["eligible_candidates"] == 4
    winners = {row["selection"]: row for row in summary["winners"]}
    fastest = winners["strongest_trained"]
    novel = winners["strongest_trained_unseen_strategy"]
    assert fastest["candidate"]["proposal_index"] == 0
    assert novel["candidate"]["proposal_index"] == 1
    assert fastest["meaningful_active_difference"]["status"] == "unknown"
    assert novel["meaningful_active_difference"]["status"] == "supported_relative_to_audited_training_sources"
    details = json.loads(Path(novel["inspection_path"]).read_text())
    assert details["nearest_training_sources"][0]["distance"]["metric"].startswith("weighted normalized")
    assert details["nearest_training_sources"][0]["source"]["dynamic_activity"] == "unknown"
    assert details["strongest_conventional_comparison"]["candidate"]["method"] == "empirical"
    assert details["strongest_conventional_comparison"]["execution_improvement_fraction"] == pytest.approx((14-20)/14)
    assert details["program_and_resource_facts"]["critical_dependency_depth"] > 0
    assert details["program_and_resource_facts"]["transaction_overhead_cycles"] == 4
    assert details["meaningful_active_difference"]["explicit_program_witnesses"]
    assert details["cost"] == {"new_eda_calls": 0, "new_training_updates": 0}
    assert before == {str(path): path.read_bytes() for path in paths}
    assert Path(fastest["artifacts"]["full_architecture"]).is_file()
    assert Path(fastest["artifacts"]["active_analysis_projection"]).is_file()
    census = summary["structural_analysis"]
    assert census["verified_mapped_trained_candidates"] == 3
    assert census["witnessed_candidates"] == 2
    assert census["witnessed_distinct_candidate_bodies"] == 1
    assert census["witnessed_timing_closed_candidates"] == 1
    assert census["witnessed_timing_unclosed_or_unknown_candidates"] == 1
    assert summary["structural_examples"] == []


def test_missing_source_evidence_prevents_novelty_claim(tmp_path, monkeypatch):
    _save_candidate(tmp_path, "trained", 0, _graph("mixed"), 10)
    monkeypatch.setattr(inspection, "_load_sources", lambda root: {
        "records": [], "external": [], "inputs": {}, "errors": ["missing source audit"], "complete": False})
    summary = inspection.inspect_architecture_discoveries(tmp_path)
    assert summary["status"] == "partial"
    assert len(summary["winners"]) == 1
    assert summary["meaningful_active_novelty"]["status"] == "unknown"
    assert summary["winners"][0]["meaningful_active_difference"]["strategy_class_absent_from_audited_train_sources"] is None


def test_inactive_arithmetic_and_parameter_only_changes_do_not_make_a_new_class(tmp_path, source_mock):
    graph = _graph("mac")  # Contains physically present but unused MUL/ADD units.
    _save_candidate(tmp_path, "trained", 0, graph, 10)
    summary = inspection.inspect_architecture_discoveries(tmp_path)
    assert len(summary["winners"]) == 1
    row = summary["winners"][0]
    projection = json.loads(Path(row["artifacts"]["active_analysis_projection"]).read_text())
    assert set(projection["omitted_physical_nodes"]) >= {"mul0", "mul1", "add0", "add1"}
    assert projection["mode"] == "analysis_only"
    assert not row["meaningful_active_difference"]["parameter_only_difference_excluded"]
    assert summary["meaningful_active_novelty"]["status"] == "unknown"


def test_heterogeneous_outputs_without_within_output_mixed_reduction_stay_unknown(tmp_path, source_mock):
    _save_candidate(tmp_path, "trained", 0, _graph("heterogeneous"), 10)
    summary = inspection.inspect_architecture_discoveries(tmp_path)
    novel = next(row for row in summary["winners"] if row["selection"] == "strongest_trained_unseen_strategy")
    assert novel["meaningful_active_difference"]["strategy_class_absent_from_audited_train_sources"] is True
    assert novel["meaningful_active_difference"]["explicit_program_witnesses"] == []
    assert novel["meaningful_active_difference"]["status"] == "unknown"


def test_different_library_suppresses_performance_advantage_claim(tmp_path, source_mock):
    _save_candidate(tmp_path, "trained", 0, _graph("mac"), 10)
    _save_candidate(tmp_path, "random", 0, _graph("reduction"), 20, library="different-fixture-library")
    summary = inspection.inspect_architecture_discoveries(tmp_path)
    detail = json.loads(Path(summary["winners"][0]["inspection_path"]).read_text())
    comparison = detail["strongest_conventional_comparison"]
    assert comparison["comparison_conditions_equal"] is False
    assert comparison["execution_improvement_fraction"] is None


def test_stale_measured_flag_and_impossible_latency_cannot_win(tmp_path, source_mock):
    path = _save_candidate(tmp_path, "trained", 0, _graph("mac"), 10)
    record = json.loads(path.read_text())
    record["measured"] = {"eligible": True, "timing_closed": True, "execution_ns": .01}
    record["evaluation"]["metrics"].update(latency_cycles=1, operating_period_ns=1, estimated_execution_time_ns=1)
    path.write_text(json.dumps(record))
    summary = inspection.inspect_architecture_discoveries(tmp_path)
    assert summary["eligible_candidates"] == 0 and summary["winners"] == []
    assert summary["structural_analysis"]["verified_mapped_trained_candidates"] == 0
    assert summary["structural_examples"] == []


def test_distance_is_explicit_surrogate_and_renaming_invariant():
    graph = _graph("mixed")
    renamed = copy.deepcopy(graph)
    identifiers = {node["id"]: "renamed_"+node["id"] for node in graph["nodes"]}
    for node in renamed["nodes"]:
        node["id"] = identifiers[node["id"]]
    for edge in renamed["edges"]:
        edge["src"], edge["dst"] = identifiers[edge["src"]], identifiers[edge["dst"]]
    distance = inspection.structural_distance_surrogate(graph, renamed)
    assert distance["distance"] == 0
    assert "Not exact graph-edit" in distance["scope"]


def test_missing_campaign_and_path_escape_are_explicit(tmp_path):
    summary = inspection.inspect_architecture_discoveries(tmp_path)
    assert summary["status"] == "partial" and summary["winners"] == []
    with pytest.raises(ValueError, match="directory component"):
        inspection.inspect_architecture_discoveries(tmp_path, "../outside")


def test_external_adapter_entries_remain_metadata_without_an_invented_graph(tmp_path, source_mock):
    _save_candidate(tmp_path, "trained", 0, _graph("mac"), 10)
    baseline = {"matrix_size": 4, "method": "original_dot_adapter", "source_family": "test-only-source",
                "evaluation": {"status": "fixture-only"}}
    (tmp_path / "architecture_index.json").write_text(json.dumps({"baselines": {"entries": [baseline]}}))
    summary = inspection.inspect_architecture_discoveries(tmp_path)
    details = json.loads(Path(summary["winners"][0]["inspection_path"]).read_text())
    references = details["external_references"]
    assert references["saved_external_baseline_metadata"] == [baseline]
    assert all("architecture" not in row for row in references["saved_external_baseline_metadata"])


def test_unclosed_structural_examples_preserve_witnesses_and_electrical_failures_without_speed_claims(tmp_path, source_mock):
    paths = [_save_candidate(tmp_path, "trained", 0, _graph("mac"), .01, closed=False),
             _save_candidate(tmp_path, "trained", 1, _graph("mixed"), 1000, closed=False)]
    _save_candidate(tmp_path, "random", 0, _graph("reduction"), 20)
    for path, cycles in zip(paths, (500, 200)):
        record = json.loads(path.read_text())
        record["evaluation"]["metrics"].update(latency_cycles=cycles, operating_period_ns=None,
                                                estimated_execution_time_ns=None)
        record["evaluation"]["timing"] = {"measurement_status": "design_rule_violations",
            "reference": {"timing_data": {"max_capacitance_violation_count": 7, "max_slew_violation_count": 2}}}
        path.write_text(json.dumps(record))
    before = {path: path.read_bytes() for path in paths}
    summary = inspection.inspect_architecture_discoveries(tmp_path)
    assert summary["winners"] == []
    assert summary["meaningful_active_novelty"]["status"] == "unknown"
    assert summary["structural_analysis"]["witnessed_candidates"] == 1
    assert summary["structural_analysis"]["witnessed_timing_closed_candidates"] == 0
    assert summary["structural_analysis"]["witnessed_timing_unclosed_or_unknown_candidates"] == 1
    example, = summary["structural_examples"]
    assert example["candidate"]["proposal_index"] == 1
    assert example["candidate"]["performance"]["execution_ns"] is None
    assert "Not fastest execution" in example["selection_scope"]
    detail = json.loads(Path(example["inspection_path"]).read_text())
    assert detail["selection_kind"] == "structural_example"
    assert detail["saved_timing_evidence"]["reference"]["timing_data"]["max_capacitance_violation_count"] == 7
    assert detail["program_and_resource_facts"]["observed_transaction_cycles"] == 200
    assert detail["meaningful_active_difference"]["status"] == "supported_relative_to_audited_training_sources"
    assert detail["meaningful_active_difference"]["promising_discovery_verdict"] == "not_established"
    assert detail["strongest_conventional_comparison"]["comparison_conditions_equal"] is True
    assert detail["strongest_conventional_comparison"]["performance_comparison_allowed"] is False
    assert detail["strongest_conventional_comparison"]["execution_improvement_fraction"] is None
    assert Path(example["artifacts"]["full_architecture"]).is_file()
    assert Path(example["artifacts"]["active_analysis_projection"]).is_file()
    assert before == {path: path.read_bytes() for path in paths}


@pytest.mark.parametrize("failed_field", ["functional_passed", "synthesized", "mapped_resource_budget_passed"])
def test_structural_census_requires_independent_functional_mapping_and_budget_evidence(tmp_path, source_mock, failed_field):
    path = _save_candidate(tmp_path, "trained", 0, _graph("mixed"), 10, closed=False)
    record = json.loads(path.read_text())
    record["evaluation"][failed_field] = False
    path.write_text(json.dumps(record))
    summary = inspection.inspect_architecture_discoveries(tmp_path)
    assert summary["structural_analysis"]["verified_mapped_trained_candidates"] == 0
    assert summary["structural_analysis"]["witnessed_candidates"] == 0
    assert summary["structural_examples"] == [] and summary["winners"] == []


def test_unclosed_examples_do_not_claim_source_absence_when_corpus_is_unknown(tmp_path):
    _save_candidate(tmp_path, "trained", 0, _graph("mixed"), 10, closed=False)
    summary = inspection.inspect_architecture_discoveries(tmp_path)
    assert summary["structural_analysis"]["verified_mapped_trained_candidates"] == 1
    assert summary["structural_analysis"]["witnessed_candidates"] == 0
    example, = summary["structural_examples"]
    assert example["meaningful_active_difference"]["explicit_program_witnesses"]
    assert example["meaningful_active_difference"]["status"] == "unknown"
    assert example["meaningful_active_difference"]["strategy_class_absent_from_audited_train_sources"] is None


@pytest.mark.parametrize("canonical_summary", [True, False])
def test_embedding_inspection_in_index_preserves_input_hashes_and_baseline_binding(tmp_path, source_mock, canonical_summary):
    candidate = _save_candidate(tmp_path, "trained", 0, _graph("mac"), 10)
    baseline = {"matrix_size": 4, "method": "test-only-reference", "evaluation": {"status": "fixture-only"}}
    index_path = tmp_path / "architecture_index.json"
    index = {"baselines": {"entries": [baseline]}}
    if canonical_summary:
        summary_path = tmp_path / "architecture-baselines/summary.json"
        summary_path.parent.mkdir(parents=True)
        summary_path.write_text(json.dumps(index["baselines"]))
        index["baselines"] = {"entries": [{"matrix_size": 4, "method": "stale-index-only"}]}
    index_path.write_text(json.dumps(index))
    result = inspection.inspect_architecture_discoveries(tmp_path)
    assert str(index_path) not in result["input_artifact_sha256"]
    assert result["input_artifact_sha256"][str(candidate)] == inspection._sha(candidate)
    if canonical_summary:
        assert result["input_artifact_sha256"][str(summary_path)] == inspection._sha(summary_path)
        assert result["input_json_context_sha256"] == {}
    else:
        assert result["input_json_context_sha256"] == {str(index_path)+"#/baselines": inspection._digest(index["baselines"])}
    details = json.loads(Path(result["winners"][0]["inspection_path"]).read_text())
    assert details["external_references"]["saved_external_baseline_metadata"] == [baseline]
    index["inspection"] = result
    index_path.write_text(json.dumps(index))
    assert all(inspection._sha(path) == digest for path, digest in result["input_artifact_sha256"].items())
    refreshed = inspection.inspect_architecture_discoveries(tmp_path)
    assert refreshed["input_artifact_sha256"] == result["input_artifact_sha256"]
    assert refreshed["input_json_context_sha256"] == result["input_json_context_sha256"]
    if not canonical_summary:
        index["baselines"]["entries"][0]["method"] = "changed-relevant-baseline"
        index_path.write_text(json.dumps(index))
        changed = inspection.inspect_architecture_discoveries(tmp_path)
        assert changed["input_json_context_sha256"] != result["input_json_context_sha256"]


def test_all_methods_use_the_same_implemented_structure_gate_and_witness(tmp_path, source_mock):
    paths = [_save_candidate(tmp_path, method, 0, _graph("mixed"), 10)
             for method in inspection.SEARCH_METHODS]
    paths.append(_save_candidate(tmp_path, "random", 1, _graph("mixed"), 10, closed=False))
    paths.append(_save_candidate(tmp_path, "random", 2, _graph("mixed"), 10, verified=False))
    failed_mapping = _save_candidate(tmp_path, "empirical", 1, _graph("mixed"), 10)
    record = json.loads(failed_mapping.read_text())
    record["evaluation"]["synthesized"] = False
    failed_mapping.write_text(json.dumps(record))
    invalid = _save_candidate(tmp_path, "evolutionary", 1, _graph("mixed"), 10)
    record = json.loads(invalid.read_text())
    record["architecture"]["program"] = []
    invalid.write_text(json.dumps(record))
    paths += [failed_mapping, invalid]
    before = {path: path.read_bytes() for path in paths}
    summary = inspection.inspect_architecture_discoveries(tmp_path)
    census = summary["method_structural_analysis"]
    by_method = {row["method"]: row for row in census["methods"]}
    assert set(by_method) == set(inspection.SEARCH_METHODS)
    for method, row in by_method.items():
        assert row["verified_mapped_candidates"] == (2 if method == "random" else 1)
        assert row["witnessed_candidates"] == (2 if method == "random" else 1)
        assert row["mixed_program_witness_candidates"] == row["witnessed_candidates"]
        assert row["witnessed_distinct_candidate_bodies"] == 1
        assert row["timing_closed_candidates"] == 1
        assert row["witnessed_timing_closed_candidates"] == 1
        assert row["witnessed_timing_closed_distinct_candidate_bodies"] == 1
        assert row["by_matrix_size"][0]["witnessed_candidates"] == row["witnessed_candidates"]
    assert by_method["random"]["excluded_valid_candidate_records"] == 1
    assert by_method["random"]["witnessed_timing_unclosed_or_unknown_candidates"] == 1
    assert by_method["empirical"]["excluded_valid_candidate_records"] == 1
    assert any(error["path"] == str(invalid) for error in summary["candidate_read_errors"])
    assert summary["structural_analysis"]["verified_mapped_trained_candidates"] == 1
    assert all(row["candidate"]["method"] == "trained" for row in summary["winners"])
    audit = json.loads(Path(census["candidate_analysis_path"]).read_text())
    assert len(audit["candidates"]) == 6
    assert "prevent attributing" in census["scope"]
    assert before == {path: path.read_bytes() for path in paths}


def test_method_census_retains_unavailable_controls_and_unknown_source_context(tmp_path):
    _save_candidate(tmp_path, "random", 0, _graph("mixed"), 10)
    _save_candidate(tmp_path, "untrained", 0, _graph("mixed"), 10, verified=False)
    summary = inspection.inspect_architecture_discoveries(tmp_path)
    census = summary["method_structural_analysis"]
    assert census["source_class_audit_complete"] is False
    by_method = {row["method"]: row for row in census["methods"]}
    assert by_method["random"]["mixed_program_witness_candidates"] == 1
    assert by_method["random"]["witnessed_candidates"] == 0
    assert by_method["untrained"]["valid_saved_candidate_records"] == 1
    assert by_method["untrained"]["excluded_valid_candidate_records"] == 1
    for method in set(inspection.SEARCH_METHODS)-{"random"}:
        assert by_method[method]["status"] == "unavailable_no_verified_mapped_records"
        assert by_method[method]["verified_mapped_candidates"] == 0
        assert by_method[method]["by_matrix_size"][0]["status"] == "unavailable_no_verified_mapped_records"
