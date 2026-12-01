import base64
import io
import html
import json
from pathlib import Path
import re

from PIL import Image

from monolith.real_report import (build_real_report, candidate_assessment, candidate_rows, candidate_timing, control_mask_audit,
                                  corpus_summary, learning_comparisons, learning_rows, measurement_rows,
                                  simulation_rows, source_rows, timing_rows, verified_edit_rows)


def _view(number=0, family="ibex", split="train"):
    return {"view_id": f"real-view-{number}", "provenance": {"family": family, "parent_design": family,
            "design_id": f"{family}__alu", "source_id": family}, "source_module": "alu", "split": split,
            "nodes": [{"id": i, "cell_type": "$and", "input_width": 2, "output_width": 1, "sequential": i == 2}
                      for i in range(3)],
            "edges": [{"src": 0, "dst": 1, "src_port": "Y", "dst_port": "A", "width": 1},
                      {"src": 1, "dst": 2, "src_port": "Y", "dst_port": "D", "width": 1},
                      {"src": 2, "dst": 1, "src_port": "Q", "dst_port": "B", "width": 1}]}


def _metric(known=.5, unknown=2):
    return {"node": {"masked_targets": 10, "known_targets": 8, "unknown_targets": unknown,
                     "known_accuracy": known, "overall_accuracy": known * .8, "known_cross_entropy": 1.2},
            "edge": {"targets": 7, "source_top1_accuracy": .4, "source_cross_entropy": 1.4,
                     "mean_reciprocal_rank": .6, "binary_auc": .7, "binary_average_precision": .65}}


def _write_index(root, index):
    (root / "real1_index.json").write_text(json.dumps(index))


def test_missing_stages_do_not_become_successful_measurements(tmp_path):
    _write_index(tmp_path, {"status": "complete", "config": {}, "environment": {}})
    report = build_real_report(tmp_path)
    assert report["status"] == "partial"
    assert report["experiment_index_status"] == "complete"
    assert set(report["missing_stages"]) == {"sources", "extraction", "training", "candidates"}
    assert report["physical_measurements"]["reported_record_count"] == 0
    assert "Candidate evaluation is not yet available" in report["evidence"]["observation"]
    html = (tmp_path / "report.html").read_text()
    assert "Missing values are not zeros" in html
    assert "workload throughput" in html


def test_module_and_view_counts_do_not_inflate_independent_design_count():
    sources = {"designs": [{"family": "ibex", "parent_design": "ibex", "design_id": f"ibex__module{i}",
                            "source_id": "ibex", "top": f"module{i}"} for i in range(3)]}
    views = [_view(i) for i in range(12)]
    summary = corpus_summary(sources, {}, views)
    assert summary["source_manifest_rows"] == 3
    assert summary["source_parent_designs"] == 1
    assert summary["source_families"] == 1
    assert summary["extracted_view_count"] == 12
    assert summary["extracted_view_parent_groups"] == 1
    assert summary["per_family"][0]["nodes_in_views"] == 36


def test_missing_learning_values_are_not_zero_and_masks_must_match():
    training = {"controls": {
        "trained": {"masked_test_fingerprint": "a", "by_split": {"test": _metric()}},
        "untrained": {"masked_test_fingerprint": "b", "by_split": {"test": {"node": {"unknown_targets": 2}}}}}}
    rows = learning_rows(training)
    unknown = next(row for row in rows if row["control"] == "untrained")
    assert unknown["known_node_accuracy"] is None
    assert unknown["unknown_node_targets"] == 2
    assert control_mask_audit(training)["passed"] is False
    training["controls"]["untrained"]["masked_test_fingerprint"] = "a"
    assert control_mask_audit(training)["passed"] is True
    del training["controls"]["untrained"]["masked_test_fingerprint"]
    assert control_mask_audit(training)["passed"] is None


def test_learning_interpretation_includes_frequency_control_and_counts_ties_as_no_gain():
    training = {"controls": {method: {"masked_test_fingerprint": "same", "by_split": {"test": _metric(accuracy)}}
                             for method, accuracy in (("trained", .7), ("untrained", .1), ("frequency", .8))}}
    evidence = learning_comparisons(training)
    assert len(evidence["comparisons"]) == 2
    assert not any(row["trained_exceeds_both_controls"] for row in evidence["comparisons"])
    assert "0 of 2" in evidence["interpretation"]
    assert "frequency 80.0%" in evidence["observations"][0]
    training["controls"]["untrained"]["masked_test_fingerprint"] = "different"
    assert learning_comparisons(training)["status"] == "unverified"


def test_candidate_counts_retain_noops_and_inconclusive_proofs():
    summary = {"targets": [{"design_id": "aes__sbox", "family": "aes", "top": "sbox",
                "methods": {"trained": {"counts": {"raw_proposals": 12, "no_op": 4, "changed": 8,
                    "duplicate": 1, "invalid": 2, "formal_proven": 7, "formal_disproven": 1,
                    "formal_inconclusive": 2, "changed_formal_proven": 3, "changed_unique_formal_proven": 2}}}}]}
    row = candidate_rows(summary)[0]
    assert row["formal_proven"] == 7
    assert row["changed_unique_formal_proven"] == 2
    assert row["formal_inconclusive"] == 2


def test_tool_measurements_do_not_infer_runtime_or_accept_failed_timing():
    result = {"measurement_status": "failed", "metrics": {"critical_path_ns": .123}}
    timing = {"records": [{"design_id": "alu", "result": result}]}
    assert timing_rows(timing)[0]["critical_path_ns"] is None
    result["measurement_status"] = "measured"
    assert timing_rows(timing)[0]["critical_path_ns"] == .123
    candidates = {"targets": [{"top": "alu", "baseline": {"synthesis": {
        "metrics": {"cell_count": 0, "cell_area_library_units": 3.1}}}}]}
    row = measurement_rows(candidates)[0]
    assert row["cell_count"] == 0
    assert row["cell_area_library_units"] == 3.1
    assert row["critical_path_ns"] is None and row["workload_latency_cycles"] is None
    candidates["targets"][0]["baseline"]["timing"] = result
    assert timing_rows(candidate_timing(candidates))[0]["critical_path_ns"] == .123


def test_finite_test_counters_override_process_success():
    simulation = {"negative_control": {"benches": [{"top": "tb_aes", "passed": False,
        "passed_checks": 0, "failed_checks": 20, "job": {"simulation_passed": True, "returncode": 0}}]}}
    row = simulation_rows(simulation)[0]
    assert row["passed"] is False and row["failed_checks"] == 20
    assert row["expected_tests"] is None


def test_verified_one_bit_identity_is_not_reported_as_architecture_improvement(tmp_path):
    netlist = tmp_path / "candidate.json"
    netlist.write_text(json.dumps({"modules": {"region": {"cells": {"c": {
        "parameters": {"A_WIDTH": "1", "B_WIDTH": "1", "Y_WIDTH": "1"}, "connections": {"Y": [4]}}}}}}))
    proposal = {"changed": True, "verified_local_edit": True, "duplicate": False, "top": "region", "netlist_json": str(netlist),
                "edit": {"kind": "cell_type", "cell": "c", "original_type": "$add", "replacement_type": "$sub"}}
    proposals = tmp_path / "proposals.jsonl"
    proposals.write_text(json.dumps(proposal) + "\n")
    rows = verified_edit_rows({"artifacts": {"proposals": str(proposals)}}, tmp_path)
    assert rows[0]["Y_WIDTH"] == 1
    assert "arithmetic identity" in rows[0]["interpretation"]
    measurements = [{"design_id": "a", "method": "baseline", "cell_area_library_units": 10},
                    {"design_id": "a", "method": "trained", "changed": True, "duplicate": False, "cell_area_library_units": 10}]
    assessment = candidate_assessment({"unique_verified_changed_circuits": 1}, measurements, [])
    assert assessment["metric_comparisons"][0] == {"metric": "cell_area_library_units", "comparisons": 1, "improved": 0, "tied": 1, "worsened": 0}
    assert "No measured area or timing advantage" in assessment["observations"][-1]


def test_incomplete_saved_stage_is_visible_even_when_index_says_complete(tmp_path):
    _write_index(tmp_path, {"status": "complete", "sources": {"status": "acquired"},
        "extraction": {"status": "complete"}, "training": {"status": "complete"},
        "candidates": {"status": "partial"}})
    report = build_real_report(tmp_path)
    assert report["status"] == "partial"
    assert report["incomplete_stages"] == ["candidates"]


def test_full_report_embeds_real_graph_and_preserves_estimate_units(tmp_path):
    views = [_view(0), _view(1, "aes", "test")]
    views_path = tmp_path / "views.jsonl"
    views_path.write_text("".join(json.dumps(view) + "\n" for view in views))
    history = tmp_path / "history.json"
    history.write_text(json.dumps([{"epoch": 1, "training": {"loss": 2.0}},
                                  {"epoch": 2, "training": {"loss": 1.3}}]))
    sources = {"status": "acquired", "designs": [{"source_id": "ibex", "parent_design": "ibex", "family": "ibex",
               "top": "alu<script>", "commit": "abc123", "repo_url": "https://example.com/rtl", "license_spdx": "Apache-2.0",
               "authenticity": "authentic_upstream_rtl", "augmentation": False, "quality_tier": "authentic_rtl"}]}
    training = {"status": "complete", "epochs": 2, "parameter_count": 1234, "gradient_updates": 4,
                "history": str(history), "training_total_seconds": 1.2, "device": "cpu",
                "controls": {name: {"masked_test_fingerprint": "same-masks", "by_split": {"test": _metric(accuracy)}}
                             for name, accuracy in (("trained", .7), ("untrained", .2), ("frequency", .3))}}
    candidates = {"status": "complete", "targets": [{"design_id": "aes__sbox", "top": "sbox", "family": "aes",
                  "baseline": {"synthesis": {"metrics": {"cell_count": 31, "cell_area_library_units": 20.5,
                     "critical_path_ns": None, "power_watts": None, "workload_latency_cycles": None},
                     "specification": {"liberty_sha256": "known-library", "constraints": {"clock_ns": 10}}}},
                  "methods": {"trained": {"counts": {"raw_proposals": 5, "no_op": 2, "changed": 3,
                     "duplicate": 0, "invalid": 1, "formal_proven": 3, "formal_disproven": 1,
                     "formal_inconclusive": 0, "changed_formal_proven": 1, "changed_unique_formal_proven": 1}}}}]}
    _write_index(tmp_path, {"status": "complete", "sources": sources, "extraction": {"status": "complete", "views_path": str(views_path)},
                           "training": training, "candidates": candidates, "environment": {"device": "cpu"}})
    result = build_real_report(tmp_path)
    assert result["status"] == "complete"
    assert result["control_mask_audit"]["passed"] is True
    assert "1 changed, per-target-unique" in result["evidence"]["observation"]
    assert result["physical_measurements"]["reported_record_count"] == 0
    text = (tmp_path / "report.html").read_text()
    assert "alu&lt;script&gt;" in text and "<script>" not in text
    assert "cell_area_library_units" in text and '"critical_path_ns": null' in html.unescape(text)
    assert "src=\"https://" not in text and "<script" not in text
    images = re.findall(r'data:image/png;base64,([^\"]+)', text)
    assert len(images) >= 5
    for encoded in images:
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as picture:
            picture.verify()
    assert len((tmp_path / "summary.md").read_text().splitlines()) < 150
    assert (tmp_path / "learning_metrics.csv").is_file()
    assert (tmp_path / "candidate_outcomes.csv").is_file()


def test_candidate_fallback_summary_is_a_visible_stage(tmp_path):
    (tmp_path / "candidates").mkdir()
    (tmp_path / "candidates/summary.json").write_text(json.dumps({"status": "complete", "targets": []}))
    _write_index(tmp_path, {"status": "running"})
    result = build_real_report(tmp_path)
    assert result["stage_status"]["candidates"] == "complete"
    assert "candidates" not in result["missing_stages"]


def test_physical_measurement_records_are_separate_not_synthesized(tmp_path):
    record = {"value": 123, "unit": "mW", "evidence_class": "physical_measurement", "source": "explicit test fixture"}
    _write_index(tmp_path, {"status": "partial", "physical_measurements": {"records": [record]}})
    result = build_real_report(tmp_path)
    assert result["physical_measurements"]["records"] == [record]
    assert result["physical_measurements"]["reported_record_count"] == 1
