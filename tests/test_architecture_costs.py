import copy
import csv
import json
from pathlib import Path

import pytest

from monolith.architecture_costs import audit_architecture_costs


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def job(root, relative, *, identity="same-input", kind="architecture_synthesis", calls=1,
        seconds=2.5, status="complete"):
    directory = root / relative
    value = {"protocol": "monolith-real-eda-v1", "run_dir": str(directory),
             "input_digest": identity, "job_id": identity, "specification": {"kind": kind},
             "tool_invocations": calls, "new_tool_invocations": calls, "reused": False,
             "elapsed_seconds": seconds, "status": status, "timed_out": status == "timeout"}
    save(directory / "result.json", value)
    (directory / "tool.log").write_text('COMMAND ["tool"]\n' * calls)
    return value


def test_counts_physical_jobs_not_aggregates_copies_or_cache_hit_flags(tmp_path):
    first = job(tmp_path, "evaluation-cache/a/synthesis", identity="shared-input")
    # A separate execution in another directory is real additional work even
    # when input digests are equal. Its latest consumer may have used the cache.
    second = job(tmp_path, "evaluation-cache/b/synthesis", identity="shared-input", seconds=3)
    second.update(reused=True, new_tool_invocations=0)
    save(tmp_path / "evaluation-cache/b/synthesis/result.json", second)
    save(tmp_path / "report-copy/result.json", first)
    save(tmp_path / "summary.json", {"tool_invocations": 9999, "results": [first, second, first]})
    save(tmp_path / "timing-summary/result.json", {"protocol": "monolith-v0.3-sequential-sta-v2",
        "run_dir": str(tmp_path / "timing-summary"), "input_digest": "aggregate",
        "tool_invocations": 2, "elapsed_seconds": 5.5, "reference": first, "verification": second})
    result = audit_architecture_costs(tmp_path, write=False)
    assert result["totals"]["tool_jobs"] == 2
    assert result["totals"]["synthesis_jobs"] == 2
    assert result["totals"]["confirmed_tool_subprocess_invocations"] == 2
    assert result["totals"]["known_elapsed_wall_seconds_sum"] == 5.5
    assert result["categories"]["search_online_cache"]["tool_jobs"] == 2
    assert {row["reason"] for row in result["ignored_records"]} >= {
        "copied_job_reference_not_canonical", "aggregate_or_nonjob_result"}
    assert not (tmp_path / "audit").exists()


def test_failed_timeouts_and_open_reservations_are_honest(tmp_path):
    job(tmp_path, "backend-smoke/failed", calls=1, seconds=4, status="failed", kind="simulation")
    job(tmp_path, "backend-smoke/timeout", calls=2, seconds=9, status="timeout", kind="simulation")
    open_dir = tmp_path / "backend-smoke/interrupted"
    save(open_dir / "reservation.json", {"input_digest": "open", "specification": {"kind": "architecture_synthesis"},
                                        "status": "reserved"})
    (open_dir / "tool.log").write_text('COMMAND ["yosys"]\npartial stdout\n')
    # The reservation left next to a result is not an additional unknown job.
    save(tmp_path / "backend-smoke/failed/reservation.json", {"input_digest": "same-input", "specification": {"kind": "simulation"}})
    result = audit_architecture_costs(tmp_path, write=False)
    totals = result["totals"]
    assert totals["failed_tool_jobs"] == 1 and totals["timed_out_tool_jobs"] == 1
    assert totals["confirmed_recorded_subprocesses"] == 3
    assert totals["known_elapsed_wall_seconds_sum"] == 13
    assert totals["open_tool_reservations"] == 1
    assert totals["logged_unconfirmed_launch_attempts"] == 1
    assert totals["synthesis_jobs"] == 0
    assert result["snapshot"]["incomplete"]
    unknown = next(row for row in result["jobs"] if row["record_type"] == "open_reservation")
    assert unknown["subprocess_invocations"] is None and unknown["elapsed_wall_seconds"] is None
    assert unknown["reserved_synthesis_job"] is True


def test_bucket_attribution_uses_actual_hardware_inputs(tmp_path):
    job(tmp_path, "source-probes/original/elaboration", kind="elaboration")
    job(tmp_path, "compiler-structural-smoke/synthesis")
    job(tmp_path, "evaluation-cache/generated/synthesis")
    job(tmp_path, "architecture-evaluations/native/synthesis")
    save(tmp_path / "architecture-evaluations/native/hardware-specification.json",
         {"input": {"files": {"native.v": "sha"}, "top": "native"}})
    job(tmp_path, "evaluation-cache/sensitivity-period-2/synthesis")
    job(tmp_path, "unknown/synthesis")
    result = audit_architecture_costs(tmp_path, write=False)
    assert all(row["tool_jobs"] == 1 for row in result["categories"].values())
    assert result["totals"]["tool_jobs"] == 6


def test_build_steps_count_only_recorded_outcomes_and_no_nested_double_count(tmp_path):
    build_dir = tmp_path / "sources/upstream/derived"
    value = {"input_identity": {"commit": "abc"}, "status": "complete", "elapsed_seconds": .75,
             "rtl_path": str(build_dir / "output.v"), "preprocessor_invocations": 2,
             "commands": [{"argv": ["clang", "-E"], "returncode": 0},
                          {"argv": ["perl", "generate"], "returncode": 0},
                          {"argv": ["never-ran"]}]}
    save(build_dir / "build.json", value)
    save(tmp_path / "copied-build/build.json", value)
    save(tmp_path / "summary.json", {"source": {"build": value}})
    result = audit_architecture_costs(tmp_path, write=False)
    assert result["totals"]["build_jobs"] == 1
    assert result["totals"]["recorded_build_subprocess_steps"] == 2
    assert result["totals"]["confirmed_recorded_subprocesses"] == 2
    assert result["totals"]["known_elapsed_wall_seconds_sum"] == .75
    assert result["totals"]["tool_jobs"] == result["totals"]["synthesis_jobs"] == 0
    assert result["categories"]["authentic_source_preparation"]["build_jobs"] == 1


def test_build_failure_without_time_and_custom_command_are_not_free(tmp_path):
    save(tmp_path / "sources/upstream/derived/failed-build.json",
         {"input_identity": {}, "commands": [{"argv": ["generate"], "returncode": 1}]})
    save(tmp_path / "source-probes/compat/result.json",
         {"command": ["yosys", "-s", "script.ys"], "returncode": 0, "status": "complete"})
    result = audit_architecture_costs(tmp_path, write=False)
    assert result["totals"]["confirmed_recorded_subprocesses"] == 2
    assert result["totals"]["jobs_with_unknown_elapsed_seconds"] == 2
    assert result["totals"]["failed_build_jobs"] == 1
    assert all(row["elapsed_wall_seconds"] is None for row in result["jobs"])


def test_requests_are_separate_from_jobs_and_cache_hits_still_use_slots(tmp_path):
    directory = tmp_path / "evaluation-cache/body/requests/request"
    save(directory / "request.json", {"body_id": "body", "seed": 11})
    save(directory / "evaluation.json", {"status": "complete", "evaluation_id": "request"})
    for i in range(2):
        save(tmp_path / f"architecture-search/trained/proposals/{i:05d}.json", {
            "proposal_index": i, "evaluation_requested": True, "evaluation_request_id": f"slot{i}",
            "phase": "completed", "evaluation": {"evaluation_id": "request", "reused": bool(i)}})
    save(tmp_path / "architecture-search/random/proposals/00000.json", {
        "proposal_index": 0, "evaluation_requested": True, "evaluation_request_id": "reserved", "phase": "requested"})
    save(tmp_path / "architecture-search/random/proposals/00001.json", {
        "proposal_index": 1, "evaluation_requested": False, "phase": "completed", "outcome": "invalid"})
    result = audit_architecture_costs(tmp_path, write=False)
    assert result["totals"]["tool_jobs"] == 0
    assert result["evaluation_requests"]["search_request_slots"] == 3
    assert result["evaluation_requests"]["unique_backend_request_records"] == 1
    assert result["evaluation_requests"]["open_search_request_slots"] == 1
    assert result["snapshot"]["incomplete"]


def test_partial_records_external_copies_and_malformed_counts_do_not_crash(tmp_path):
    partial = tmp_path / "backend-partial/result.json"
    partial.parent.mkdir()
    partial.write_text('{"status":')
    external = {"protocol": "monolith-real-eda-v1", "run_dir": str(tmp_path.parent / "historic-job"),
                "input_digest": "old", "tool_invocations": 99, "specification": {"kind": "synthesis"}}
    save(tmp_path / "imported/result.json", external)
    value = job(tmp_path, "backend-unknown/result", seconds=None)
    value["tool_invocations"] = True
    save(tmp_path / "backend-unknown/result/result.json", value)
    result = audit_architecture_costs(tmp_path, write=False)
    assert result["totals"]["tool_jobs"] == 1
    assert result["totals"]["tool_jobs_with_unknown_invocations"] == 1
    assert result["totals"]["confirmed_tool_subprocess_invocations"] == 0
    assert result["read_problems"][0]["issue"] == "unreadable_or_partial_record"
    assert any(row["reason"] == "reference_to_job_outside_audited_run" for row in result["ignored_records"])


def test_writes_atomic_audit_artifacts_without_changing_evidence(tmp_path):
    job(tmp_path, "evaluation-cache/body/synthesis")
    evidence = tmp_path / "evaluation-cache/body/synthesis/result.json"
    before = evidence.read_bytes()
    first = audit_architecture_costs(tmp_path)
    second = audit_architecture_costs(tmp_path)
    assert first["totals"] == second["totals"]
    assert first["new_tool_invocations_by_audit"] == 0
    assert json.loads((tmp_path / "audit/tool-costs.json").read_text())["totals"] == first["totals"]
    with (tmp_path / "audit/tool-costs.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]["synthesis_job"] == "True"
    assert evidence.read_bytes() == before


def test_missing_run_fails_without_creating_it(tmp_path):
    with pytest.raises(NotADirectoryError):
        audit_architecture_costs(tmp_path / "missing")
    assert not (tmp_path / "missing").exists()


def test_sensitivity_shared_cache_receipt_moves_only_new_physical_phases(tmp_path):
    synthesis = job(tmp_path, "evaluation-cache/body/synthesis", identity="synthesis")
    simulation = job(tmp_path, "evaluation-cache/body/verification/simulation", identity="simulation", kind="simulation", calls=2)
    reference = job(tmp_path, "evaluation-cache/body/timing/load10/reference", identity="reference", kind="sequential_static_timing")
    verification = job(tmp_path, "evaluation-cache/body/timing/load10/verification", identity="verification", kind="sequential_static_timing")
    before = audit_architecture_costs(tmp_path, write=False)
    for value in (synthesis, simulation):
        value.update(new_tool_invocations=0, reused=True)
    receipt = {"request_id": "sensitivity-10ff", "phase": "complete", "evaluation_requested": True,
               "status": "complete", "cost": {"new_tool_invocations": 2}, "evaluation": {
                   "synthesis": synthesis, "verification": {"simulation": simulation},
                   "timing": {"reference": reference, "verification": verification}}}
    save(tmp_path / "architecture-sensitivity/main/N2/trained/load-10ff.json", receipt)
    # The default retains original positive receipts but caused no new calls.
    default = copy.deepcopy(receipt)
    default.update(request_id="default", status="saved_default", evaluation_requested=False)
    default["evaluation"]["synthesis"].update(new_tool_invocations=1, reused=False)
    save(tmp_path / "architecture-sensitivity/main/N2/trained/load-5ff.json", default)
    # Embedded copies in summary are not extra experiment/job evidence.
    save(tmp_path / "architecture-sensitivity/main/summary.json", {"records": [receipt, receipt, default]})
    result = audit_architecture_costs(tmp_path, write=False)
    assert result["totals"] == before["totals"]
    assert result["categories"]["sensitivity"]["tool_jobs"] == 2
    assert result["categories"]["sensitivity"]["confirmed_tool_subprocess_invocations"] == 2
    assert result["categories"]["sensitivity"]["synthesis_jobs"] == 0
    assert result["categories"]["search_online_cache"]["confirmed_tool_subprocess_invocations"] == 3
    assert result["sensitivity_stage_attribution"]["attributed_tool_jobs"] == 2
    assert all(row["original_category"] == "search_online_cache" for row in result["jobs"] if row.get("stage_receipts"))
    assert not result["sensitivity_stage_attribution"]["ambiguities"]


def test_sensitivity_cache_hit_does_not_reclassify_stale_nested_receipts(tmp_path):
    timing = job(tmp_path, "architecture-evaluations/native/timing/reference", identity="native", kind="sequential_static_timing")
    save(tmp_path / "architecture-evaluations/native/hardware-specification.json", {"input": {"files": {"native.v": "hash"}}})
    save(tmp_path / "architecture-sensitivity/main/N2/human/load-10ff.json", {
        "request_id": "reused", "phase": "complete", "evaluation_requested": True,
        "reused": True, "cost": {"new_tool_invocations": 0},
        "evaluation": {"reused": True, "timing": {"reference": timing}}})
    result = audit_architecture_costs(tmp_path, write=False)
    assert result["categories"]["external_reference_evaluation"]["tool_jobs"] == 1
    assert result["categories"]["sensitivity"]["tool_jobs"] == 0


def test_sensitivity_aggregate_only_or_interrupted_receipts_leave_attribution_uncertain(tmp_path):
    job(tmp_path, "evaluation-cache/body/timing/reference", kind="sequential_static_timing")
    save(tmp_path / "architecture-sensitivity/main/N2/trained/load-10ff.json", {
        "request_id": "no-phases", "phase": "complete", "evaluation_requested": True,
        "cost": {"new_tool_invocations": 1}, "evaluation": {"timing": {"tool_invocations": 1}}})
    save(tmp_path / "architecture-sensitivity/main/N2/random/load-10ff.json", {
        "request_id": "interrupted", "phase": "complete", "evaluation_requested": True,
        "new_call_attribution_may_be_lower_bound": True, "cost": {"new_tool_invocations": 0}})
    result = audit_architecture_costs(tmp_path, write=False)
    assert result["categories"]["sensitivity"]["tool_jobs"] == 0
    assert result["categories"]["search_online_cache"]["tool_jobs"] == 1
    issues = {item["issue"] for item in result["sensitivity_stage_attribution"]["ambiguities"]}
    assert issues == {"new_calls_without_identifiable_positive_leaf_receipts",
                      "interrupted_sensitivity_new_call_attribution_may_be_incomplete"}


def test_sensitivity_ledger_leaf_references_deduplicate_and_match_canonical_cost(tmp_path):
    timing = job(tmp_path, "architecture-evaluations/native/timing/reference", identity="sta", kind="sequential_static_timing")
    save(tmp_path / "architecture-evaluations/native/hardware-specification.json", {"input": {"files": {"native.v": "hash"}}})
    ledger = tmp_path / "architecture-sensitivity/main/ledger.jsonl"
    ledger.parent.mkdir(parents=True)
    event = {"event": "sensitivity_completed", "request_id": "ledger-only",
             "cost": {"new_tool_invocations": 1}, "stage_receipts": [timing]}
    ledger.write_text(json.dumps(event) + "\n" + json.dumps(event) + "\n")
    result = audit_architecture_costs(tmp_path, write=False)
    assert result["totals"]["tool_jobs"] == 1
    assert result["categories"]["sensitivity"]["tool_jobs"] == 1
    assert result["sensitivity_stage_attribution"]["attributed_tool_invocations"] == 1
