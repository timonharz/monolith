#!/usr/bin/env python3
"""Independently audit the two-family, tier-separated AES area/delay cohort."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
DATASET = RUN / "dataset/verified-combinational-comparisons-v2"
PARENT = RUN / "dataset/verified-combinational-comparisons-v1"
PAIR = RUN / "source-expansion/opentitan-secworks-aes-sbox-pair-v1"
TIER = "B_authentic_upstream_components_with_identical_four_lane_adapter"
sys.path.insert(0, str(RUN / "training"))
from build_verified_architecture_comparisons_v10 import save  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rooted(relative: str) -> Path:
    path = (ROOT / relative).resolve()
    path.relative_to(ROOT)
    return path


def checked_ref(reference: dict, label: str, checks: list[dict]) -> Path:
    path = rooted(reference["path"])
    actual = sha(path)
    if actual != reference["sha256"]:
        raise ValueError(f"Artifact hash mismatch: {label}: {path}")
    checks.append({"check": label, "path": reference["path"],
                   "expected_sha256": reference["sha256"],
                   "actual_sha256": actual, "passed": True})
    return path


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def require_exact_proof(reference: dict, label: str, checks: list[dict]) -> dict:
    proof = load(checked_ref(reference, label, checks))
    script = checked_ref(proof["proof_script"] if "proof_script" in proof else proof["script"],
                         f"{label}:script", checks).read_text()
    log = checked_ref(proof["proof_log"] if "proof_log" in proof else proof["log"],
                      f"{label}:log", checks).read_text()
    if (proof["status"] != "pass" or proof["returncode"] != 0 or
            "miter -equiv -make_assert" not in script or
            "sat -prove-asserts -verify" not in script or "SUCCESS!" not in log):
        raise ValueError(f"Exact SAT proof incomplete: {label}")
    return proof


def main() -> None:
    checks: list[dict] = []
    manifest = load(DATASET / "manifest.json")
    if (manifest["dataset_id"] != "verified-combinational-comparisons-v2" or
            sha(rooted(manifest["builder_path"])) != manifest["builder_sha256"]):
        raise ValueError("Wrong dataset or builder hash")
    rows_path = rooted(manifest["records_path"])
    summary_path = rooted(manifest["summary_path"])
    if (sha(rows_path) != manifest["records_sha256"] or
            sha(summary_path) != manifest["summary_sha256"]):
        raise ValueError("Dataset records or summary changed")
    parent = load(checked_ref(manifest["parent_dataset"], "parent_manifest", checks))
    parent_audit = load(checked_ref(manifest["parent_audit"], "parent_audit", checks))
    boundary = load(checked_ref(manifest["sequential_dataset_boundary"],
                                "sequential_dataset_boundary", checks))
    if (parent["dataset_id"] != "verified-combinational-comparisons-v1" or
            parent_audit["status"] != "passed" or
            boundary["dataset_id"] != "verified-architecture-comparisons-v15"):
        raise ValueError("Frozen parent dataset or sequential boundary changed")
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    if len(rows) != manifest["record_count"] or len(rows) != 2:
        raise ValueError("Expected exactly two separate authentic-source comparison rows")
    parent_rows_path = checked_ref({"path": parent["records_path"],
                                    "sha256": parent["records_sha256"]},
                                   "parent_records", checks)
    if rows[0] != json.loads(parent_rows_path.read_text().strip()):
        raise ValueError("Frozen Tier A comparison changed in v2")
    row = rows[1]
    qual = load(checked_ref(manifest["opentitan_qualification"], "opentitan_qualification", checks))
    if (qual["status"] != "qualified_authentic_components_with_identical_research_adapter" or
            qual["provenance_tier"] != TIER or row["provenance_tier"] != TIER or
            row["comparison_id"] != qual["pair_id"] or
            row["metric_cohort"] != rows[0]["metric_cohort"] or
            row["functional_contract"] != rows[0]["functional_contract"] or
            row["technology"] != rows[0]["technology"] or
            row["timing_comparison_policy"] != rows[0]["timing_comparison_policy"] or
            row["functional_task_group"] != rows[0]["functional_task_group"] or
            row["source_family_identity"] != ["opentitan_aes"] or
            row["data_split"] != "deferred_family_holdout" or
            row["training_eligible"] or not row["label_eligible"] or
            row["performance_is_not_scalarized"] is not True):
        raise ValueError("Tier, contract, technology or eligibility is inaccurate")
    pins = load(checked_ref(qual["source_pins"], "source_pins", checks))
    repo = PAIR / "upstream-opentitan"
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo,
                          capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=repo,
                            capture_output=True, text=True, check=True).stdout.strip()
    if (head != pins["commit"] or head != "acab18c95641d226623d19aae7102238fdc04d9f" or
            status or pins["license_spdx"] != "Apache-2.0"):
        raise ValueError("Upstream OpenTitan commit, license or clean checkout changed")
    for number, source in enumerate(pins["source_files"]):
        checked_ref(source, f"pinned_source_{number}", checks)
    adapter_path = checked_ref(pins["adapter"], "research_adapter", checks)
    adapter = adapter_path.read_text()
    if (adapter.count(".op_i(aes_pkg::CIPH_FWD)") != 2 or
            adapter.count("lane < 4") != 2 or
            "aes_sbox_canright u_sbox" not in adapter or
            "aes_sbox_lut u_sbox" not in adapter):
        raise ValueError("Four-lane forward research adapter changed")
    sys.path.insert(0, str(RUN / "source-expansion/secworks-aes-sbox-pair-v1"))
    from run_source_proof import sbox  # noqa: E402
    oracle_path = checked_ref(qual["independent_oracle"], "independent_oracle", checks)
    if oracle_path.read_text() != "".join(f"{sbox(value):02x}\n" for value in range(256)):
        raise ValueError("Independent AES finite-field oracle changed")
    campaign = load(checked_ref(qual["source_proof_campaign"], "source_campaign", checks))
    if campaign["status"] != "pass" or campaign["results"] != {"canright": "pass", "lut": "pass"}:
        raise ValueError("Original-source proof campaign incomplete")
    for name in ("canright", "lut"):
        candidate = next(item for item in row["candidates"] if item["candidate_id"] ==
                         qual["candidates"][name]["candidate_id"])
        q = qual["candidates"][name]
        if (candidate["provenance_tier"] != TIER or
                candidate["original_module"] != q["original_module"] or
                candidate["research_adapter"] != pins["adapter"] or
                candidate["rtl_source_hashes"] != q["rtl_source_hashes"] or
                candidate["source_commit"] != head or
                candidate["license_spdx"] != "Apache-2.0"):
            raise ValueError(f"Source or adapter provenance changed: {name}")
        checked_ref(candidate["original_module"], f"{name}:original_module", checks)
        checked_ref(candidate["graph_reference"], f"{name}:source_graph", checks)
        graph = load(rooted(candidate["graph_reference"]["path"]))
        top = f"opentitan_aes_sbox_{name}32"
        if (candidate["architecture_fingerprint"] != candidate["graph_reference"]["sha256"] or
                top not in graph["modules"] or
                len(graph["modules"][top].get("cells", {})) != 4 or
                len(graph["modules"]) != 5):
            raise ValueError(f"Original four-instance hardware graph missing: {name}")
        for number, source in enumerate(candidate["rtl_source_hashes"]):
            checked_ref(source, f"{name}:rtl_{number}", checks)
        source_proof = require_exact_proof(candidate["verification"]["source_to_independent_spec"]["receipt"],
                                           f"{name}:source_to_spec", checks)
        mapped_proof = require_exact_proof(candidate["verification"]["source_to_final_map"]["receipt"],
                                           f"{name}:source_to_map", checks)
        if (source_proof["source_files"] != candidate["rtl_source_hashes"] or
                mapped_proof["original_source_files"] != candidate["rtl_source_hashes"]):
            raise ValueError(f"Proof source bytes differ from admitted RTL: {name}")
        synthesis = load(checked_ref(q["synthesis"], f"{name}:synthesis", checks))
        mapped = checked_ref(q["mapped_netlist"], f"{name}:final_map", checks)
        metrics = synthesis["metrics"]
        if (synthesis["status"] != "complete" or synthesis["unmapped_cell_types"] or
                metrics["ff_count"] != 0 or metrics["latch_cell_count"] != 0 or
                sha(mapped) != synthesis["output_sha256"]["mapped.v"] or
                mapped_proof["mapped_netlist"] != q["mapped_netlist"] or
                candidate["performance"]["mapped_area_library_units"] !=
                    metrics["cell_area_library_units"] or
                candidate["performance"]["mapped_cell_count"] != metrics["cell_count"]):
            raise ValueError(f"Final map, area or cell count mismatch: {name}")
        timing = load(checked_ref(candidate["timing"]["receipt"], f"{name}:timing", checks))
        tcl = checked_ref(timing["script"], f"{name}:timing_script", checks).read_text()
        checked_ref(timing["log"], f"{name}:timing_log", checks)
        checked_ref(timing["shared_harness"], f"{name}:shared_harness", checks)
        if (timing["status"] != "measured" or timing["netlist"] != q["mapped_netlist"] or
                timing["liberty"] != qual["library"] or
                timing["constraints"] != qual["common_timing_constraints"] or
                any(value != 0 for value in timing["electrical_violations"].values()) or
                any(token not in tcl for token in (
                    "check_setup", "sta::max_slew_violation_count",
                    "sta::max_capacitance_violation_count", "sta::max_fanout_violation_count",
                    "report_check_types -max_slew -max_capacitance -max_fanout -violators")) or
                "set_false_path" in tcl or "disable_timing" in tcl or
                f"link_design -no_black_boxes {top}" not in tcl):
            raise ValueError(f"Strict timing bypass or electrical mismatch: {name}")
        delay = candidate["performance"]["combinational_critical_path_ns"]
        if (not isinstance(delay, (int, float)) or not math.isfinite(delay) or delay <= 0 or
                delay != timing["critical_path_ns"] or candidate["timing"]["critical_path_ns"] != delay or
                candidate["performance"]["latency_cycles"] is not None or
                candidate["performance"]["sustained_operations_per_second"] is not None or
                candidate["performance"]["power_watts"] is not None):
            raise ValueError(f"Invalid or invented performance labels: {name}")
    by_id = {candidate["candidate_id"]: candidate for candidate in row["candidates"]}
    low_area, low_delay = qual["objective_preferences"].values()
    if (len(by_id) != 2 or row["objective_preferences"] != qual["objective_preferences"] or
            set(row["pareto_front_area_delay"]) != set(by_id) or
            by_id[low_area]["performance"]["mapped_area_library_units"] >=
                by_id[low_delay]["performance"]["mapped_area_library_units"] or
            by_id[low_delay]["performance"]["combinational_critical_path_ns"] >=
                by_id[low_area]["performance"]["combinational_critical_path_ns"]):
        raise ValueError("Area/delay tradeoff or Pareto labels incorrect")
    summary = load(summary_path)
    if (summary["record_count"] != 2 or summary["candidate_count"] != 4 or
            summary["tier_a_unmodified_source_pair_count"] != 1 or
            summary["tier_b_authentic_component_adapter_pair_count"] != 1 or
            summary["source_families"] != ["opentitan_aes", "secworks_aes"] or
            summary["task_group_count"] != 1 or summary["training_ready"] is not False):
        raise ValueError("Summary counts or training gate inaccurate")
    audit = {
        "schema_version": "monolith-verified-combinational-comparison-audit-v2",
        "status": "passed", "comparison_count": 2, "candidate_count": 4,
        "checks_passed": len(checks), "checks_failed": 0,
        "training_ready": False, "checks": checks,
        "claim_limit": "One unmodified Secworks Tier A pair and one OpenTitan Tier B authentic-component pair with an explicit identical four-lane adapter have exact arbitrary-input source/spec and source/map proofs and electrical-clean Nangate45 combinational area/delay. They form one functional AES task group. No clocked latency, throughput, power, routed PPA, or learned-policy claim is supported.",
    }
    save(DATASET / "quality-audit.json", json.dumps(audit, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: audit[key] for key in ("status", "comparison_count", "candidate_count",
                      "checks_passed", "training_ready")}, sort_keys=True))


if __name__ == "__main__":
    main()
