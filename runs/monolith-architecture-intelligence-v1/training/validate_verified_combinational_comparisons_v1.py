#!/usr/bin/env python3
"""Independently audit the authentic Secworks AES area/delay labels."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

from build_verified_architecture_comparisons_v10 import save
from validate_verified_architecture_comparisons_v1 import canonical_sha, check_artifact, rooted, sha


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PAIR = RUN / "source-expansion/secworks-aes-sbox-pair-v1"
DATASET = RUN / "dataset/verified-combinational-comparisons-v1"
TIER = "A_authentic_open_source_same_spec_architecture_pair"
sys.path.insert(0, str(PAIR))
from run_source_proof import CMT_COMMIT, MASTER_COMMIT, sbox  # noqa: E402


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def checked_ref(reference: dict, label: str, checks: list[dict]) -> Path:
    check_artifact(reference, label, checks)
    return rooted(reference["path"])


def main() -> None:
    checks: list[dict] = []
    manifest = load(DATASET / "manifest.json")
    if manifest["dataset_id"] != "verified-combinational-comparisons-v1" or \
       sha(rooted(manifest["builder_path"])) != manifest["builder_sha256"]:
        raise ValueError("Wrong dataset or builder hash")
    if sha(rooted(manifest["records_path"])) != manifest["records_sha256"] or \
       sha(rooted(manifest["summary_path"])) != manifest["summary_sha256"]:
        raise ValueError("Dataset records or summary changed")
    qual = load(checked_ref(manifest["qualification"], "qualification", checks))
    parent = load(checked_ref(manifest["sequential_dataset_boundary"], "sequential_dataset_boundary", checks))
    if parent["dataset_id"] != "verified-architecture-comparisons-v15" or \
       qual["status"] != "qualified_authentic_combinational_area_delay_only":
        raise ValueError("Cohort boundary or qualification changed")
    rows = [json.loads(line) for line in rooted(manifest["records_path"]).read_text().splitlines() if line.strip()]
    if len(rows) != manifest["record_count"] or len(rows) != 1:
        raise ValueError("Combinational dataset must have one verified pair")
    row = rows[0]
    if row["comparison_id"] != qual["pair_id"] or row["provenance_tier"] != TIER or \
       row["metric_cohort"] != "combinational_area_propagation_delay_only" or \
       row["training_eligible"] or not row["label_eligible"] or \
       row["data_split"] != "deferred_family_holdout" or \
       row["performance_is_not_scalarized"] is not True:
        raise ValueError("Pair tier, eligibility, or metric scope is inaccurate")
    if row["functional_contract"]["sha256"] != canonical_sha(row["functional_contract"]["definition"]):
        raise ValueError("Functional contract hash mismatch")
    pins = load(checked_ref(qual["source_pins"], "upstream_pins", checks))
    if pins["candidates"]["rom"]["commit"] != MASTER_COMMIT or \
       pins["candidates"]["cmt"]["commit"] != CMT_COMMIT or \
       pins["license_spdx"] != "BSD-2-Clause":
        raise ValueError("Upstream provenance changed")
    cmt_root = PAIR / "upstream-cmt"
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cmt_root,
                          capture_output=True, text=True, check=True).stdout.strip()
    if head != CMT_COMMIT:
        raise ValueError("CMT checkout no longer matches pinned commit")
    table_path = checked_ref(qual["independent_oracle"], "independent_oracle", checks)
    if table_path.read_text() != "".join(f"{sbox(value):02x}\n" for value in range(256)):
        raise ValueError("Independent GF(2^8) oracle changed")
    campaign = load(checked_ref(qual["source_proof_campaign"], "source_proof_campaign", checks))
    if campaign["status"] != "pass" or set(campaign["results"].values()) != {"pass"} or \
       set(campaign["results"]) != {"rom-to-oracle", "cmt-to-oracle", "rom-to-cmt"}:
        raise ValueError("Symbolic source proof coverage incomplete")
    for reference in campaign["proofs"]:
        proof = load(checked_ref(reference, "source_proof", checks))
        script = checked_ref(proof["script"], "source_proof_script", checks).read_text()
        log = checked_ref(proof["log"], "source_proof_log", checks).read_text()
        if proof["status"] != "pass" or proof["returncode"] != 0 or \
           "miter -equiv -make_assert" not in script or \
           "sat -prove-asserts -verify" not in script or "SUCCESS!" not in log:
            raise ValueError("Symbolic source proof is not an exact arbitrary-input miter")
    sim = load(checked_ref(qual["mapped_oracle"], "mapped_oracle", checks))
    if sim["status"] != "pass" or sim["metrics"] != {
        "patterns": "256", "lane_values": "256", "source_rom": "pass", "source_cmt": "pass",
        "mapped_rom": "pass", "mapped_cmt": "pass", "errors": "0"}:
        raise ValueError("Finite final-map AES oracle coverage failed")
    for name in ("rom", "cmt"):
        candidate = next(item for item in row["candidates"] if item["candidate_id"].endswith(name))
        q = qual["candidates"][name]
        if candidate["provenance_tier"] != TIER or candidate["source_commit"] != \
           pins["candidates"][name]["commit"] or candidate["rtl_source_hashes"] != \
           [pins["candidates"][name]["rtl"]] or \
           candidate["performance"]["latency_cycles"] is not None or \
           candidate["performance"]["sustained_operations_per_second"] is not None or \
           candidate["performance"]["power_watts"] is not None:
            raise ValueError(f"Provenance or unsupported performance label: {name}")
        source_manifest = load(checked_ref(candidate["source_manifest"], f"{name}:source_manifest", checks))
        if source_manifest["source_modified"] or source_manifest["source_files"] != candidate["rtl_source_hashes"] or \
           source_manifest["source_commit"] != candidate["source_commit"]:
            raise ValueError(f"Edited or inconsistent source manifest: {name}")
        checked_ref(source_manifest["license"], f"{name}:license", checks)
        for source in candidate["rtl_source_hashes"]:
            checked_ref(source, f"{name}:rtl", checks)
        graph_path = checked_ref(candidate["graph_reference"], f"{name}:graph", checks)
        graph = load(graph_path)
        if candidate["architecture_fingerprint"] != sha(graph_path) or \
           set(graph.get("modules", {})) != {"aes_sbox"} or \
           not graph["modules"]["aes_sbox"].get("cells"):
            raise ValueError(f"Source hardware graph missing or changed: {name}")
        spec = load(checked_ref(candidate["verification"]["source_to_independent_spec"]["receipt"],
                                f"{name}:source_to_spec", checks))
        mapped = load(checked_ref(candidate["verification"]["source_to_final_map"]["receipt"],
                                  f"{name}:source_to_map", checks))
        if spec["status"] != "pass" or mapped["status"] != "pass" or \
           mapped["original_source"] != pins["candidates"][name]["rtl"]:
            raise ValueError(f"Source/spec or map proof missing: {name}")
        mapped_script = checked_ref(mapped["proof_script"], f"{name}:map_proof_script", checks).read_text()
        mapped_log = checked_ref(mapped["proof_log"], f"{name}:map_proof_log", checks).read_text()
        if "sat -prove-asserts -verify" not in mapped_script or "SUCCESS!" not in mapped_log:
            raise ValueError(f"Final-map miter did not complete: {name}")
        synthesis = load(checked_ref(q["synthesis"], f"{name}:synthesis", checks))
        if synthesis["status"] != "complete" or synthesis["unmapped_cell_types"] or \
           synthesis["metrics"]["ff_count"] != 0 or synthesis["metrics"]["latch_cell_count"] != 0 or \
           candidate["performance"]["mapped_area_library_units"] != synthesis["metrics"]["cell_area_library_units"] or \
           candidate["performance"]["mapped_cell_count"] != synthesis["metrics"]["cell_count"]:
            raise ValueError(f"Mapped area or cell count mismatch: {name}")
        netlist = checked_ref(q["mapped_netlist"], f"{name}:final_map", checks)
        if mapped["mapped_netlist"] != q["mapped_netlist"] or \
           sha(netlist) != synthesis["output_sha256"]["mapped.v"]:
            raise ValueError(f"Final map hash differs from proof/synthesis: {name}")
        timing = load(checked_ref(candidate["timing"]["receipt"], f"{name}:strict_timing", checks))
        tcl = checked_ref(timing["script"], f"{name}:timing_script", checks).read_text()
        checked_ref(timing["log"], f"{name}:timing_log", checks)
        if timing["measurement_status"] != "measured" or timing["netlist"] != q["mapped_netlist"] or \
           timing["constraints"] != qual["common_timing_constraints"] or \
           timing["liberty"] != qual["library"] or \
           any(timing["electrical_violations"][key] != 0 for key in
               ("max_slew_violation_count", "max_capacitance_violation_count", "max_fanout_violation_count")) or \
           any(phrase not in tcl for phrase in ("check_setup", "sta::max_slew_violation_count",
               "sta::max_capacitance_violation_count", "sta::max_fanout_violation_count",
               "report_check_types -max_slew -max_capacitance -max_fanout -violators")) or \
           "set_false_path" in tcl or "disable_timing" in tcl:
            raise ValueError(f"Timing checks bypassed or incomplete: {name}")
        delay = candidate["performance"]["combinational_critical_path_ns"]
        if not isinstance(delay, (int, float)) or not math.isfinite(delay) or delay <= 0 or \
           delay != timing["critical_path_ns"] or candidate["timing"]["critical_path_ns"] != delay:
            raise ValueError(f"Combinational delay label differs from STA: {name}")
    a = {item["candidate_id"].split("_")[-1]: item for item in row["candidates"]}
    rom, cmt = a["rom"], a["cmt"]
    if not (cmt["performance"]["mapped_area_library_units"] < rom["performance"]["mapped_area_library_units"] and
            rom["performance"]["combinational_critical_path_ns"] < cmt["performance"]["combinational_critical_path_ns"]):
        raise ValueError("Expected area/delay Pareto tradeoff changed")
    if row["objective_preferences"] != {
        "cell_area_library_units": cmt["candidate_id"], "critical_path_ns": rom["candidate_id"]} or \
       row["pareto_front_area_delay"] != [rom["candidate_id"], cmt["candidate_id"]]:
        raise ValueError("Preference or Pareto labels incorrect")
    summary = load(DATASET / "summary.json")
    if summary["record_count"] != 1 or summary["authentic_pair_count"] != 1 or \
       summary["candidate_count"] != 2 or summary["training_ready"] is not False or \
       summary["metric_cohort"] != row["metric_cohort"]:
        raise ValueError("Summary or training gate inaccurate")
    audit = {"schema_version": "monolith-verified-combinational-comparison-audit-v1",
             "status": "passed", "comparison_count": 1, "candidate_count": 2,
             "checks_passed": len(checks), "checks_failed": 0,
             "training_ready": False, "checks": checks,
             "claim_limit": "One authentic same-family Secworks AES S-box pair has exact arbitrary-input source/spec and source/map proofs, finite mapped oracle coverage, and electrical-clean Nangate45 combinational area/delay. No latency, throughput, power, routed PPA, or learned-policy claim is supported."}
    save(DATASET / "quality-audit.json", json.dumps(audit, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: audit[key] for key in ("status", "comparison_count", "candidate_count",
                      "checks_passed", "training_ready")}, sort_keys=True))


if __name__ == "__main__":
    main()
