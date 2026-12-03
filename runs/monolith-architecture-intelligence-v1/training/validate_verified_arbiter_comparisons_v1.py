#!/usr/bin/env python3
"""Audit every source, proof, graph, synthesis, timing, and label reference."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / (
    "runs/monolith-architecture-intelligence-v1/dataset/"
    "verified-arbiter-comparisons-v1"
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()


def main() -> None:
    checks = []

    def artifact(reference: dict, label: str) -> Path:
        path = (ROOT / reference["path"]).resolve()
        path.relative_to(ROOT)
        actual = sha(path)
        if actual != reference["sha256"]:
            raise ValueError(f"{label} hash mismatch: {path}")
        checks.append(label)
        return path

    manifest = json.loads((DATASET / "manifest.json").read_text())
    if manifest["dataset_id"] != "verified-arbiter-comparisons-v1":
        raise ValueError("Wrong dataset")
    artifact(manifest["builder"], "builder")
    pins_path = artifact(manifest["source_manifest"], "source_manifest")
    qualification_path = artifact(manifest["qualification"], "qualification")
    records_path = artifact(manifest["records"], "records")
    summary_path = artifact(manifest["summary"], "summary")
    pins = json.loads(pins_path.read_text())
    qualification = json.loads(qualification_path.read_text())
    summary = json.loads(summary_path.read_text())
    rows = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
    if len(rows) != manifest["record_count"] or len(rows) != 1:
        raise ValueError("Wrong row count")
    row = rows[0]
    if row["status"] != "qualified_same_spec_original_source_pair":
        raise ValueError("Pair not qualified")
    if row["functional_task_group"] != "round_robin_arbiter_valid_ready":
        raise ValueError("Wrong functional task")
    if row["source_family_leakage_group"] != "opentitan":
        raise ValueError("Source-family leakage group changed")
    if row["data_split"] != "deferred_family_holdout" or row["training_eligible"]:
        raise ValueError("One-family pair must not enter training")
    if row["functional_contract"]["sha256"] != canonical_hash(
            row["functional_contract"]["definition"]):
        raise ValueError("Functional contract hash mismatch")
    if row["functional_contract"]["definition"]["latency_cycles"] != 0:
        raise ValueError("Arbiter is not a same-cycle handshake contract")
    if row["technology"]["timing_constraints_sha256"] != canonical_hash(
            row["technology"]["timing_constraints"]):
        raise ValueError("Timing-policy hash mismatch")
    library = artifact(row["technology"]["library"], "library")
    if row["technology"]["physical_parasitics"] is not False:
        raise ValueError("Cannot claim routed timing")
    if pins["commit"] != "acab18c95641d226623d19aae7102238fdc04d9f":
        raise ValueError("Source revision changed")
    artifact(pins["license"], "license")
    for source in pins["original_source_closure"]:
        artifact(source, f"source:{source['path']}")

    for key in ("pair_equivalence", "independent_protocol_proof",
                "protocol_reachability"):
        proof = row[key]
        if proof["status"] != "pass":
            raise ValueError(f"{key} did not pass")
        artifact(proof["status_file"], f"{key}:status")
        artifact(proof["log"], f"{key}:log")
        if "DONE (PASS" not in (ROOT / proof["log"]["path"]).read_text():
            raise ValueError(f"{key} log is not a pass")
    mutant = row["mutant_control"]
    if mutant["status"] != "fail":
        raise ValueError("Missing negative control")
    artifact(mutant["status_file"], "mutant:status")
    mutant_log = artifact(mutant["log"], "mutant:log").read_text()
    if "Assert failed" not in mutant_log or "arbiter_pair_mutant.sv" not in mutant_log:
        raise ValueError("Negative control failed for another reason")
    if "cover statement" not in (ROOT / row["protocol_reachability"]["log"]["path"]).read_text():
        raise ValueError("No protocol cover was reached")

    if len(row["candidates"]) != 2:
        raise ValueError("Expected two original architectures")
    timing_policies = set()
    values = {}
    for candidate in row["candidates"]:
        name = "ppc" if "ppc__" in candidate["candidate_id"] else "tree"
        values[name] = candidate
        if candidate["source_family"] != "opentitan_prim":
            raise ValueError("Wrong source family")
        if candidate["source_commit"] != pins["commit"]:
            raise ValueError("Candidate revision differs")
        if candidate["license_spdx"] != "Apache-2.0" or (
                candidate["provenance_tier"] != "A_authentic_unmodified_upstream_source"):
            raise ValueError("Original source provenance changed")
        for key in ("original_module", "graph", "hierarchical_netlist",
                    "mapped_netlist", "synthesis_receipt", "timing_receipt"):
            artifact(candidate[key], f"{name}:{key}")
        map_proof = candidate["source_to_final_map"]
        if map_proof["status"] != "pass":
            raise ValueError("Source-to-map proof failed")
        artifact(map_proof["status_file"], f"{name}:map_status")
        artifact(map_proof["log"], f"{name}:map_log")
        graph = json.loads((ROOT / candidate["graph"]["path"]).read_text())
        if not graph["authentic_source"] or graph["provenance"]["augmentation"]:
            raise ValueError("Graph provenance is not authentic")
        synth = json.loads((ROOT / candidate["synthesis_receipt"]["path"]).read_text())
        timing = json.loads((ROOT / candidate["timing_receipt"]["path"]).read_text())
        if synth["status"] != "complete" or timing["measurement_status"] != "measured":
            raise ValueError("Unqualified hardware outcome")
        if candidate["area_library_units"] != synth["metrics"]["cell_area_library_units"]:
            raise ValueError("Area label differs from synthesis")
        if candidate["operating_period_ns"] != timing["metrics"]["operating_period_ns"]:
            raise ValueError("Period label differs from OpenSTA")
        if candidate["estimated_min_period_ns"] != timing["metrics"]["estimated_min_period_ns"]:
            raise ValueError("Minimum period differs from OpenSTA")
        if candidate["flip_flop_count"] != 8 or synth["metrics"]["latch_cell_count"] != 0:
            raise ValueError("Unexpected mapped state")
        for phase in ("reference", "verification"):
            data = timing[phase]["timing_data"]
            if data["status"] != "characterized" or any(
                data[key] != 0 for key in (
                    "max_slew_violation_count", "max_capacitance_violation_count",
                    "max_fanout_violation_count"
                )
            ) or data["worst_setup_slack_ns"] < 0 or data["worst_hold_slack_ns"] < 0:
                raise ValueError("Timing or electrical check failed")
        timing_policies.add(canonical_hash(timing["constraints"]))
        if any(candidate[key] is not None for key in (
            "latency_cycles", "throughput_operations_per_second", "power_watts"
        )):
            raise ValueError("Unmeasured metric was filled")
        if not (math.isfinite(candidate["area_library_units"]) and
                math.isfinite(candidate["operating_period_ns"]) and
                candidate["area_library_units"] > 0 and
                candidate["operating_period_ns"] > 0):
            raise ValueError("Invalid measured metric")
        checks.append(f"{name}:hardware_and_proofs")
    if set(values) != {"ppc", "tree"} or len(timing_policies) != 1:
        raise ValueError("Missing candidate or unequal timing policy")
    ppc, tree = values["ppc"], values["tree"]
    if not (tree["area_library_units"] < ppc["area_library_units"] and
            tree["operating_period_ns"] < ppc["operating_period_ns"]):
        raise ValueError("Dominance label changed")
    if row["area_preferred_candidate_id"] != tree["candidate_id"] or (
            row["operating_period_preferred_candidate_id"] != tree["candidate_id"]) or (
            row["pareto_front_area_period"] != [tree["candidate_id"]]):
        raise ValueError("Comparison labels are wrong")
    if summary["record_count"] != 1 or summary["candidate_count"] != 2 or (
            summary["training_ready"] is not False) or any(
            summary[key] != 0 for key in ("latency_labels", "throughput_labels", "power_labels")):
        raise ValueError("Summary overstates data coverage")
    audit = {
        "schema_version": "monolith-verified-arbiter-quality-audit-v1",
        "status": "passed",
        "checks_passed": len(checks),
        "checks_failed": 0,
        "record_count": 1,
        "training_ready": False,
        "claim_limit": summary["claim_limit"],
    }
    out = DATASET / "quality-audit.json"
    text = json.dumps(audit, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if out.exists() and out.read_text() != text:
        raise FileExistsError("Refusing to overwrite changed quality audit")
    out.write_text(text)
    print(json.dumps(audit, sort_keys=True))


if __name__ == "__main__":
    main()
