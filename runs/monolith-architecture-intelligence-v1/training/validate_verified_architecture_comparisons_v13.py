#!/usr/bin/env python3
"""Audit the popcount evidence, labels, and source-family leakage grouping."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from build_verified_architecture_comparisons_v13 import components


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-architecture-comparisons-v12"
DATASET = RUN / "dataset/verified-architecture-comparisons-v13"
PAIR = RUN / "source-expansion/pulp-ibex-popcount-pair-v1"
TIER = "A_authentic_open_source_same_spec_architecture_pair"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref_ok(reference: dict) -> bool:
    path = ROOT / reference["path"]
    return path.is_file() and sha(path) == reference["sha256"]


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    checks: list[dict] = []

    def require(name: str, ok: bool) -> None:
        checks.append({"check": name, "passed": bool(ok)})
        if not ok:
            raise ValueError(f"v13 audit failed: {name}")

    parent = rows(PARENT / "comparisons.jsonl")
    data = rows(DATASET / "comparisons.jsonl")
    require("one authentic pair appended", len(data) == len(parent) + 1 and
            data[-1]["comparison_id"] == "pulp_common_cells__ibex__u32_popcount")
    require("historical quarantine unchanged", (DATASET / "quarantined-comparisons.jsonl").read_bytes() ==
            (PARENT / "quarantined-comparisons.jsonl").read_bytes())
    component_map = components(data)
    for old, new in zip(parent, data[:-1]):
        if old["provenance_tier"] == TIER:
            restored = dict(new)
            require(f"component ID assigned: {old['comparison_id']}",
                    restored.pop("source_family_task_connected_component") == component_map[old["comparison_id"]])
            require(f"all inherited evidence unchanged: {old['comparison_id']}", restored == old)
        else:
            require("generated diagnostic unchanged", new == old)
    require("exact two leakage-connected components", len(set(component_map.values())) == 2 and
            len({component_map[row["comparison_id"]] for row in data if row["functional_task_group"] in
                 ("u32_addition", "fifo_ordered_ready_valid", "u32_popcount")}) == 1)

    row = data[-1]
    qual_path = PAIR / "qualification-v1/result.json"
    qual = json.loads(qual_path.read_text())
    source = json.loads((PAIR / "source-sim-v1/result.json").read_text())
    mapped = json.loads((PAIR / "mapped-sim-v1/result.json").read_text())
    formal = json.loads((PAIR / "formal-pair-v1/result.json").read_text())
    require("source and mapped oracle agree on reset and throughput workload",
            source["status"] == mapped["status"] == "pass" and source["metrics"] == mapped["metrics"] ==
            {"cycles": 1066, "accepted": 1000, "back_to_back": 937, "resets": 3,
             "errors": 0, "latency_cycles": 1, "initiation_interval_cycles": 1})
    script = (PAIR / "formal-pair-v1/proof.ys").read_text()
    log = (PAIR / "formal-pair-v1/yosys.log").read_text()
    require("unconstrained original-source 32-bit popcount SAT",
            formal["status"] == "pass" and formal["returncode"] == 0 and
            "sat -verify -prove mismatch 0" in script and "SUCCESS" in log and
            "-top popcount_pair_formal" in script and "-D SYNTHESIS=1" in script)
    require("same contract, library and timing policy", qual["status"] ==
            "qualified_exhaustive_source_bounded_mapping_and_finite" and
            row["functional_contract"]["sha256"] == qual["functional_contract"]["sha256"] and
            row["technology"]["library_sha256"] == qual["library"]["sha256"] and
            row["timing_comparison_policy"]["policy_sha256"] == qual["timing_policy_sha256"] and
            row["source_family_task_connected_component"] == component_map[row["comparison_id"]])
    require("comparison and source refs are pinned", ref_ok(row["functional_contract"]["receipt"]) and
            ref_ok(row["pair_formal_equivalence"]["receipt"]) and
            all(candidate["outcome_artifact"] == {"path": qual_path.relative_to(ROOT).as_posix(),
                                                  "sha256": sha(qual_path)} for candidate in row["candidates"]))
    pin = json.loads((PAIR / "source-manifest.json").read_text())
    require("pinned source revisions and source files", pin["families"]["ibex"]["commit"] ==
            "f4515520c0045bb8ef1e72d46ed82499a6ac5f18" and
            pin["families"]["pulp_common_cells_in_cva6"]["commit"] ==
            "2ef1c1b1fca419354920c5487293bc605294904e" and
            all(ref_ok(r) for family in pin["families"].values() for r in family["sources"]))
    for candidate in row["candidates"]:
        name = "pulp" if candidate["source_family"] == "pulp_common_cells_in_cva6" else "ibex"
        item = qual["candidates"][name]
        base = PAIR / "candidates" / name
        original_timing = json.loads((base / "timing/result.json").read_text())
        timing = json.loads((base / "timing-repaired-v1/result.json").read_text())
        synth = json.loads((base / "synthesis/result.json").read_text())
        repair = json.loads((base / "repair-v1/repair.json").read_text())
        mapping = json.loads((base / "source-to-final-map-v1/result.json").read_text())
        repair_proof = json.loads((base / "mapped-repair-equivalence-v1/result.json").read_text())
        manifest = json.loads((ROOT / candidate["source_manifest"]["path"]).read_text())
        expected_params = {"INPUT_WIDTH": 32} if name == "pulp" else {"RV32B": "RV32BFull"}
        require(f"{name} exact source and graph provenance", ref_ok(candidate["source_manifest"]) and
                manifest["configuration"]["parameters"] == expected_params and
                all(ref_ok(r) for r in candidate["rtl_source_hashes"]) and
                candidate["architecture_fingerprint"] == sha(ROOT / candidate["graph_reference"]["path"]) and
                candidate["architecture_fingerprint"] == item["architecture_fingerprint"])
        require(f"{name} equivalence-checked bounded mapping", mapping["status"] ==
                repair_proof["status"] == "pass" and mapping["sequence_depth"] == 2 and
                mapping["repaired_sha256"] == sha(base / "repair-v1/mapped-hold-repaired.v") and
                repair["new_cells"] == ["BUF_X1", "BUF_X1"] and repair["timing_constraints_modified"] is False and
                all(ref_ok(candidate["verification"][key]["receipt"]) for key in
                    ("source_to_mapped", "functional_simulation", "mapped_functional_simulation")))
        require(f"{name} original hold failure and repaired timing closure",
                original_timing["measurement_status"] == "timing_violations" and
                original_timing["metrics"]["verified_hold_slack_ns"] < 0 and
                timing["measurement_status"] == "measured" and
                timing["constraints"] == original_timing["constraints"] and
                timing["constraints_digest"] == qual["timing_policy_sha256"] and
                timing["metrics"]["verified_hold_slack_ns"] >= 0 and
                timing["metrics"]["verified_setup_slack_ns"] >= 0 and
                all(timing["verification"]["timing_data"][key] == 0 for key in
                    ("max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count")))
        perf = candidate["performance"]
        require(f"{name} exact measured and derived labels",
                math.isclose(perf["mapped_area_library_units_after_buffer_repair"],
                             synth["metrics"]["cell_area_library_units"] + 2 * 0.798, abs_tol=1e-9) and
                perf["minimum_period_ns"] == timing["metrics"]["estimated_min_period_ns"] and
                perf["operating_period_ns"] == timing["metrics"]["operating_period_ns"] and
                perf["mean_latency_cycles"] == perf["mean_initiation_interval_cycles"] == 1 and
                perf["mean_latency_ns"] == perf["operating_period_ns"] and
                math.isclose(perf["mean_sustained_operations_per_second"],
                             1e9 / perf["operating_period_ns"], rel_tol=1e-12))
    require("area/timing tradeoff remains Pareto nondominated", set(row["pareto_front_area_period_latency_throughput"]) ==
            {candidate["candidate_id"] for candidate in row["candidates"]})
    summary = json.loads((DATASET / "summary.json").read_text())
    inherited = json.loads((DATASET / "quality-audit.json").read_text())
    require("six pairs, four tasks, two leakage groups and no training admission",
            summary["authentic_pair_count"] == 6 and summary["authentic_functional_task_group_count"] == 4 and
            summary["source_family_task_connected_component_count"] == 2 and summary["training_ready"] is False and
            inherited["status"] == "passed" and inherited["checks_passed"] >= 226 and inherited["checks_failed"] == 0)
    audit = {"protocol": "monolith-verified-architecture-comparisons-v13-popcount-evidence-audit",
             "status": "passed", "checks_passed": len(checks), "checks_failed": 0,
             "checks": checks,
             "claim_limit": "Exhaustive source combinational equivalence, bounded initialized source-to-final-map proof, finite source/mapped transaction checks and valid pre-layout Nangate45 timing. Two leakage-free components cannot support held-out neural comparison.",
             "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v13.py"}
    output = DATASET / "quality-audit-v13.json"
    body = json.dumps(audit, sort_keys=True, indent=2) + "\n"
    if output.exists() and output.read_text() != body:
        raise FileExistsError(f"Refusing to overwrite changed v13 audit: {output}")
    if not output.exists():
        output.write_text(body)
    print(json.dumps({"status": audit["status"], "checks_passed": len(checks), "checks_failed": 0}, sort_keys=True))


if __name__ == "__main__":
    main()
