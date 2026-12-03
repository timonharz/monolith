#!/usr/bin/env python3
"""Audit the new FIFO row beyond the inherited comparison-schema validator."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-architecture-comparisons-v8"
DATASET = RUN / "dataset/verified-architecture-comparisons-v10"
FIFO = RUN / "source-expansion/pulp-fifo-pair-v1"
CV_MANIFEST = RUN / "source-expansion/cva6-v5.3.0-source-manifest.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref_ok(ref: dict) -> bool:
    return sha(ROOT / ref["path"]) == ref["sha256"]


def git_blob(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def main() -> None:
    checks = []

    def require(name: str, condition: bool) -> None:
        checks.append({"check": name, "passed": bool(condition)})
        if not condition:
            raise ValueError(f"FIFO dataset audit failed: {name}")

    parent_rows = [json.loads(line) for line in (PARENT / "comparisons.jsonl").read_text().splitlines()]
    rows = [json.loads(line) for line in (DATASET / "comparisons.jsonl").read_text().splitlines()]
    require("parent rows frozen byte-for-byte", rows[:-1] == parent_rows)
    require("parent quarantine frozen byte-for-byte",
            (DATASET / "quarantined-comparisons.jsonl").read_bytes() ==
            (PARENT / "quarantined-comparisons.jsonl").read_bytes())
    row = rows[-1]
    require("new pair is authentic FIFO", row["comparison_id"] == "pulp_common_cells__generic_vs_fifo_v3__32x8"
            and row["provenance_tier"].startswith("A_") and row["functional_task_group"] == "fifo_32x8")
    require("family split deferred", row["data_split"] == "deferred_family_holdout"
            and row["training_eligible"] is False and row["source_family_identity"] == ["pulp_common_cells_in_cva6"])
    require("no scalarized or physical power claim", row["performance_is_not_scalarized"] is True
            and all(c["performance"]["power_watts"] is None and not c["timing"]["physical_parasitics"]
                    for c in row["candidates"]))
    qual_path = FIFO / "qualification-v1/result.json"
    qual = json.loads(qual_path.read_text())
    require("qualification frozen and admitted", qual["status"] == "qualified_bounded_and_finite"
            and all(c["outcome_artifact"] == {"path": qual_path.relative_to(ROOT).as_posix(),
                                               "sha256": sha(qual_path)} for c in row["candidates"]))
    require("functional contract exactly matches qualification",
            row["functional_contract"] == qual["functional_contract"])
    source_sim = json.loads((FIFO / "source-sim-v1/result.json").read_text())
    mapped_sim = json.loads((FIFO / "mapped-sim-v1/result.json").read_text())
    source_log = (FIFO / "source-sim-v1/simulation.log").read_text()
    mapped_log = (FIFO / "mapped-sim-v1/simulation.log").read_text()
    require("both independent queue-oracle runs passed", source_sim["status"] == mapped_sim["status"] == "pass"
            and "cycles=2064 checks=4134" in source_log and "cycles=2064 checks=4134" in mapped_log
            and "resets=3" in source_log and "resets=3" in mapped_log)
    steady = json.loads((FIFO / "steady-benchmark-v1/result.json").read_text())
    measured = {"isolated_count": 64, "mean_isolated_latency_cycles": 1,
                "steady_transfers": 128, "steady_ii_cycles": 1}
    require("source and mapped latency/throughput measurements agree",
            steady["status"] == "pass" and steady["source"]["measurements"] == measured
            and steady["mapped"]["measurements"] == measured)
    formal_path = FIFO / "formal-pair-v3/result.json"
    formal = json.loads(formal_path.read_text())
    formal_log = (formal_path.parent / "yosys.log").read_text()
    require("bounded pair proof includes legal-input assumptions",
            formal["status"] == "pass" and formal["depth_cycles"] == 10
            and "Import constraint from assume cell" in formal_log
            and "Import proof for assert" in formal_log
            and "SAT proof finished - no model found" in formal_log)
    require("pair proof is not misrepresented as unbounded", "Bounded only" in formal["proof_scope"]
            and "unbounded" in qual["claim_limits"].lower())
    manifest = json.loads(CV_MANIFEST.read_text())
    tree = {entry["path"]: entry for entry in manifest["tree_entries"]}
    require("CVA6 pinned commit", manifest["commit"] == "2ef1c1b1fca419354920c5487293bc605294904e")
    for candidate in row["candidates"]:
        name = "generic" if "generic" in candidate["candidate_id"] else "v3"
        item = qual["candidates"][name]
        base = FIFO / "candidates" / name
        source = ROOT / item["rtl_source_hashes"][0]["path"]
        tree_entry = tree[source.relative_to(RUN / "source-expansion/upstream/cva6-v5.3.0").as_posix()]
        require(f"{name} exact upstream blob and SHL license",
                git_blob(source) == tree_entry["git_object_id"] and tree_entry["sha256"] == sha(source)
                and "Solderpad Hardware" in source.read_text()[:250]
                and candidate["license_spdx"] == "SHL-0.51")
        mapping = json.loads((base / "source-to-map-v3/result.json").read_text())
        mapping_script = (base / "source-to-map-v3/proof.ys").read_text()
        require(f"{name} source-to-mapped response-depth proof",
                mapping["status"] == "pass" and "sat -seq 3" in mapping_script
                and "-set-at 1 in_rst_n 0" in mapping_script
                and mapping["mapped_netlist_sha256"] == sha(base / "synthesis/mapped.v"))
        timing = json.loads((base / "timing-original/result.json").read_text())
        synthesis = json.loads((base / "synthesis/result.json").read_text())
        require(f"{name} original mapped timing and electrical closure",
                timing["measurement_status"] == "measured" and synthesis["status"] == "complete"
                and timing["constraints_digest"] == qual["timing_policy_sha256"]
                and all(timing["verification"]["timing_data"][key] == 0 for key in (
                    "max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count"))
                and timing["metrics"]["verified_setup_slack_ns"] >= 0
                and timing["metrics"]["verified_hold_slack_ns"] >= 0)
        perf = candidate["performance"]
        require(f"{name} labels derive from exact receipts",
                perf["mapped_area_library_units_after_buffer_repair"] == synthesis["metrics"]["cell_area_library_units"]
                and perf["minimum_period_ns"] == timing["metrics"]["estimated_min_period_ns"]
                and perf["operating_period_ns"] == timing["metrics"]["operating_period_ns"]
                and perf["mean_latency_cycles"] == 1 and perf["mean_initiation_interval_cycles"] == 1
                and math.isclose(perf["mean_sustained_operations_per_second"],
                                 1e9 / timing["metrics"]["operating_period_ns"], rel_tol=1e-12))
        require(f"{name} graph and source evidence hashes",
                ref_ok(candidate["graph_reference"]) and ref_ok(candidate["source_manifest"])
                and all(ref_ok(r) for r in candidate["rtl_source_hashes"])
                and ref_ok(candidate["verification"]["source_to_mapped"]["receipt"]))
    require("generic only Pareto member", row["pareto_front_area_period_latency_throughput"] ==
            ["pulp_common_cells__fifo_generic_32x8"])
    summary = json.loads((DATASET / "summary.json").read_text())
    require("v10 count and train gate", summary["authentic_pair_count"] == 4
            and summary["authentic_functional_task_group_count"] == 3
            and summary["training_ready"] is False)
    inherited = json.loads((DATASET / "quality-audit.json").read_text())
    require("inherited validator passed", inherited["status"] == "passed"
            and inherited["checks_failed"] == 0 and inherited["checks_passed"] >= 176)
    audit = {"protocol": "monolith-verified-architecture-comparisons-v10-evidence-audit",
             "status": "passed", "checks_passed": len(checks), "checks_failed": 0,
             "checks": checks,
             "claim_limit": "One additional authentic FIFO pair is admitted under bounded formal and finite functional evidence. Dataset remains too small for held-out ranking or learned-search claims.",
             "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v10.py"}
    path = DATASET / "quality-audit-v10.json"
    text = json.dumps(audit, sort_keys=True, indent=2) + "\n"
    if path.exists() and path.read_text() != text:
        raise FileExistsError(f"Refusing to overwrite changed audit: {path}")
    path.write_text(text)
    print(json.dumps({"status": audit["status"], "checks_passed": audit["checks_passed"],
                      "checks_failed": audit["checks_failed"]}, sort_keys=True))


if __name__ == "__main__":
    main()
