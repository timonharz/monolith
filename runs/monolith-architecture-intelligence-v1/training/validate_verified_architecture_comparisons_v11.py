#!/usr/bin/env python3
"""Audit compositional FIFO proof, exact labels, and related-task grouping."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-architecture-comparisons-v10"
DATASET = RUN / "dataset/verified-architecture-comparisons-v11"
PAIR = RUN / "source-expansion/zprize-pulp-fifo-d1-v1"
ZTREE = ROOT / "runs/monolith-public-allocation-corpus-v2/upstream-metadata/zprize/tree.json"
PMANIFEST = RUN / "source-expansion/cva6-v5.3.0-source-manifest.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_blob(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def ref_ok(ref: dict) -> bool:
    return sha(ROOT / ref["path"]) == ref["sha256"]


def main() -> None:
    checks = []

    def require(name: str, ok: bool) -> None:
        checks.append({"check": name, "passed": bool(ok)})
        if not ok:
            raise ValueError(f"v11 audit failed: {name}")

    parent = [json.loads(line) for line in (PARENT / "comparisons.jsonl").read_text().splitlines()]
    rows = [json.loads(line) for line in (DATASET / "comparisons.jsonl").read_text().splitlines()]
    require("one new pair", len(rows) == len(parent) + 1 and rows[-1]["comparison_id"] == "zprize__pulp__fifo_32x1")
    for old, new in zip(parent, rows[:-1]):
        if old["comparison_id"] == "pulp_common_cells__generic_vs_fifo_v3__32x8":
            expected = dict(old)
            expected["functional_task_group"] = "fifo_ordered_ready_valid"
            expected["family_split_group"] = "fifo_ordered_ready_valid"
            require("only related FIFO grouping changed", new == expected)
        else:
            require(f"parent row unchanged: {old['comparison_id']}", new == old)
    require("quarantine unchanged", (DATASET / "quarantined-comparisons.jsonl").read_bytes() ==
            (PARENT / "quarantined-comparisons.jsonl").read_bytes())
    row = rows[-1]
    require("cross-family pair and deferred split", row["source_family_identity"] ==
            ["pulp_common_cells_in_cva6", "zprize_fpga_ntt"]
            and row["functional_task_group"] == "fifo_ordered_ready_valid"
            and row["training_eligible"] is False and row["data_split"] == "deferred_family_holdout")
    qual_path = PAIR / "qualification-v1/result.json"
    qual = json.loads(qual_path.read_text())
    require("qualification status and receipt hash", qual["status"] == "qualified_compositional_induction_and_finite_mapping"
            and all(c["outcome_artifact"]["sha256"] == sha(qual_path) for c in row["candidates"]))
    require("contract matches exact receipt", row["functional_contract"] == qual["functional_contract"])
    source = json.loads((PAIR / "source-pilot-v1/result.json").read_text())
    mapped = json.loads((PAIR / "mapped-pilot-v1/result.json").read_text())
    source_log = (PAIR / "source-pilot-v1/simulation.log").read_text()
    mapped_log = (PAIR / "mapped-pilot-v1/simulation.log").read_text()
    require("same ordered 256-item source/mapped streams", source["status"] == mapped["status"] == "pass"
            and "cycles=704 accepted_z=256 retired_z=256 accepted_p=256 retired_p=256" in source_log
            and "cycles=704 accepted_z=256 retired_z=256 accepted_p=256 retired_p=256" in mapped_log)
    require("directed full-pop difference observed", "full_pop_z=1 full_pop_p_stall=1" in source_log
            and "full_pop_z=1 full_pop_p_stall=1" in mapped_log)
    bench = json.loads((PAIR / "benchmark-v1/result.json").read_text())
    measure = (64, 1, 1, 256, 1, 2, 256, 256, 256, 256, 512)
    require("source and mapped isolated/steady measurements match", bench["status"] == "pass"
            and tuple(bench["source"]["measurement_tuple"]) == measure
            and tuple(bench["mapped"]["measurement_tuple"]) == measure)
    ztree = json.loads(ZTREE.read_text())
    pmanifest = json.loads(PMANIFEST.read_text())
    zentries = {e["path"]: e for e in ztree["tree"]}
    pentries = {e["path"]: e for e in pmanifest["tree_entries"]}
    require("pinned commits", ztree["sha"] == "62eee3c12adbea3bfa57ef312658eeda7adf6153"
            and pmanifest["commit"] == "2ef1c1b1fca419354920c5487293bc605294904e")
    for candidate in row["candidates"]:
        name = "zprize" if candidate["source_family"] == "zprize_fpga_ntt" else "pulp"
        item = qual["candidates"][name]
        base = PAIR / "candidates" / name
        spec_path = base / "source-to-spec-v2/result.json"
        spec = json.loads(spec_path.read_text())
        spec_script = (spec_path.parent / "proof.ys").read_text()
        spec_log = (spec_path.parent / "yosys.log").read_text()
        require(f"{name} queue-spec temporal induction", spec["status"] == "pass"
                and "sat -tempinduct -seq 2" in spec_script
                and "Induction step proven" in spec_log and "Base case for induction length 1 proven" in spec_log)
        mapping_path = base / "source-to-map-v1/result.json"
        mapping = json.loads(mapping_path.read_text())
        mapping_script = (mapping_path.parent / "proof.ys").read_text()
        require(f"{name} reset-aware mapped response proof", mapping["status"] == "pass"
                and "sat -seq 3 -set-at 1 in_rst_n 0" in mapping_script
                and mapping["mapped_netlist"]["sha256"] == sha(base / "synthesis/mapped.v"))
        for source_ref in item["rtl_source_hashes"][:-1]:
            path = ROOT / source_ref["path"]
            if name == "zprize":
                entry = zentries[path.relative_to(ROOT / "runs/monolith-public-allocation-corpus-v2/sources/zprize").as_posix()]
                ok = git_blob(path) == entry["sha"] and "SPDX-License-Identifier: Apache-2.0 OR MIT" in path.read_text()[:250]
            else:
                entry = pentries[path.relative_to(RUN / "source-expansion/upstream/cva6-v5.3.0").as_posix()]
                ok = sha(path) == entry["sha256"] and "Solderpad Hardware" in path.read_text()[:250]
            require(f"{name} exact upstream blob and license: {path.name}", ok)
        synthesis = json.loads((base / "synthesis/result.json").read_text())
        timing = json.loads((base / "timing/result.json").read_text())
        require(f"{name} legal matched OpenSTA profile", synthesis["status"] == "complete"
                and timing["measurement_status"] == "measured"
                and timing["constraints_digest"] == qual["timing_policy_sha256"]
                and all(timing["verification"]["timing_data"][key] == 0 for key in (
                    "max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count"))
                and timing["metrics"]["verified_setup_slack_ns"] >= 0
                and timing["metrics"]["verified_hold_slack_ns"] >= 0)
        perf = candidate["performance"]
        ii = 1 if name == "zprize" else 2
        require(f"{name} labels derive from exact receipts", perf["mapped_area_library_units_after_buffer_repair"] ==
                synthesis["metrics"]["cell_area_library_units"]
                and perf["minimum_period_ns"] == timing["metrics"]["estimated_min_period_ns"]
                and perf["operating_period_ns"] == timing["metrics"]["operating_period_ns"]
                and perf["mean_latency_cycles"] == 1 and perf["mean_initiation_interval_cycles"] == ii
                and math.isclose(perf["mean_sustained_operations_per_second"],
                                 1e9 / (ii * perf["operating_period_ns"]), rel_tol=1e-12))
        require(f"{name} source/graph/proof hashes", ref_ok(candidate["graph_reference"])
                and ref_ok(candidate["source_manifest"])
                and all(ref_ok(r) for r in candidate["rtl_source_hashes"])
                and ref_ok(candidate["verification"]["source_to_queue_spec"]["receipt"])
                and ref_ok(candidate["verification"]["source_to_mapped"]["receipt"]))
    require("both architectures Pareto nondominated", set(row["pareto_front_area_period_latency_throughput"]) ==
            {"zprize_fpga_ntt__fifo_32x1", "pulp_common_cells_in_cva6__fifo_32x1"})
    summary = json.loads((DATASET / "summary.json").read_text())
    require("five pairs, three independent tasks, no training admission", summary["authentic_pair_count"] == 5
            and summary["authentic_functional_task_group_count"] == 3
            and summary["training_ready"] is False)
    inherited = json.loads((DATASET / "quality-audit.json").read_text())
    require("inherited validator passed", inherited["status"] == "passed"
            and inherited["checks_failed"] == 0 and inherited["checks_passed"] >= 199)
    audit = {"protocol": "monolith-verified-architecture-comparisons-v11-evidence-audit",
             "status": "passed", "checks_passed": len(checks), "checks_failed": 0,
             "checks": checks,
             "claim_limit": "The depth-one pair has unbounded source queue-spec induction and bounded source-to-map proofs; mapped workloads remain finite. Related FIFO configurations are kept in one task split and dataset training remains gated.",
             "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v11.py"}
    path = DATASET / "quality-audit-v11.json"
    body = json.dumps(audit, sort_keys=True, indent=2) + "\n"
    if path.exists() and path.read_text() != body:
        raise FileExistsError(f"Refusing to overwrite changed v11 audit: {path}")
    path.write_text(body)
    print(json.dumps({"status": audit["status"], "checks_passed": audit["checks_passed"],
                      "checks_failed": audit["checks_failed"]}, sort_keys=True))


if __name__ == "__main__":
    main()
