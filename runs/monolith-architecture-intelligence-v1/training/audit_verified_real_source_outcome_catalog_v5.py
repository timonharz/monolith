#!/usr/bin/env python3
"""Integrity audit for the v5 additive authentic-source outcome catalog."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
CAT = TRACK / "source-expansion/verified-real-source-outcome-catalog-v5"
PARENT = TRACK / "source-expansion/verified-real-source-outcome-catalog-v4"
FROZEN = TRACK / "dataset/multi-family-verified-source-outcomes-v2"
SOURCE_ROOT = ROOT / "runs/monolith-v0.3/sources/audit-bgordeev"
LIB = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
OUT = CAT / "quality-audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(results: list, key: str, ok: bool, detail: str) -> None:
    results.append({"check": key, "status": "pass" if ok else "fail", "detail": detail})


def main() -> int:
    results = []
    cat_summary = json.loads((CAT / "summary.json").read_text())
    refs_path = CAT / "refs.jsonl"
    refs = [json.loads(line) for line in refs_path.read_text().splitlines() if line.strip()]
    parent_summary = json.loads((PARENT / "summary.json").read_text())
    parent_audit = json.loads((PARENT / "quality-audit.json").read_text())
    frozen_summary = json.loads((FROZEN / "summary.json").read_text())
    check(results, "catalog-v5-ref-hash", sha(refs_path) == cat_summary["records_sha256"],
          "v5 refs.jsonl SHA matches its immutable catalog summary")
    check(results, "parent-v4-audit", parent_audit.get("status") == "pass" and
          parent_audit.get("failed_count") == 0 and sha(PARENT / "refs.jsonl") == parent_summary["records_sha256"],
          "parent v4 quality audit and refs remain hash-valid")
    check(results, "frozen-main-dataset", sha(FROZEN / "records.jsonl") == frozen_summary["records_sha256"]
          and frozen_summary["record_count"] == 41,
          "historical 41-row dataset remains byte-hash-valid and unchanged")

    prefix = "runs/monolith-architecture-intelligence-v1/source-expansion/bgordeev-int8-matmul-source-outcomes-v2/"
    new_refs = [item for item in refs if item.get("source_outcome_record", "").startswith(prefix)]
    check(results, "new-record-count", len(new_refs) == 2,
          f"found {len(new_refs)} appended same-spec source outcomes")
    check(results, "family-and-catalog-counts", cat_summary["record_count"] == 53
          and cat_summary["authentic_source_family_count"] == 10
          and cat_summary["records_by_family"].get("bgordeev_int8_matmul") == 2,
          "catalog v5 contains 53 outcomes across ten source families, including two Bgordeev records")
    check(results, "timing-and-proof-counts", cat_summary["timing_status_counts"].get("measured") == 51
          and cat_summary["source_to_mapped_proof_status_counts"].get("pass") == 43
          and cat_summary["source_to_mapped_proof_status_counts"].get("not_proven") == 10,
          "v5 carries forward 49 measured timing rows and 41 map proofs, then adds two clean timing/map-proof rows")

    manifest_path = SOURCE_ROOT / "audit-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entries = {item["relative_path"]: item["sha256"] for item in manifest["source_files"]}
    source_hash_ok = proof_hash_ok = graph_hash_ok = mapped_hash_ok = True
    timing_ok = repair_ok = area_ok = True
    reset_formal_ok = ranker_ok = True
    proof_count = timing_count = 0
    buf = LIB.read_text()
    import re
    buf_cell = re.search(r"cell\s*\(BUF_X1\)\s*\{(?P<body>.*?)\n\s*\}", buf, re.S)
    area_match = re.search(r"\barea\s*:\s*([0-9.]+)\s*;", buf_cell.group("body")) if buf_cell else None
    buf_area = float(area_match.group(1)) if area_match else None
    outcomes = {}

    for ref in new_refs:
        outcome_path = ROOT / ref["source_outcome_record"]
        outcome = json.loads(outcome_path.read_text())
        outcomes[outcome["source"]["top"]] = outcome
        source_hash_ok &= sha(outcome_path) == ref["source_outcome_record_sha256"]
        source = outcome["source"]
        source_hash_ok &= source["manifest_sha256"] == sha(manifest_path)
        source_hash_ok &= sha(SOURCE_ROOT / "LICENSE") == entries.get("LICENSE")
        proof = outcome["verification"]["source_to_final_mapped_bounded_equivalence"]
        proof_count += proof.get("status") == "pass"
        proof_hash_ok &= proof.get("mapped_netlist_sha256") == outcome["timing"]["final_netlist_sha256"]
        proof_log = ROOT / proof["log"]
        proof_script = ROOT / proof["script"]
        proof_hash_ok &= proof_log.is_file() and "SAT proof finished - no model found: SUCCESS!" in proof_log.read_text(errors="replace")
        reset_formal_ok &= proof_script.is_file() and "-set-at 1 in_rst_n 0 -set-at 2 in_rst_n 1" in proof_script.read_text()
        for file_ref in source["source_files"]:
            relative = (ROOT / file_ref["path"]).relative_to(SOURCE_ROOT).as_posix()
            source_file = ROOT / file_ref["path"]
            source_hash_ok &= source_file.is_file() and sha(source_file) == file_ref["sha256"] == entries.get(relative)
            source_hash_ok &= proof.get("source_sha256", {}).get(file_ref["path"]) == file_ref["sha256"]
        graph = ROOT / outcome["architecture_graph"]["path"]
        graph_hash_ok &= graph.is_file() and sha(graph) == outcome["architecture_graph"]["sha256"]
        synthesis = json.loads((ROOT / outcome["synthesis"]["receipt"]).read_text())
        mapped = Path(synthesis["mapped_verilog"])
        mapped_hash_ok &= mapped.is_file() and sha(mapped) == outcome["synthesis"]["mapped_netlist_sha256"]
        timing_receipt = ROOT / outcome["timing"]["receipt"]
        timing = json.loads(timing_receipt.read_text())
        timing_count += timing.get("measurement_status") == "measured"
        timing_ok &= (timing.get("measurement_status") == "measured"
                      and outcome["timing"]["status"] == "measured"
                      and outcome["timing"]["constraints"].get("reset_port") == "rst_n"
                      and outcome["timing"]["constraints"].get("reset_inactive_value") == 1)
        for phase in (timing.get("reference", {}).get("timing_data", {}),
                      timing.get("verification", {}).get("timing_data", {})):
            for metric in ("max_capacitance_violation_count", "max_slew_violation_count", "max_fanout_violation_count"):
                if phase.get(metric) is not None:
                    timing_ok &= float(phase[metric]) == 0.0
        repairs = outcome["timing"].get("electrical_repairs", [])
        repair_ok &= bool(repairs) and all(item.get("postmap_equivalence", {}).get("status") == "pass" for item in repairs)
        for repair in repairs:
            receipt = json.loads((ROOT / repair["repair_receipt"]).read_text())
            repair_ok &= receipt.get("timing_constraints_modified") is False
        buffer_count = sum(int(item["buffer_count"]) for item in repairs)
        area_before = float(outcome["ppa_outcome"]["mapped_cell_area_library_units_before_repair"])
        area_after = float(outcome["ppa_outcome"]["mapped_cell_area_library_units_after_repair"])
        if buf_area is not None:
            area_ok &= abs(area_after - (area_before + buffer_count * buf_area)) <= 1e-6
        ranker_ok &= outcome["dataset_admission"].get("eligible_for_same_spec_architecture_ranking") is True
        ranker_ok &= ref.get("same_spec_architecture_ranker_admitted") is True

    test_path = ROOT / cat_summary["new_outcomes"][0]["source_expansion_summary"]
    addendum_path = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/bgordeev-int8-matmul-source-outcomes-v2/summary.json"
    addendum = json.loads(addendum_path.read_text())
    behavior_path = ROOT / addendum["shared_behavioral_test"]
    behavior = json.loads(behavior_path.read_text())
    simulation_ok = (behavior.get("status") == "passed" and behavior.get("test_count") == 14
                     and behavior.get("failed_test_count") == 0 and behavior.get("python_oracle_return_code") == 0
                     and behavior.get("latency_cycles") == {"sequential_matmul": 81, "matmul_controller": 11})
    simulation_ok &= all(outcome.get("verification", {}).get("shared_upstream_behavioral_test") == behavior
                         for outcome in outcomes.values())

    pair_path = ROOT / addendum["matched_pair"]
    pair = json.loads(pair_path.read_text())
    pair_ok = pair.get("status") == "qualified_same_spec_pair" and pair.get("ranker_label_admission") is True
    pair_ok &= pair.get("specification", {}).get("matrix_size") == 4
    pair_ok &= pair.get("specification", {}).get("accumulator_width") == 32
    pair_ok &= pair.get("specification", {}).get("operation") == "C=A*B signed INT8 matrix multiply"
    pair_ok &= {item["record_id"] for item in pair["alternatives"].values()} == {ref["design_id"] for ref in new_refs}
    pair_ok &= pair.get("comparison", {}).get("latency_speedup_systolic_over_sequential") == 81 / 11
    pair_ok &= all(ref.get("same_spec_architecture_pair_record") == addendum["matched_pair"]
                   and ref.get("same_spec_architecture_pair_record_sha256") == sha(pair_path) for ref in new_refs)
    timing_constraints = [outcome["timing"]["constraints"] for outcome in outcomes.values()]
    pair_ok &= len(timing_constraints) == 2 and timing_constraints[0] == timing_constraints[1]

    check(results, "pinned-source-and-proof-hashes", bool(new_refs) and source_hash_ok and proof_hash_ok,
          "both source closures match the MIT manifest; reset-initialized SAT logs, scripts, and mapped-netlist hashes are linked")
    check(results, "architecture-graph-hashes", bool(new_refs) and graph_hash_ok,
          "both exact-source flattened hierarchy graphs match their outcome records")
    check(results, "mapped-netlist-hashes", bool(new_refs) and mapped_hash_ok,
          "both original synthesis netlists match their Nangate45 synthesis receipts")
    check(results, "reset-initialized-source-map-proofs", proof_count == 2 and reset_formal_ok,
          f"{proof_count}/2 proofs pass after a reset-active first step and reset release on step 2")
    check(results, "opensta-clean-operating-points", timing_count == 2 and timing_ok,
          f"{timing_count}/2 timing records pass unchanged SDC with zero final cap/slew/fanout violations")
    check(results, "electrical-repair-equivalence", repair_ok,
          "each cap-repair pass is post-map equivalent and declares unchanged timing constraints")
    check(results, "post-repair-area-reconstruction", buf_area is not None and area_ok,
          "repaired area equals mapped area plus the pinned BUF_X1 area times exact inserted-buffer counts")
    check(results, "deterministic-multi-transaction-behavior", simulation_ok,
          "the same upstream-derived 14-assertion bench and independent Python oracle pass; latency is 81 vs 11 cycles")
    check(results, "same-spec-pair-linkage", pair_ok,
          "two records link to one N=4 INT8/INT32 pair measured with identical timing constraints")
    check(results, "ranker-pair-count", cat_summary["same_spec_architecture_pair_count"] == 1
          and cat_summary["ranker_admission_count_in_additive_records"] == 1 and ranker_ok,
          "one pairwise label is admitted; neither record is counted as an extra independent family")
    check(results, "no-premature-training", "no training was started" in " ".join(addendum.get("limitations", [])),
          "the one-pair addendum explicitly did not start PPA-ranker training")

    passed = sum(item["status"] == "pass" for item in results)
    audit = {"schema_version": "monolith-real-source-outcome-catalog-audit-v1",
             "audit_id": "verified-real-source-outcome-catalog-v5-quality-audit",
             "catalog_summary": "runs/monolith-architecture-intelligence-v1/source-expansion/verified-real-source-outcome-catalog-v5/summary.json",
             "catalog_summary_sha256": sha(CAT / "summary.json"),
             "audit_script": Path(__file__).resolve().relative_to(ROOT).as_posix(),
             "audit_script_sha256": sha(Path(__file__)),
             "record_count_audited": len(new_refs), "check_count": len(results),
             "passed_count": passed, "failed_count": len(results) - passed,
             "status": "pass" if passed == len(results) else "fail", "checks": results,
             "limitations": ["The pair has finite upstream-derived functional coverage and bounded mapping fidelity, not an unbounded source-level specification proof.",
                             "Timing is Nangate45 pre-layout with asynchronous reset held inactive; reset recovery/removal, parasitics, routing, power, and silicon are outside the claim.",
                             "There is one pair from one source family; no training or held-out-family claim follows from this addition."]}
    OUT.write_text(json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({key: audit[key] for key in ("status", "record_count_audited", "check_count", "passed_count", "failed_count")}, indent=2))
    if passed != len(results):
        print(json.dumps([item for item in results if item["status"] != "pass"], indent=2))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
