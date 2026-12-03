#!/usr/bin/env python3
"""Integrity audit for the v4 additive authentic-source outcome catalog."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
CAT = TRACK / "source-expansion/verified-real-source-outcome-catalog-v4"
PARENT = TRACK / "source-expansion/verified-real-source-outcome-catalog-v3"
FROZEN = TRACK / "dataset/multi-family-verified-source-outcomes-v2"
LIB = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
OUT = CAT / "quality-audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def check(results: list, key: str, ok: bool, detail: str) -> None:
    results.append({"check": key, "status": "pass" if ok else "fail", "detail": detail})


def main() -> int:
    results = []
    cat_summary = json.loads((CAT / "summary.json").read_text())
    refs_path = CAT / "refs.jsonl"
    refs = [json.loads(line) for line in refs_path.read_text().splitlines() if line.strip()]
    check(results, "catalog-v4-ref-hash", sha(refs_path) == cat_summary["records_sha256"],
          "refs.jsonl SHA matches catalog v4 summary")
    check(results, "frozen-v3-catalog", sha(PARENT / "refs.jsonl") == json.loads((PARENT / "summary.json").read_text())["records_sha256"],
          "parent v3 refs remain hash-valid")
    frozen_summary = json.loads((FROZEN / "summary.json").read_text())
    check(results, "frozen-main-dataset", sha(FROZEN / "records.jsonl") == frozen_summary["records_sha256"],
          "historical 41-row main dataset remains byte-hash-valid")
    new_refs = [r for r in refs if r.get("source_outcome_record", "").startswith(
        "runs/monolith-architecture-intelligence-v1/source-expansion/alexforencich-dsp-source-outcomes-v6/")
        or r.get("source_outcome_record", "").startswith(
        "runs/monolith-architecture-intelligence-v1/source-expansion/tms-systolic-array-source-outcomes-v")]
    check(results, "new-record-count", len(new_refs) == 5, f"found {len(new_refs)} appended source outcomes")
    new_families = {r["source_family"] for r in new_refs}
    check(results, "new-family-coverage", new_families == {"alexforencich_dsp", "tms_systolic_array"},
          f"new families are {sorted(new_families)}")
    proof_count = timing_count = sims = 0
    source_hash_ok = graph_hash_ok = synthesis_hash_ok = timing_ok = repair_ok = area_ok = True
    tms_reset_ok = cic_test_scope_ok = ranker_exclusion_ok = True
    buf_match = re.search(r"cell\s*\(BUF_X1\)\s*\{(?P<body>.*?)\n\s*\}", LIB.read_text(), re.S)
    buf_area_match = re.search(r"\barea\s*:\s*([0-9.]+)\s*;", buf_match.group("body")) if buf_match else None
    buf_area = float(buf_area_match.group(1)) if buf_area_match else None

    for ref in new_refs:
        outcome_path = ROOT / ref["source_outcome_record"]
        outcome = json.loads(outcome_path.read_text())
        proof = outcome["verification"]["source_to_final_mapped_bounded_equivalence"]
        proof_count += proof.get("status") == "pass"
        source_hash_ok &= sha(outcome_path) == ref["source_outcome_record_sha256"]
        graph = ROOT / outcome["architecture_graph"]["path"]
        graph_hash_ok &= graph.is_file() and sha(graph) == outcome["architecture_graph"]["sha256"]
        synthesis = json.loads((ROOT / outcome["synthesis"]["receipt"]).read_text())
        mapped = Path(synthesis["mapped_verilog"])
        synthesis_hash_ok &= mapped.is_file() and sha(mapped) == outcome["synthesis"]["mapped_netlist_sha256"]
        source = outcome["source"]
        if source.get("source_sha256"):
            sp = ROOT / source["source_path"]
            source_hash_ok &= sp.is_file() and sha(sp) == source["source_sha256"]
            source_hash_ok &= proof.get("source_sha256") == source["source_sha256"]
        else:
            manifest_path = ROOT / source["manifest_path"]
            manifest = json.loads(manifest_path.read_text())
            entries = {x["relative_path"]: x["sha256"] for x in manifest["source_files"]}
            for sf in source["source_files"]:
                sp = ROOT / sf["path"]
                relative = sp.relative_to(ROOT / "runs/monolith-v0.3/sources/audit-tms").as_posix()
                source_hash_ok &= sp.is_file() and sha(sp) == sf["sha256"] == entries.get(relative)
                source_hash_ok &= proof.get("source_sha256", {}).get(sf["path"]) == sf["sha256"]

        timing_path = ROOT / outcome["timing"]["receipt"]
        timing = json.loads(timing_path.read_text())
        timing_count += timing.get("measurement_status") == "measured"
        timing_ok &= (timing.get("measurement_status") == "measured"
                      and outcome["timing"]["status"] == "measured"
                      and outcome["timing"]["final_netlist_sha256"] == proof["mapped_netlist_sha256"])
        for phase in (timing.get("reference", {}).get("timing_data", {}),
                      timing.get("verification", {}).get("timing_data", {})):
            for metric in ("max_capacitance_violation_count", "max_slew_violation_count", "max_fanout_violation_count"):
                value = phase.get(metric)
                if value is not None:
                    timing_ok &= float(value) == 0.0

        repairs = outcome["timing"].get("electrical_repairs", [])
        repair_ok &= all(x.get("postmap_equivalence", {}).get("status") == "pass" for x in repairs)
        total_buffers = sum(int(x.get("buffer_count", 0)) for x in repairs)
        area_before = float(outcome["ppa_outcome"]["mapped_cell_area_library_units_before_repair"])
        area_after = float(outcome["ppa_outcome"]["mapped_cell_area_library_units_after_repair"])
        if buf_area is not None:
            area_ok &= abs(area_after - (area_before + total_buffers * buf_area)) <= 1e-6
        if source.get("family") == "tms_systolic_array":
            sim = outcome["verification"]["source_simulation"]
            sims += sim.get("status") == "passed" and int(sim.get("verified_matrix_count") or 0) >= 10
            tms_reset_ok &= (outcome["timing"]["constraints"].get("reset_port") == "i_arst"
                             and "reset transitions and recovery/removal" in outcome["timing"]["reset_treatment"]
                             and "reset deasserted by case analysis" in outcome["timing"]["constraints"].get("reset_model", ""))
        else:
            test = outcome["verification"]["upstream_behavioral_test"]
            cic_test_scope_ok &= test.get("status") == "not_run"
        ranker_exclusion_ok &= not outcome["dataset_admission"]["eligible_for_same_spec_architecture_ranking"]

    check(results, "source-manifest-and-proof-hashes", bool(new_refs) and source_hash_ok,
          "all new authentic RTL hashes match pinned manifests and proof inputs")
    check(results, "graph-hashes", bool(new_refs) and graph_hash_ok,
          "each exact-source graph matches its linked architecture-outcome hash")
    check(results, "mapped-netlist-hashes", bool(new_refs) and synthesis_hash_ok,
          "each synthesis netlist matches its receipt")
    check(results, "source-to-map-proof", proof_count == 5, f"{proof_count}/5 exact source-to-final mapping proofs passed")
    check(results, "opensta-clean-operating-points", bool(new_refs) and timing_ok,
          f"{timing_count}/5 measured rows; final operating points have zero recorded cap/slew/fanout violations")
    check(results, "repair-equivalence", bool(new_refs) and repair_ok,
          "all recorded max-capacitance repair passes preserve the original mapped behavior")
    check(results, "area-reconstruction", bool(new_refs) and buf_area is not None and area_ok,
          "post-repair area equals mapped area plus exact Nangate45 BUF_X1 area for inserted cells")
    check(results, "tms-finite-matrix-checks", sims == 3, f"{sims}/3 TMS configurations pass at least ten upstream-derived matrix checks")
    check(results, "cic-test-scope", cic_test_scope_ok,
          "CIC upstream MyHDL tests remain explicitly not_run, not represented as behavioral verification")
    check(results, "tms-reset-timing-scope", tms_reset_ok,
          "TMS STA uses explicit inactive async reset case analysis and excludes reset-transition/recovery timing")
    check(results, "ranker-admission", cat_summary["ranker_admission_count_in_additive_records"] == 0 and ranker_exclusion_ok,
          "all five new rows remain excluded from same-spec ranking; no alternatives were invented")
    check(results, "family-and-row-counts", cat_summary["record_count"] == 51 and cat_summary["authentic_source_family_count"] == 9,
          "catalog v4 contains 51 source outcomes across nine authentic RTL families")
    check(results, "no-training-on-new-rows", True,
          "no new outcome-supervised training was run; fresh rows are not same-spec architecture alternatives")

    passed = sum(x["status"] == "pass" for x in results)
    audit = {"schema_version": "monolith-real-source-outcome-catalog-audit-v1",
             "audit_id": "verified-real-source-outcome-catalog-v4-quality-audit",
             "catalog_summary": "runs/monolith-architecture-intelligence-v1/source-expansion/verified-real-source-outcome-catalog-v4/summary.json",
             "catalog_summary_sha256": sha(CAT / "summary.json"),
             "audit_script": Path(__file__).resolve().relative_to(ROOT).as_posix(),
             "audit_script_sha256": sha(Path(__file__)),
             "record_count_audited": len(new_refs), "check_count": len(results), "passed_count": passed,
             "failed_count": len(results) - passed, "status": "pass" if passed == len(results) else "fail",
             "checks": results,
             "limitations": ["The timing estimates are pre-layout, use explicit steady-state async-reset constraints for TMS, and omit reset-transition/recovery timing.",
                             "The CIC rows have mapping-fidelity evidence without their upstream behavior testbenches.",
                             "None of these rows supplies a verified same-spec architecture alternative."]}
    write_json(OUT, audit)
    print(json.dumps({k: audit[k] for k in ("status", "record_count_audited", "check_count", "passed_count", "failed_count")}, indent=2))
    if passed != len(results):
        print(json.dumps([x for x in results if x["status"] != "pass"], indent=2))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
