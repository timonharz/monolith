#!/usr/bin/env python3
"""Build the first verified multi-family measured source-outcome dataset.

Authentic RTL source-top baselines stay distinct from generated descendants.
Every ranking-admitted sequential row must join exact graph/source/synthesis
hashes, a clean sequential STA record, and a bounded source-to-mapped proof.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
SOURCE_MANIFEST = ROOT / "runs/monolith-real-1/sources/manifest.json"
BASELINE_RECORDS = TRACK / "measurements/source-baselines/records.jsonl"
TIMING_QUALIFICATION = TRACK / "measurements/source-sequential-timing/qualification-v1/summary.json"
GRAPH_CORPUS = TRACK / "dataset/source-architecture/graphs.jsonl"
GRAPH_MANIFEST = TRACK / "dataset/source-architecture/manifest.json"
COMBINATIONAL_PROOF = TRACK / "phase2-source-verification-2026-11-22/measured-baseline-verification-summary-v2.json"
SEQUENTIAL_PROOF_SUMMARIES = (
    TRACK / "phase3-sequential-equivalence-2026-11-22/attempt-v2/summary.json",
    TRACK / "phase3-sequential-equivalence-2026-11-22/attempt-v3/summary.json",
    TRACK / "phase3-sequential-equivalence-2026-11-22/attempt-v4/summary.json",
    TRACK / "phase3-sequential-equivalence-2026-11-22/attempt-v5/summary.json",
)
GENERATED_TIER_D = TRACK / "dataset/verified-generated-n2-outcomes-v3.json"
OUTPUT = TRACK / "dataset/multi-family-verified-source-outcomes-v2"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def immutable_write(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != payload:
            raise FileExistsError(f"Refusing to overwrite a different dataset artifact: {path}")
        return
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(payload)
    temp.replace(path)


def liberty_cell_area(path: Path, cell_name: str) -> float:
    text = path.read_text(errors="replace")
    pattern = re.compile(r"\bcell\s*\(\s*" + re.escape(cell_name) + r"\s*\)\s*\{")
    for match in pattern.finditer(text):
        depth, index = 1, match.end()
        while depth and index < len(text):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
            index += 1
        body = text[match.end():index - 1]
        area = re.search(r"\barea\s*:\s*([0-9.eE+-]+)\s*;", body)
        if area:
            value = float(area.group(1))
            if value > 0 and math.isfinite(value):
                return value
    raise ValueError(f"No positive Liberty area for {cell_name}")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    source_manifest = json.loads(SOURCE_MANIFEST.read_text())
    if source_manifest.get("status") != "acquired":
        raise ValueError("Frozen Real-1 source manifest is not acquired")
    source_manifest_hash = sha256(SOURCE_MANIFEST)
    source_manifest_designs = {design["design_id"]: design for design in source_manifest["designs"]}
    baseline_bytes_hash = sha256(BASELINE_RECORDS)
    baselines = read_jsonl(BASELINE_RECORDS)
    baseline_by_id = {row["source"]["design_id"]: row for row in baselines}
    if len(baselines) != 41 or len(baseline_by_id) != 41:
        raise ValueError("Expected exactly 41 frozen source baseline measurement rows")
    timing_summary = json.loads(TIMING_QUALIFICATION.read_text())
    if (timing_summary.get("status") != "complete"
            or timing_summary.get("design_count") != 34
            or timing_summary.get("qualified_design_count") != 34):
        raise ValueError("All 34 sequential source tops must pass clean timing qualification")
    timing_by_id = {row["design_id"]: row for row in timing_summary["records"]}

    graph_manifest = json.loads(GRAPH_MANIFEST.read_text())
    graph_corpus_hash = sha256(GRAPH_CORPUS)
    if graph_manifest.get("corpus_sha256") != graph_corpus_hash:
        raise ValueError("Source-architecture graph corpus changed from its manifest")
    graph_rows = read_jsonl(GRAPH_CORPUS)
    graphs_by_design: dict[str, list[dict]] = defaultdict(list)
    for graph_row in graph_rows:
        graphs_by_design[graph_row["provenance"]["design_id"]].append(graph_row)

    observed_path = ROOT / "runs/monolith-architecture-intelligence-v1/dataset/source-architecture/real1-observed.jsonl"
    observed_rows = read_jsonl(observed_path)
    observed_by_line = {index: row for index, row in enumerate(observed_rows, 1)}

    combinational_summary = json.loads(COMBINATIONAL_PROOF.read_text())
    comb_proofs = {row["design_id"]: row for row in combinational_summary.get("records", [])}
    seq_proofs = {}
    proof_summaries = []
    for summary_path in SEQUENTIAL_PROOF_SUMMARIES:
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text())
        proof_summaries.append({"path": str(summary_path.relative_to(ROOT)),
                                "sha256": sha256(summary_path),
                                "design_count": summary.get("design_count")})
        for entry in summary.get("records", []):
            result_path = ROOT / entry["result"]
            result = json.loads(result_path.read_text())
            if result.get("status") == "pass":
                seq_proofs[entry["design_id"]] = {
                    "status": "pass",
                    "scope": result["proof_scope"],
                    "method": result["proof_method"],
                    "result": entry["result"],
                    "result_sha256": sha256(result_path),
                    "summary": str(summary_path.relative_to(ROOT)),
                    "summary_sha256": sha256(summary_path),
                    "mapped_verilog_sha256": result["mapped_verilog_sha256"],
                    "synthesis_receipt_sha256": result["synthesis_receipt_sha256"],
                }

    buf_area = liberty_cell_area(LIBERTY, "BUF_X1")
    output_rows = []
    failures = []
    for baseline in baselines:
        source = baseline["source"]
        design_id = source["design_id"]
        graph_candidates = graphs_by_design.get(design_id, [])
        if not graph_candidates:
            failures.append({"design_id": design_id, "reason": "missing exact source graph"})
            continue
        # Some source corpora intentionally preserve multiple modules/views
        # under one parent design ID. Resolve a measured top by its exact
        # observed-record lineage below instead of rejecting unrelated rows.
        graph = None
        for candidate in graph_candidates:
            candidate_ref = candidate.get("source_reference", {})
            observed_candidate = observed_by_line.get(candidate_ref.get("line"))
            if (candidate_ref.get("path") == str(observed_path.relative_to(ROOT))
                    and observed_candidate is not None
                    and canonical_sha(observed_candidate) == candidate_ref.get("record_sha256")
                    and observed_candidate.get("provenance", {}).get("design_id") == design_id):
                if graph is not None:
                    failures.append({"design_id": design_id,
                                     "reason": "multiple graphs match exact source lineage"})
                    graph = None
                    break
                graph = candidate
        if graph is None:
            if not any(item.get("design_id") == design_id
                       and item.get("reason") == "multiple graphs match exact source lineage"
                       for item in failures):
                failures.append({"design_id": design_id,
                                 "reason": "no unique graph matches exact source lineage"})
            continue
        if (graph["provenance"].get("family") != source["source_family"]
                or graph["provenance"].get("split_group") != source["split_group"]):
            failures.append({"design_id": design_id, "reason": "source family/split graph mismatch"})
            continue
        graph_ref = graph.get("source_reference", {})
        observed_row = observed_by_line.get(graph_ref.get("line"))
        if (observed_row is None or graph_ref.get("path") != str(observed_path.relative_to(ROOT))
                or canonical_sha(observed_row) != graph_ref.get("record_sha256")
                or observed_row.get("provenance", {}).get("design_id") != design_id):
            failures.append({"design_id": design_id, "reason": "source hierarchy graph lineage mismatch"})
            continue
        graph_area = (graph.get("measurement_labels") or {}).get("log_area", {})
        area_value = float(baseline["metrics"]["cell_area_library_units"]["value"])
        if (graph_area.get("measurement_id") != baseline["measurement_id"]
                or graph_area.get("measurement_record_sha256") != baseline_bytes_hash
                or float(graph_area.get("value", -1)) != area_value):
            failures.append({"design_id": design_id, "reason": "area label is not the exact source measurement"})
            continue

        sequential = bool(baseline.get("mapped_state_cell_types"))
        synthesis_path = ROOT / baseline["synthesis_receipt"]
        synthesis = json.loads(synthesis_path.read_text())
        mapped_verilog_sha = synthesis["output_sha256"]["mapped.v"]
        timing = None
        proof = None
        area_after_repair = area_value
        if sequential:
            timing_entry = timing_by_id.get(design_id)
            if not timing_entry or timing_entry.get("status") != "qualified":
                failures.append({"design_id": design_id, "reason": "sequential timing not qualified"})
                continue
            timing_record_path = ROOT / timing_entry["record"]
            timing = json.loads(timing_record_path.read_text())
            repair = timing.get("postmap_repair") or {}
            buffer_count = int((repair.get("buffer_count_total") or 0))
            area_after_repair = area_value + buffer_count * buf_area
            proof = seq_proofs.get(design_id)
            verification_scope = "bounded_source_to_mapped_sequential"
            timing_kind = "sequential_single_clock_prelayout"
            timing_value = float(timing["timing_metrics"]["estimated_min_period_ns"])
            if proof and (proof["mapped_verilog_sha256"] != mapped_verilog_sha
                          or proof["synthesis_receipt_sha256"] != baseline["synthesis_receipt_sha256"]):
                failures.append({"design_id": design_id, "reason": "sequential proof netlist/synthesis hash mismatch"})
                continue
        else:
            comb_entry = comb_proofs.get(design_id)
            if comb_entry is not None:
                unrestricted = comb_entry.get("unrestricted_equivalence", {})
                contract = comb_entry.get("valid_upstream_contract_equivalence", {})
                selected_proof = contract if contract.get("status") == "proven" else unrestricted
                proof_result = ROOT / selected_proof.get("result", selected_proof.get("receipt"))
                proof = {"status": "pass" if selected_proof.get("status") == "proven" else "fail",
                         "scope": selected_proof.get("scope"),
                         "method": "Yosys SAT equivalence between exact source RTL and mapped Nangate45 netlist",
                         "result": str(proof_result.relative_to(ROOT)),
                         "result_sha256": sha256(proof_result),
                         "mapped_verilog_sha256": (comb_entry.get("mapped_verilog_sha256")
                                                    or comb_entry.get("mapped_netlist_sha256")),
                         "synthesis_receipt_sha256": comb_entry.get("synthesis_receipt_sha256")}
                verification_scope = ("proven_under_upstream_input_contract" if contract.get("status") == "proven"
                                      else "proven_all_defined_primary_inputs" if unrestricted.get("status") == "proven"
                                      else "not_proven")
                if proof["mapped_verilog_sha256"] != mapped_verilog_sha:
                    failures.append({"design_id": design_id, "reason": "combinational proof netlist hash mismatch"})
                    continue
            else:
                verification_scope = "not_proven"
            timing_report_path = ROOT / baseline["metrics"]["critical_path_ns"]["source_report"]
            timing_receipt_path = timing_report_path.parent / "result.json"
            timing = json.loads(timing_receipt_path.read_text())
            timing_kind = "combinational_prelayout"
            timing_value = baseline["metrics"].get("critical_path_ns", {}).get("value")

        passed = bool(proof and proof.get("status") == "pass")
        ppa_ready = timing_value is not None
        split = graph["split"]
        source_manifest_design = source_manifest_designs.get(design_id)
        if source_manifest_design is None:
            failures.append({"design_id": design_id, "reason": "source manifest design missing"})
            continue

        row = {
            "schema_version": "monolith-verified-real-source-ppa-outcome-v1",
            "design_id": design_id,
            "source_family": source["source_family"],
            "parent_design": source["parent_design"],
            "split_group": source["split_group"],
            "split": split,
            "top_module": source["top_module"],
            "source_provenance_tier": "A_authentic_open_source_RTL_baseline",
            "license_spdx": source["license_spdx"],
            "repository": source["repository"],
            "source_commit": source["commit"],
            "source_manifest": str(SOURCE_MANIFEST.relative_to(ROOT)),
            "source_manifest_sha256": source_manifest_hash,
            "source_measurement_id": baseline["measurement_id"],
            "source_measurement_records": str(BASELINE_RECORDS.relative_to(ROOT)),
            "source_measurement_records_sha256": baseline_bytes_hash,
            "source_file_hashes": source["source_files"],
            "source_graph": {
                "corpus": str(GRAPH_CORPUS.relative_to(ROOT)),
                "corpus_sha256": graph_corpus_hash,
                "record_id": graph["record_id"],
                "source_observed_record": graph_ref["path"],
                "source_observed_line": graph_ref["line"],
                "source_observed_record_sha256": graph_ref["record_sha256"],
                "source_graph_scope": graph.get("measurement_scope"),
            },
            "graph_record_id": graph["record_id"],
            "synthesis": {
                "status": baseline.get("synthesis_status"),
                "receipt": baseline["synthesis_receipt"],
                "receipt_sha256": baseline["synthesis_receipt_sha256"],
                "mapped_verilog": synthesis["mapped_verilog"],
                "mapped_verilog_sha256": mapped_verilog_sha,
                "technology": "Nangate45 typical",
                "technology_library": str(LIBERTY.relative_to(ROOT)),
                "technology_library_sha256": sha256(LIBERTY),
                "mapping_flow": "Yosys Slang + synth -noabc + DFFLIBMAP + ABC",
            },
            "verification": {
                "status": "pass" if passed else "not_proven",
                "scope_class": verification_scope,
                "scope": proof.get("scope") if proof else None,
                "method": proof.get("method") if proof else None,
                "source_to_mapped_proof_receipt": proof.get("result") if proof else None,
                "source_to_mapped_proof_receipt_sha256": proof.get("result_sha256") if proof else None,
                "mapped_verilog_sha256": proof.get("mapped_verilog_sha256") if proof else None,
                "training_note": "Mapping fidelity only; does not prove the upstream RTL implements an external ISA/protocol/specification.",
            },
            "timing": {
                "qualification_status": "qualified" if sequential else ("measured" if ppa_ready else "unmeasured"),
                "measurement_kind": timing_kind,
                "receipt": (timing_entry["record"] if sequential else
                            str(timing_receipt_path.relative_to(ROOT)) if ppa_ready else None),
                "receipt_sha256": (timing_entry["record_sha256"] if sequential else
                                   sha256(timing_receipt_path) if ppa_ready else None),
                "timing_status": timing["timing_status"] if sequential else timing.get("measurement_status"),
                "metrics": (timing["timing_metrics"] if sequential else baseline["metrics"].get("critical_path_ns")),
                "postmap_repair": timing.get("postmap_repair") if sequential else None,
                "constraints": (timing.get("timing_constraints") if sequential else timing.get("constraints")),
                "physical_parasitics": False,
                "prelayout_only": True,
            },
            "ppa_outcome": {
                "area_library_units_before_postmap_cap_repair": area_value,
                "area_library_units_after_buffer_repair": area_after_repair,
                "added_BUF_X1_count": int((timing.get("postmap_repair") or {}).get("buffer_count_total", 0)) if sequential else 0,
                "buf_x1_area_library_units": buf_area,
                "timing_metric": timing_kind,
                "timing_metric_value": timing_value,
                "timing_metric_unit": "ns",
                "estimated_min_period_ns": timing_value if sequential else None,
                "combinational_critical_path_ns": None if sequential else timing_value,
                "power_watts": None,
                "energy_joules": None,
                "latency_cycles": None,
                "throughput": None,
            },
            "ranker_admission": ("sequential_prelayout" if sequential and passed else
                                 "combinational_prelayout" if (not sequential and passed and ppa_ready) else
                                 "not_admitted"),
            "architecture_alternative": False,
            "verified_architecture_edit": False,
            "performance_improvement_established": False,
        }
        output_rows.append(row)

    output_rows.sort(key=lambda row: row["design_id"])
    admitted_seq = [row for row in output_rows if row["ranker_admission"] == "sequential_prelayout"]
    admitted_comb = [row for row in output_rows if row["ranker_admission"] == "combinational_prelayout"]
    families = Counter(row["source_family"] for row in output_rows)
    admitted_families = Counter(row["source_family"] for row in admitted_seq)
    splits = Counter(row["split"] for row in admitted_seq)
    if len(admitted_families) < 2:
        raise ValueError(f"Verified real-source outcomes are not multi-family: {dict(admitted_families)}")
    if failures:
        raise ValueError(f"Source lineage/measurement integrity checks failed: {failures[:8]}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    jsonl_payload = "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in output_rows)
    immutable_write(OUTPUT / "records.jsonl", jsonl_payload)
    generated_tier = json.loads(GENERATED_TIER_D.read_text())
    summary = {
        "schema_version": "monolith-multi-family-verified-source-outcomes-v1",
        "dataset_id": "multi-family-verified-source-outcomes-v2",
        "status": "complete",
        "record_count": len(output_rows),
        "authentic_source_families": dict(sorted(families.items())),
        "source_to_mapped_verified_sequential_count": len(admitted_seq),
        "verified_sequential_by_family": dict(sorted(admitted_families.items())),
        "verified_sequential_by_split": dict(sorted(splits.items())),
        "combinational_source_to_mapped_verified_count": len(admitted_comb),
        "source_baseline_rows_not_admitted_to_ranker": sum(row["ranker_admission"] == "not_admitted" for row in output_rows),
        "primary_provenance_tier": "A_authentic_open_source_RTL_baselines",
        "source_measurement_records_sha256": baseline_bytes_hash,
        "source_manifest_sha256": source_manifest_hash,
        "graph_corpus_sha256": graph_corpus_hash,
        "timing_qualification_summary": str(TIMING_QUALIFICATION.relative_to(ROOT)),
        "timing_qualification_summary_sha256": sha256(TIMING_QUALIFICATION),
        "sequential_equivalence_attempts": proof_summaries,
        "combinational_equivalence_summary": str(COMBINATIONAL_PROOF.relative_to(ROOT)),
        "combinational_equivalence_summary_sha256": sha256(COMBINATIONAL_PROOF),
        "records_path": str((OUTPUT / "records.jsonl").relative_to(ROOT)),
        "records_sha256": sha256(OUTPUT / "records.jsonl"),
        "ranker_admission": {
            "sequential_prelayout": "admitted" if admitted_seq else "not_admitted",
            "sequential_record_count": len(admitted_seq),
            "sequential_families": dict(sorted(admitted_families.items())),
            "sequential_split_counts": dict(sorted(splits.items())),
            "combinational_prelayout": "separate_metric_scope",
            "reason": "Exact source-top graph, source files, synthesis/netlist, proof, and timing receipts are hash-linked. Timing rows remain grouped by combinational versus sequential measurement protocol.",
        },
        "separate_generated_tier": {
            "dataset": str(GENERATED_TIER_D.relative_to(ROOT)),
            "sha256": sha256(GENERATED_TIER_D),
            "record_count": generated_tier["candidate_count"],
            "provenance_tier": generated_tier["provenance_tier"],
            "admitted_to_real_source_ranker": False,
        },
        "interpretation": "The dataset provides real measured source-top outcome anchors across AES, Ibex, PicoRV32, and SERV. These are distinct source modules, not same-spec architecture alternatives. Sequential source-to-mapped verification is bounded to two cycles after async2sync; combinational proofs are either all-input or explicitly contract-scoped.",
        "training_eligible": len(admitted_seq) >= 8,
        "search_policy_training_eligible": False,
        "architecture_alternative_count": 0,
        "limitations": [
            "No correctness-preserving architecture edit outcome is included in the authentic source tier; all records are source-top baselines.",
            "Sequential source-to-mapped SAT proofs are bounded to two cycles after async2sync and do not prove arbitrary reset pulses, full protocol correctness, or ISA behavior.",
            "The source-to-mapped proof establishes mapping fidelity to the exact source build, not correctness against the upstream architectural specification.",
            "Nangate45 results are pre-layout estimates with wireload, no placement, routing, extracted parasitics, power, or silicon data.",
            "Generated N=2 outcomes are retained as a separate Tier-D dataset and are not mixed into the authentic source ranker.",
        ],
        "reproduction_command": "python3 runs/monolith-architecture-intelligence-v1/training/build_multi_family_verified_source_outcomes.py",
    }
    immutable_write(OUTPUT / "summary.json", json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: summary[key] for key in ("status", "record_count", "authentic_source_families",
                                                    "source_to_mapped_verified_sequential_count",
                                                    "verified_sequential_by_family", "training_eligible",
                                                    "architecture_alternative_count")}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
