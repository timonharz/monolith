#!/usr/bin/env python3
"""Freeze an independently verified source-outcome row for NVDLA CMAC.

This additive record joins the exact nv_small generated RTL to the existing
architecture graph, finite source simulation, Nangate45 synthesis, sequential
STA, and bounded source-to-mapped proof. It intentionally stays outside the
four-family ranker dataset: it is one source baseline, not an architecture
alternative or a full NVDLA workload result.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
OUT = TRACK / "source-expansion/nvdla-cmac-source-outcomes-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def workspace(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def read(path: Path):
    return json.loads(path.read_text())


def canonical_record_sha(row: dict) -> str:
    payload = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    if (OUT / "record.json").exists() or (OUT / "summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite frozen source-outcome snapshot: {OUT}")

    source = ROOT / "runs/monolith-corpus-scaling/sources/nvdla/rebuild/NV_NVDLA_CMAC_CORE_mac.v"
    generator = ROOT / "runs/monolith-corpus-scaling/sources/nvdla/rebuild/verification.json"
    manifest = ROOT / "runs/monolith-corpus-scaling/sources/nvdla/manifest-row.json"
    simulation = ROOT / "runs/monolith-corpus-scaling/source-tests/nvdla/result.json"
    synthesis_path = OUT / "synthesis/result.json"
    timing_path = OUT / "timing/result.json"
    timing_check_path = OUT / "timing/verification/result.json"
    proof_path = OUT / "source-to-mapped-proof/attempt-v2/result.json"
    graph_path = TRACK / "dataset/source-architecture/graphs.jsonl"
    graph_manifest_path = TRACK / "dataset/source-architecture/manifest.json"
    architecture_path = ROOT / "runs/monolith-v0.3/corpus/architectures.jsonl"
    hierarchy_path = ROOT / "runs/monolith-v0.3/sources/elaboration/nvdla_cmac__NV_NVDLA_CMAC_CORE_mac/hierarchy.json"
    liberty_path = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"

    required = [source, generator, manifest, simulation, synthesis_path, timing_path,
                timing_check_path, proof_path, graph_path, graph_manifest_path,
                architecture_path, hierarchy_path, liberty_path]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required evidence: " + ", ".join(missing))

    manifest_row = read(manifest)
    generator_receipt = read(generator)
    simulation_receipt = read(simulation)
    synthesis = read(synthesis_path)
    timing = read(timing_path)
    timing_check = read(timing_check_path)
    proof = read(proof_path)
    graph_manifest = read(graph_manifest_path)

    source_sha = sha(source)
    if not (generator_receipt.get("status") == "passed"
            and generator_receipt.get("actual_rtl_sha256") == source_sha
            and manifest_row.get("elaborated_rtl_sha256") == source_sha
            and simulation_receipt.get("status") == "passed"
            and simulation_receipt.get("identity", {}).get("rtl_sha256") == source_sha):
        raise ValueError("Source generation or finite source-simulation hash linkage failed")

    mapped = Path(synthesis["mapped_verilog"])
    if not mapped.is_absolute():
        mapped = ROOT / mapped
    mapped_sha = sha(mapped)
    if (synthesis.get("status") != "complete"
            or synthesis.get("output_sha256", {}).get("mapped.v") != mapped_sha
            or synthesis.get("specification", {}).get("source", {}).get("dependency_sha256", {}).get(str(source)) != source_sha):
        raise ValueError("Synthesis receipt does not match the exact generated RTL/netlist")

    timing_data = timing_check.get("timing_data", {})
    timing_constraints = timing_check.get("specification", {}).get("constraints", {})
    if (timing.get("measurement_status") != "measured"
            or timing_check.get("status") != "complete"
            or timing_check.get("specification", {}).get("mapped_verilog_sha256") != mapped_sha
            or timing_data.get("status") != "characterized"
            or timing_data.get("max_capacitance_violation_count") != 0
            or timing_data.get("max_fanout_violation_count") != 0
            or timing_data.get("max_slew_violation_count") != 0
            or timing_data.get("clock_check_violations") is not False
            or timing_constraints.get("clock_period_ns") != timing["metrics"]["operating_period_ns"]):
        raise ValueError("OpenSTA operating-period electrical/clock checks failed")

    if (proof.get("status") != "pass"
            or proof.get("source_sha256") != source_sha
            or proof.get("mapped_verilog_sha256") != mapped_sha):
        raise ValueError("Exact source-to-mapped bounded proof did not pass")

    graph_rows = [json.loads(line) for line in graph_path.read_text().splitlines() if line.strip()]
    graph_matches = [row for row in graph_rows
                     if row.get("provenance", {}).get("design_id") == "nvdla_cmac__NV_NVDLA_CMAC_CORE_mac"]
    if len(graph_matches) != 1:
        raise ValueError(f"Expected one exact NVDLA CMAC graph row, found {len(graph_matches)}")
    graph = graph_matches[0]
    graph_id = graph["record_id"]
    if (sha(graph_path) != graph_manifest.get("corpus_sha256")
            or graph.get("provenance", {}).get("license_spdx") != manifest_row.get("license")
            or graph.get("source_reference", {}).get("record_sha256") is None):
        raise ValueError("NVDLA graph corpus/source manifest linkage failed")
    source_ref = graph["source_reference"]
    source_lines = architecture_path.read_text().splitlines()
    line_no = source_ref.get("line")
    if not isinstance(line_no, int) or line_no < 1 or line_no > len(source_lines):
        raise ValueError("Graph source architecture row reference is out of range")
    architecture_row = json.loads(source_lines[line_no - 1])
    if canonical_record_sha(architecture_row) != source_ref["record_sha256"]:
        raise ValueError("Graph source architecture row canonical hash did not match")
    if (architecture_row.get("provenance", {}).get("source_commit") != manifest_row.get("commit")
            or architecture_row.get("provenance", {}).get("license_spdx") != manifest_row.get("license")):
        raise ValueError("Graph source architecture row disagrees with the upstream source manifest")
    hierarchy_sha = sha(hierarchy_path)
    if (architecture_row.get("provenance", {}).get("hierarchical_json_sha256") != hierarchy_sha):
        raise ValueError("Graph source hierarchy does not match the pinned NVDLA hierarchy")
    hierarchy = read(hierarchy_path)
    rtl_location = hierarchy["modules"]["NV_NVDLA_CMAC_CORE_mac"]["attributes"]["src"].split(":", 1)[0]
    graph_source = (hierarchy_path.parent / rtl_location).resolve()
    if sha(graph_source) != source_sha:
        raise ValueError("NVDLA graph's elaborated source bytes differ from measured RTL")

    source_record = {
        "schema_version": "monolith-authentic-source-outcome-v1",
        "record_id": "nvdla_cmac__NV_NVDLA_CMAC_CORE_mac",
        "provenance_tier": "A_authentic_open_source_RTL_baseline_additive",
        "source": {
            "family": "nvdla_cmac",
            "design_id": "nvdla_cmac__NV_NVDLA_CMAC_CORE_mac",
            "top": "NV_NVDLA_CMAC_CORE_mac",
            "repository": manifest_row["repository"],
            "commit": manifest_row["commit"],
            "license": manifest_row["license"],
            "configuration": "nv_small, USE_DESIGNWARE=0",
            "source_path": workspace(source),
            "source_sha256": source_sha,
            "source_manifest_path": workspace(manifest),
            "source_manifest_sha256": sha(manifest),
            "generator_receipt_path": workspace(generator),
            "generator_receipt_sha256": sha(generator),
            "elaboration_hierarchy_path": workspace(hierarchy_path),
            "elaboration_hierarchy_sha256": hierarchy_sha,
        },
        "architecture_graph": {
            "corpus_path": workspace(graph_path),
            "corpus_sha256": sha(graph_path),
            "record_id": graph_id,
            "source_architecture_line": line_no,
            "source_architecture_record_canonical_sha256": source_ref["record_sha256"],
            "exact_source_bytes_verified": True,
        },
        "ppa_outcome": {
            "technology": "Nangate45 typical; generic research library",
            "timing_protocol": timing.get("protocol"),
            "mapped_cell_area_library_units": synthesis["metrics"]["cell_area_library_units"],
            "mapped_cell_count": synthesis["metrics"]["cell_count"],
            "estimated_min_period_ns": timing["metrics"]["estimated_min_period_ns"],
            "operating_period_ns": timing["metrics"]["operating_period_ns"],
            "estimated_frequency_hz": timing["metrics"]["estimated_frequency_hz"],
            "timing_status": timing["measurement_status"],
            "electrical_violations_at_operating_period": {
                "max_capacitance": int(timing_data["max_capacitance_violation_count"]),
                "max_fanout": int(timing_data["max_fanout_violation_count"]),
                "max_slew": int(timing_data["max_slew_violation_count"]),
                "clock_check": bool(timing_data["clock_check_violations"]),
            },
            "latency": None,
            "throughput": None,
            "power": None,
            "physical_parasitics": False,
        },
        "verification": {
            "source_simulation": {
                "path": workspace(simulation),
                "sha256": sha(simulation),
                "status": simulation_receipt["status"],
                "scope": simulation_receipt["scope"],
                "checked_matrices": simulation_receipt["checked_matrices"],
                "checked_outputs": simulation_receipt["checked_outputs"],
                "active_lanes": 4,
                "latency_edge_difference": simulation_receipt["output_edge_minus_accept_edge"],
            },
            "source_to_mapped_bounded_equivalence": {
                "path": workspace(proof_path),
                "sha256": sha(proof_path),
                "status": proof["status"],
                "method": proof["proof_method"],
                "scope": proof["proof_scope"],
            },
        },
        "receipts": {
            "synthesis": {"path": workspace(synthesis_path), "sha256": sha(synthesis_path),
                          "mapped_netlist_sha256": mapped_sha},
            "timing": {"path": workspace(timing_path), "sha256": sha(timing_path),
                       "operating_point_check_path": workspace(timing_check_path),
                       "operating_point_check_sha256": sha(timing_check_path)},
        },
        "dataset_admission": {
            "eligible_for_real_source_baseline_catalog": True,
            "eligible_for_same_spec_architecture_ranking": False,
            "reason": "One measured source baseline, no verified same-spec architectural alternative; finite arithmetic simulation exercises four of eight source lanes.",
        },
        "limitations": [
            "This is a leaf CMAC source top, not full NVDLA integration or a full accelerator workload.",
            "Finite simulation checks four active signed INT8 lanes; it is not formal verification against the upstream NVDLA specification.",
            "The source-to-mapped SAT result is a two-cycle mapping-fidelity proof after async2sync with zero initial state.",
            "Area and timing are pre-layout Nangate45 estimates without placement, routing, extracted parasitics, power, or silicon measurements.",
        ],
    }
    summary = {
        "schema_version": "monolith-authentic-source-outcomes-summary-v1",
        "dataset_id": "nvdla-cmac-source-outcomes-v1",
        "status": "complete",
        "record_count": 1,
        "records": "runs/monolith-architecture-intelligence-v1/source-expansion/nvdla-cmac-source-outcomes-v1/record.json",
        "record_sha256": hashlib.sha256((json.dumps(source_record, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest(),
        "family_count": 1,
        "source_families": {"nvdla_cmac": 1},
        "timing_qualified_count": 1,
        "source_to_mapped_bounded_proof_count": 1,
        "architecture_graph_linked_count": 1,
        "ranker_admission_count": 0,
        "limitations": [
            "Single-family source-baseline addition; not a same-spec ranking dataset.",
            "Not merged into multi-family-verified-source-outcomes-v2 so its frozen population and split policy remain unchanged.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    record_path = OUT / "record.json"
    summary_path = OUT / "summary.json"
    record_path.write_text(json.dumps(source_record, sort_keys=True, indent=2, allow_nan=False) + "\n")
    summary_path.write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
