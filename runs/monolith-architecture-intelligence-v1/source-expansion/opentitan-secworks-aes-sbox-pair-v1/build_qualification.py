#!/usr/bin/env python3
"""Qualify the authentic OpenTitan AES components under one explicit adapter."""

from __future__ import annotations

import json
from pathlib import Path

from run_source_proof import (COMMIT, ORACLE_TABLE, ROOT, RUN, SBOX_FILES, TOPS,
                              UPSTREAM, check_sources, ref, save, source_files)


OUT = RUN / "qualification-v1"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
SECWORKS = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/secworks-aes-sbox-pair-v1/qualification-v1/result.json"


def load_status(path: Path, expected: str) -> dict:
    data = json.loads(path.read_text())
    if data["status"] != expected:
        raise ValueError(f"Required {expected} result absent: {path}")
    return data


def candidate(name: str, pins: dict, secworks: dict) -> dict:
    base = RUN / "candidates" / name
    source_proof_path = RUN / "source-proof-v1" / name / "result.json"
    graph_path = base / "elaboration/result.json"
    synthesis_path = base / "synthesis/result.json"
    mapped_proof_path = base / "source-to-final-map-v1/result.json"
    timing_path = base / "strict-timing-original-v1/result.json"
    source_proof = load_status(source_proof_path, "pass")
    graph = load_status(graph_path, "complete")
    synthesis = load_status(synthesis_path, "complete")
    mapped_proof = load_status(mapped_proof_path, "pass")
    timing = load_status(timing_path, "measured")
    source_refs = [ref(path) for path in source_files(name)]
    if source_proof["source_files"] != source_refs or mapped_proof["original_source_files"] != source_refs:
        raise ValueError("Source proof references differ from the current pinned source bytes")
    map_ref = ref(base / "synthesis/mapped.v")
    if (mapped_proof["mapped_netlist"] != map_ref or timing["netlist"] != map_ref or
            timing["liberty"] != ref(LIBERTY)):
        raise ValueError("Mapped proof or strict timing does not cover the exact synthesized map/library")
    if (timing["constraints"] != secworks["common_timing_constraints"] or
            any(value != 0 for value in timing["electrical_violations"].values())):
        raise ValueError("Timing constraints differ from Secworks or electrical closure failed")
    metrics = synthesis["metrics"]
    if (synthesis["unmapped_cell_types"] or metrics["flip_flop_cell_count"] != 0 or
            metrics["latch_cell_count"] != 0 or metrics["cell_area_library_units"] <= 0 or
            timing["critical_path_ns"] <= 0):
        raise ValueError("Unmapped, sequential, or invalid combinational PPA")
    hierarchy_path = base / "elaboration/hierarchy.json"
    hierarchy = json.loads(hierarchy_path.read_text())
    if (TOPS[name] not in hierarchy["modules"] or
            len(hierarchy["modules"][TOPS[name]].get("cells", {})) != 4):
        raise ValueError("Original four-lane structural hierarchy missing")
    return {
        "candidate_id": f"opentitan_aes__sbox32_{name}_adapter",
        "architecture_name": f"four-lane OpenTitan {name.upper() if name == 'lut' else 'Canright'} AES S-box adapter",
        "source_family": "opentitan_aes",
        "repository": pins["repository"],
        "source_commit": COMMIT,
        "license_spdx": pins["license_spdx"],
        "original_module": ref(UPSTREAM / SBOX_FILES[name]),
        "rtl_source_hashes": source_refs,
        "adapter": pins["adapter"],
        "source_manifest": ref(RUN / "source-proof-v1/source-pins.json"),
        "source_to_spec": ref(source_proof_path),
        "elaboration": ref(graph_path),
        "graph_reference": ref(hierarchy_path),
        "architecture_fingerprint": ref(hierarchy_path)["sha256"],
        "synthesis": ref(synthesis_path),
        "mapped_netlist": map_ref,
        "source_to_mapped": ref(mapped_proof_path),
        "timing_receipt": ref(timing_path),
        "cell_area_library_units": metrics["cell_area_library_units"],
        "mapped_cell_count": metrics["cell_count"],
        "critical_path_ns": timing["critical_path_ns"],
        "electrical_violations": timing["electrical_violations"],
        "latency_cycles": None,
        "throughput_operations_per_second": None,
        "power_watts": None,
        "evaluation_runtime_seconds": sum(float(item.get("elapsed_seconds", 0))
                                          for item in (source_proof, graph, synthesis,
                                                       mapped_proof, timing)),
    }


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite qualification: {OUT}")
    pins = check_sources()
    campaign = load_status(RUN / "source-proof-v1/result.json", "pass")
    if campaign["source_pins"] != ref(RUN / "source-proof-v1/source-pins.json"):
        raise ValueError("Source campaign pin reference changed")
    secworks = load_status(SECWORKS, "qualified_authentic_combinational_area_delay_only")
    candidates = {name: candidate(name, pins, secworks) for name in SBOX_FILES}
    canright, lut = candidates["canright"], candidates["lut"]
    if (canright["cell_area_library_units"] >= lut["cell_area_library_units"] or
            canright["critical_path_ns"] <= lut["critical_path_ns"]):
        raise ValueError("Measured PPA ordering differs from the intended tradeoff")
    contract = secworks["functional_contract"]
    if contract["definition"]["id"] != "aes-forward-sbox-four-parallel-bytes-v1":
        raise ValueError("Cross-project functional contract changed")
    OUT.mkdir()
    save(OUT / "result.json", {
        "schema_version": "monolith-opentitan-aes-sbox-adapted-comparison-v1",
        "status": "qualified_authentic_components_with_identical_research_adapter",
        "provenance_tier": "B_authentic_upstream_components_with_identical_four_lane_adapter",
        "pair_id": "opentitan_aes__canright_vs_lut_sbox32_adapter",
        "metric_cohort": "combinational_area_propagation_delay_only",
        "functional_contract": contract,
        "independent_oracle": ref(ORACLE_TABLE),
        "source_pins": ref(RUN / "source-proof-v1/source-pins.json"),
        "source_proof_campaign": ref(RUN / "source-proof-v1/result.json"),
        "source_family_count": 1,
        "common_timing_constraints": secworks["common_timing_constraints"],
        "library": ref(LIBERTY),
        "candidates": candidates,
        "objective_preferences": {
            "cell_area_library_units": canright["candidate_id"],
            "critical_path_ns": lut["candidate_id"],
        },
        "pareto_front_area_delay": [canright["candidate_id"], lut["candidate_id"]],
        "relative_tradeoffs": {
            "canright_area_reduction_fraction_vs_lut":
                1 - canright["cell_area_library_units"] / lut["cell_area_library_units"],
            "canright_delay_ratio_vs_lut":
                canright["critical_path_ns"] / lut["critical_path_ns"],
        },
        "claim_limits": "Unmodified, pinned OpenTitan 8-bit Canright and LUT source modules are each replicated four times by an explicit research-only forward-operation adapter. Exact arbitrary-input source-to-independent-oracle and source-to-final-map combinational SAT passed. Nangate45 area and electrical-clean input-to-output delay are pre-layout estimates for this adapter only. No full OpenTitan AES core, masked S-box, clocked latency/throughput, power, side-channel or silicon claim.",
        "reproduction_commands": [
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/opentitan-secworks-aes-sbox-pair-v1/run_source_proof.py",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/opentitan-secworks-aes-sbox-pair-v1/run_hardware.py {canright|lut} graph",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/opentitan-secworks-aes-sbox-pair-v1/run_hardware.py {canright|lut} synthesis",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/opentitan-secworks-aes-sbox-pair-v1/run_mapped_proof.py {canright|lut}",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/opentitan-secworks-aes-sbox-pair-v1/run_strict_timing.py {canright|lut}",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/opentitan-secworks-aes-sbox-pair-v1/build_qualification.py",
        ],
    })
    print(json.dumps({"status": "qualified", "canright_area": canright["cell_area_library_units"],
                      "canright_delay_ns": canright["critical_path_ns"],
                      "lut_area": lut["cell_area_library_units"],
                      "lut_delay_ns": lut["critical_path_ns"]}, sort_keys=True))


if __name__ == "__main__":
    main()
