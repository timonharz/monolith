#!/usr/bin/env python3
"""Qualify a same-spec, authentic Secworks AES S-box area/delay tradeoff."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from run_source_proof import ROOT, RUN, check_sources, ref, save, sbox
from run_strict_timing import CONSTRAINTS, LIBERTY


OUT = RUN / "qualification-v1"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def checked(path: Path, field: str, expected: str) -> dict:
    value = load(path)
    if value[field] != expected:
        raise ValueError(f"Qualification prerequisite failed: {path} {field}={value[field]}")
    return value


def verify_reference(reference: dict) -> Path:
    path = (ROOT / reference["path"]).resolve()
    path.relative_to(ROOT)
    if hashlib.sha256(path.read_bytes()).hexdigest() != reference["sha256"]:
        raise ValueError(f"Changed artifact {path}")
    return path


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite AES comparison: {OUT}")
    pins = check_sources()
    if pins != load(RUN / "source-proof-v1/source-pins.json"):
        raise ValueError("Pinned upstream source manifest changed")
    proof_campaign = checked(RUN / "source-proof-v1/result.json", "status", "pass")
    if set(proof_campaign["results"].values()) != {"pass"} or len(proof_campaign["results"]) != 3:
        raise ValueError("Exact symbolic AES source proofs incomplete")
    for proof_ref in proof_campaign["proofs"]:
        proof = load(verify_reference(proof_ref))
        if proof["status"] != "pass" or proof["returncode"] != 0:
            raise ValueError("AES source proof failed")
    table_path = RUN / "source-proof-v1/oracle-table.hex"
    if table_path.read_text() != "".join(f"{sbox(i):02x}\n" for i in range(256)):
        raise ValueError("Independent AES GF oracle table changed")
    simulation_path = RUN / "mapped-sim-v1/result.json"
    simulation = checked(simulation_path, "status", "pass")
    if simulation["metrics"] != {"patterns": "256", "lane_values": "256", "source_rom": "pass",
                                  "source_cmt": "pass", "mapped_rom": "pass", "mapped_cmt": "pass",
                                  "errors": "0"}:
        raise ValueError("Source and final-map independent oracle coverage changed")
    contract = {"id": "aes-forward-sbox-four-parallel-bytes-v1",
                "description": "Apply the AES forward substitution byte independently to each of four bytes of one 32-bit input word.",
                "operand_domain": "All 2^32 input words; one combinational evaluation per word",
                "independent_oracle": "GF(2^8) multiplicative inverse under x^8+x^4+x^3+x+1, followed by the AES affine transform and constant 0x63",
                "input_width_bits": 32, "output_width_bits": 32,
                "sequential_state": False, "clock": None,
                "latency_cycles": None, "sustained_throughput": None}
    contract_sha = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    candidates = {}
    for name in ("rom", "cmt"):
        base = RUN / "candidates" / name
        source = pins["candidates"][name]
        graph_run_path = base / "elaboration/result.json"
        graph_run = checked(graph_run_path, "status", "complete")
        graph_path = base / "elaboration/hierarchy.json"
        graph = load(graph_path)
        if set(graph["modules"]) != {"aes_sbox"} or not graph["modules"]["aes_sbox"].get("cells"):
            raise ValueError(f"Missing original hierarchical graph: {name}")
        synth_path = base / "synthesis/result.json"
        synthesis = checked(synth_path, "status", "complete")
        if synthesis["metrics"]["ff_count"] != 0 or synthesis["metrics"]["latch_cell_count"] != 0 or \
           synthesis["unmapped_cell_types"]:
            raise ValueError(f"Sequential or unmapped cells in S-box: {name}")
        map_path = base / "synthesis/mapped.v"
        map_proof_path = base / "source-to-final-map-v1/result.json"
        map_proof = checked(map_proof_path, "status", "pass")
        if map_proof["original_source"] != source["rtl"] or map_proof["mapped_netlist"] != ref(map_path):
            raise ValueError(f"Mapped proof used another source or map: {name}")
        timing_path = base / "strict-timing-original-v1/result.json"
        timing = checked(timing_path, "measurement_status", "measured")
        if timing["netlist"] != ref(map_path) or timing["constraints"] != CONSTRAINTS or \
           timing["liberty"] != ref(LIBERTY) or \
           any(value != 0 for value in timing["electrical_violations"].values()) or \
           timing["timing_data"]["sequential_cells"] != "0" or \
           timing["timing_data"]["input_ports"] != "32" or \
           timing["timing_data"]["output_ports"] != "32":
            raise ValueError(f"Strict timing qualification failed: {name}")
        delay = timing["critical_path_ns"]
        if not isinstance(delay, (int, float)) or not math.isfinite(delay) or delay <= 0:
            raise ValueError(f"Invalid measured propagation delay: {name}")
        original = verify_reference(source["rtl"])
        if original.name != "aes_sbox.v":
            raise ValueError("Source file changed")
        source_proof_path = RUN / "source-proof-v1" / f"{name}-to-oracle" / "result.json"
        checked(source_proof_path, "status", "pass")
        candidate_manifest_path = OUT / f"source-manifest-{name}.json"
        manifest = {"schema_version": "monolith-secworks-aes-sbox-candidate-source-v1",
                    "candidate": name, "repository": pins["repository"],
                    "source_family": "secworks_aes", "source_commit": source["commit"],
                    "license_spdx": pins["license_spdx"], "top": "aes_sbox",
                    "source_files": [source["rtl"]], "license": source["license"],
                    "parameters": {}, "defines": [], "source_modified": False,
                    "upstream_url": source["upstream_url"]}
        OUT.mkdir(exist_ok=True)
        save(candidate_manifest_path, manifest)
        candidates[name] = {
            "candidate_id": f"secworks_aes__sbox32_{name}",
            "architecture_name": "four-lane ROM lookup S-box" if name == "rom" else
                                 "four-lane CMT minimized-logic S-box",
            "source_family": "secworks_aes", "source_commit": source["commit"],
            "repository": pins["repository"], "license_spdx": pins["license_spdx"],
            "source_manifest": ref(candidate_manifest_path),
            "rtl_source_hashes": [source["rtl"]],
            "architecture_fingerprint": ref(graph_path)["sha256"],
            "graph_reference": ref(graph_path), "elaboration": ref(graph_run_path),
            "source_to_spec": ref(source_proof_path),
            "source_to_mapped": ref(map_proof_path),
            "synthesis": ref(synth_path), "mapped_netlist": ref(map_path),
            "timing_receipt": ref(timing_path), "mapped_oracle": ref(simulation_path),
            "cell_area_library_units": synthesis["metrics"]["cell_area_library_units"],
            "mapped_cell_count": synthesis["metrics"]["cell_count"],
            "critical_path_ns": delay,
            "latency_cycles": None, "throughput_operations_per_second": None,
            "power_watts": None, "electrical_violations": timing["electrical_violations"],
            "evaluation_runtime_seconds": sum(float(item.get("elapsed_seconds", 0)) for item in
                (graph_run, synthesis, map_proof, timing, load(source_proof_path)))
                + simulation["elapsed_seconds"] / 2,
        }
    if candidates["cmt"]["cell_area_library_units"] >= candidates["rom"]["cell_area_library_units"] or \
       candidates["cmt"]["critical_path_ns"] <= candidates["rom"]["critical_path_ns"]:
        raise ValueError("Expected area/delay tradeoff changed; audit both outcomes")
    result = {"schema_version": "monolith-secworks-aes-sbox-authentic-comparison-v1",
              "status": "qualified_authentic_combinational_area_delay_only",
              "provenance_tier": "A_authentic_open_source_same_spec_architecture_pair",
              "pair_id": "secworks_aes__rom_vs_cmt_sbox32",
              "metric_cohort": "combinational_area_propagation_delay_only",
              "functional_contract": {"definition": contract, "sha256": contract_sha},
              "source_pins": ref(RUN / "source-proof-v1/source-pins.json"),
              "independent_oracle": ref(table_path),
              "library": ref(LIBERTY), "common_timing_constraints": CONSTRAINTS,
              "source_proof_campaign": ref(RUN / "source-proof-v1/result.json"),
              "mapped_oracle": ref(simulation_path),
              "candidates": candidates,
              "objective_preferences": {"cell_area_library_units": candidates["cmt"]["candidate_id"],
                                        "critical_path_ns": candidates["rom"]["candidate_id"]},
              "pareto_front_area_delay": [candidates["rom"]["candidate_id"],
                                          candidates["cmt"]["candidate_id"]],
              "relative_tradeoffs": {
                  "cmt_area_reduction_fraction_vs_rom": 1 - candidates["cmt"]["cell_area_library_units"] /
                    candidates["rom"]["cell_area_library_units"],
                  "cmt_delay_ratio_vs_rom": candidates["cmt"]["critical_path_ns"] /
                    candidates["rom"]["critical_path_ns"]},
              "claim_limits": "Unmodified, pinned Secworks AES master ROM and CMT-branch logic S-box modules implement identical arbitrary-input four-byte forward substitution. Exact source-to-independent-oracle, source-to-source and source-to-final-map combinational SAT passed; finite source/mapped simulation covers all 256 values on every lane. Nangate45 area and electrical-clean input-to-output delay are pre-layout estimates. No clocked workload, latency, throughput, full AES-core, power, side-channel or silicon claim.",
              "reproduction_commands": [
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/secworks-aes-sbox-pair-v1/run_source_proof.py",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/secworks-aes-sbox-pair-v1/run_hardware.py {rom|cmt} graph",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/secworks-aes-sbox-pair-v1/run_hardware.py {rom|cmt} synthesis",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/secworks-aes-sbox-pair-v1/run_mapped_proof.py {rom|cmt}",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/secworks-aes-sbox-pair-v1/run_strict_timing.py {rom|cmt}",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/secworks-aes-sbox-pair-v1/run_mapped_sim.py",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/secworks-aes-sbox-pair-v1/build_qualification.py"]}
    save(OUT / "result.json", result)
    print(json.dumps({"status": result["status"], "area": {n: v["cell_area_library_units"] for n, v in candidates.items()},
                      "delay": {n: v["critical_path_ns"] for n, v in candidates.items()}}, sort_keys=True))


if __name__ == "__main__":
    main()
