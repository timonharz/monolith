#!/usr/bin/env python3
"""Issue a permanent same-spec PULP versus Ibex popcount comparison receipt."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
OUT = RUN / "qualification-v1"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
PIN = RUN / "source-manifest.json"
SOURCES = {
    "pulp": {"top": "pulp_popcount32_top", "family": "pulp_common_cells_in_cva6",
             "repository": "https://github.com/openhwfoundation/cva6", "license": "SHL-0.51",
             "files": [ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/upstream/cva6-v5.3.0/vendor/pulp-platform/common_cells/src/popcount.sv",
                       RUN / "pulp_wrapper.sv"], "parameters": {"INPUT_WIDTH": 32}, "defines": ["SYNTHESIS=1"],
             "name": "PULP balanced recursive-adder-tree popcount"},
    "ibex": {"top": "ibex_popcount32_top", "family": "ibex",
             "repository": "https://github.com/lowRISC/ibex", "license": "Apache-2.0",
             "files": [ROOT / "runs/monolith-real-1/sources/ibex/rtl/ibex_pkg.sv",
                       ROOT / "runs/monolith-real-1/sources/ibex/rtl/ibex_cheriot_pkg.sv",
                       ROOT / "runs/monolith-real-1/sources/ibex/rtl/ibex_alu.sv",
                       RUN / "ibex_wrapper.sv"],
             "parameters": {"RV32B": "RV32BFull"}, "defines": ["SYNTHESIS=1"],
             "name": "Ibex CPOP Brent-Kung-style ALU bit counter"},
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def save(path: Path, value: dict) -> None:
    body = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != body:
        raise FileExistsError(f"Refusing to overwrite changed qualification: {path}")
    if not path.exists():
        path.write_text(body)


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def buffer_area() -> float:
    text = LIBERTY.read_text()
    cell = re.search(r"cell\s*\(\s*BUF_X1\s*\)\s*\{(.*?)(?=\n\s*cell\s*\(|\Z)", text, re.S)
    if cell is None:
        raise ValueError("BUF_X1 is missing from Nangate45 Liberty")
    area = re.search(r"\barea\s*:\s*([0-9.]+)\s*;", cell.group(1))
    if area is None:
        raise ValueError("BUF_X1 area missing")
    return float(area.group(1))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    pin = load(PIN)
    formal_path = RUN / "formal-pair-v1/result.json"
    source_path = RUN / "source-sim-v1/result.json"
    mapped_path = RUN / "mapped-sim-v1/result.json"
    formal, source, mapped = map(load, (formal_path, source_path, mapped_path))
    if formal["status"] != "pass" or source["status"] != "pass":
        raise ValueError("Source proof/simulation did not pass")
    if mapped["status"] != "pass" or source["metrics"] != mapped["metrics"]:
        raise ValueError("Final mapped simulation does not match source workload")
    if "SUCCESS" not in (RUN / "formal-pair-v1/yosys.log").read_text():
        raise ValueError("Source SAT proof success marker missing")
    shells = []
    for spec in SOURCES.values():
        wrapper = spec["files"][-1].read_text()
        match = re.search(r"    always_ff @\(posedge clk or negedge reset_n\) begin[\s\S]*?    end\nendmodule", wrapper)
        if match is None:
            raise ValueError("Registered protocol shell missing")
        shells.append(match.group().replace("result_o <= count;", "result_o <= COMPUTE_RESULT;"))
    if shells[0] != shells[1]:
        raise ValueError("Candidate transaction shells differ")
    shell_sha = hashlib.sha256(shells[0].encode()).hexdigest()
    contract = {"contract_id": "u32-popcount-one-stage-valid-v1",
                "description": "For every valid sampled 32-bit request, report its exact Hamming weight (0..32) at the next registered response; any input is legal.",
                "clock": "one rising-edge clock", "reset": "asynchronous active-low reset clears valid and result",
                "input": "bits_i[31:0]", "output": "result_o[5:0]",
                "protocol": "Every req_valid_i high edge is accepted; no backpressure; response-valid mirrors sampled request-valid after the edge; result holds when no request is sampled.",
                "latency_cycles": 1, "initiation_interval_cycles": 1,
                "protocol_shell_sha256": shell_sha}
    contract["sha256"] = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    save(OUT / "functional-contract.json", contract)
    candidates = {}
    policy = None
    area_buffer = buffer_area()
    for name, spec in SOURCES.items():
        base = RUN / "candidates" / name
        synth_path = base / "synthesis/result.json"
        graph_path = base / "elaboration/hierarchy.json"
        timing_path = base / "timing-repaired-v1/result.json"
        original_timing_path = base / "timing/result.json"
        repair_path = base / "repair-v1/repair.json"
        mapped_proof_path = base / "mapped-repair-equivalence-v1/result.json"
        source_proof_path = base / "source-to-final-map-v1/result.json"
        final_map_path = base / "repair-v1/mapped-hold-repaired.v"
        synthesis, timing, original_timing = map(load, (synth_path, timing_path, original_timing_path))
        repair, mapped_proof, source_proof = map(load, (repair_path, mapped_proof_path, source_proof_path))
        if synthesis["status"] != "complete" or timing["measurement_status"] != "measured":
            raise ValueError(f"Hardware mapping or timing failed for {name}")
        if original_timing["measurement_status"] != "timing_violations" or not original_timing["metrics"]["verified_hold_slack_ns"] < 0:
            raise ValueError(f"Historical hold failure not preserved for {name}")
        if repair["new_cells"] != ["BUF_X1", "BUF_X1"] or repair["timing_constraints_modified"]:
            raise ValueError(f"Unexpected hold repair for {name}")
        if mapped_proof["status"] != "pass" or source_proof["status"] != "pass" or source_proof["sequence_depth"] != 2:
            raise ValueError(f"Bounded map proof failed for {name}")
        if source_proof["repaired_sha256"] != sha(final_map_path) or mapped_proof["repaired_sha256"] != sha(final_map_path):
            raise ValueError(f"Proof did not cover final map for {name}")
        if timing["constraints_digest"] != original_timing["constraints_digest"] or timing["constraints"] != original_timing["constraints"]:
            raise ValueError(f"Timing policy changed for {name}")
        if policy is None:
            policy = timing["constraints_digest"]
        elif timing["constraints_digest"] != policy:
            raise ValueError("Candidate timing policies are not identical")
        electrical = {key: timing["verification"]["timing_data"][key] for key in (
            "max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count")}
        if any(value != 0 for value in electrical.values()):
            raise ValueError(f"Electrical violations remain for {name}")
        if timing["metrics"]["verified_setup_slack_ns"] < 0 or timing["metrics"]["verified_hold_slack_ns"] < 0:
            raise ValueError(f"Setup/hold failure remains for {name}")
        manifest_path = OUT / f"source-manifest-{name}.json"
        source_manifest = {"protocol": "monolith-popcount-candidate-source-manifest-v1",
                           "candidate": name, "top": spec["top"], "source_family": spec["family"],
                           "source_commit": pin["families"][spec["family"]]["commit"],
                           "license_spdx": spec["license"], "repository": spec["repository"],
                           "configuration": {"parameters": spec["parameters"], "defines": spec["defines"],
                                             "contract_settings": {"operator": "ALU_CPOP", "operand_b": 0,
                                                                   "multdiv_sel": False} if name == "ibex" else {}},
                           "files": [ref(path) for path in spec["files"]],
                           "pinned_upstream_manifest": ref(PIN)}
        save(manifest_path, source_manifest)
        area = synthesis["metrics"]["cell_area_library_units"] + 2 * area_buffer
        period = timing["metrics"]["operating_period_ns"]
        candidates[name] = {
            "candidate_id": f"{spec['family']}__popcount32_{name}",
            "architecture_name": spec["name"],
            "architecture_fingerprint": sha(graph_path), "graph_reference": ref(graph_path),
            "source_family": spec["family"], "source_commit": source_manifest["source_commit"],
            "repository": spec["repository"], "license_spdx": spec["license"],
            "source_manifest": ref(manifest_path), "rtl_source_hashes": [ref(path) for path in spec["files"]],
            "synthesis": ref(synth_path), "original_timing": ref(original_timing_path),
            "repair": ref(repair_path), "mapped_repair_equivalence": ref(mapped_proof_path),
            "source_to_mapped": ref(source_proof_path), "timing_receipt": ref(timing_path),
            "mapped_netlist": ref(final_map_path),
            "original_area_library_units": synthesis["metrics"]["cell_area_library_units"],
            "hold_buffer_area_library_units": 2 * area_buffer,
            "area_library_units": area, "minimum_period_ns": timing["metrics"]["estimated_min_period_ns"],
            "operating_period_ns": period, "latency_cycles": 1, "latency_ns": period,
            "steady_ii_cycles": 1, "steady_items_per_second": 1e9 / period,
            "setup_slack_ns": timing["metrics"]["verified_setup_slack_ns"],
            "hold_slack_ns": timing["metrics"]["verified_hold_slack_ns"],
            "electrical_violations": electrical,
            "evaluation_runtime_seconds": sum(float(x.get("elapsed_seconds", 0)) for x in (
                synthesis, timing, mapped_proof, source_proof)),
        }
    pulp, ibex = candidates["pulp"], candidates["ibex"]
    if not (pulp["area_library_units"] < ibex["area_library_units"] and
            ibex["operating_period_ns"] < pulp["operating_period_ns"]):
        raise ValueError("Expected area/period tradeoff not observed")
    result = {"protocol": "monolith-pulp-ibex-authentic-popcount-comparison-v1",
              "status": "qualified_exhaustive_source_bounded_mapping_and_finite",
              "provenance_tier": "A_authentic_open_source_same_spec_architecture_pair",
              "functional_contract": {"contract_id": contract["contract_id"], "sha256": contract["sha256"],
                                      "receipt": ref(OUT / "functional-contract.json")},
              "source_pins": ref(PIN), "library": ref(LIBERTY), "timing_policy_sha256": policy,
              "evidence": {"exhaustive_pair_formal": ref(formal_path), "source_oracle": ref(source_path),
                           "mapped_oracle": ref(mapped_path)},
              "candidates": candidates,
              "pareto_front": [pulp["candidate_id"], ibex["candidate_id"]],
              "relative_tradeoffs": {
                  "pulp_area_reduction_fraction_vs_ibex": 1 - pulp["area_library_units"] / ibex["area_library_units"],
                  "ibex_period_reduction_fraction_vs_pulp": 1 - ibex["operating_period_ns"] / pulp["operating_period_ns"]},
              "claim_limits": "Unconstrained all-input source combinational SAT, two-cycle initialized source-to-final-map SAT with async2sync normalization, and finite reset/stream simulation. Pre-layout Nangate45 area/timing only; no routed PPA or power.",
              "reproduction_commands": [
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-ibex-popcount-pair-v1/run_source_pilot.py",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-ibex-popcount-pair-v1/run_hardware.py {pulp|ibex} {elaboration|synthesis|timing}",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-ibex-popcount-pair-v1/run_hold_repair.py {pulp|ibex}",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-ibex-popcount-pair-v1/run_mapped_sim.py",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-ibex-popcount-pair-v1/build_qualification.py"],
              "reproduction_note": "Run in a fresh versioned copy; scripts refuse existing proof, synthesis and timing output directories."}
    save(OUT / "result.json", result)
    print(json.dumps({"status": result["status"], "pulp_area": pulp["area_library_units"],
                      "ibex_area": ibex["area_library_units"], "pulp_period": pulp["operating_period_ns"],
                      "ibex_period": ibex["operating_period_ns"]}, sort_keys=True))


if __name__ == "__main__":
    main()
