#!/usr/bin/env python3
"""Validate and freeze the repaired-source Anthony/Bgordeev MAC tradeoff."""

from __future__ import annotations

import hashlib
import json
import math
import re

from run_source_pilot import DESIGNS, ROOT, RUN, ref, save, sha
from run_hardware import LIBERTY


OUT = RUN / "qualification-v1"


def load(path):
    return json.loads(path.read_text())


def checked(path, status_key="status", expected="pass"):
    value = load(path)
    if value[status_key] != expected:
        raise ValueError(f"Required qualification failed: {path} {value[status_key]}")
    return value


def cell_area(name: str) -> float:
    body = LIBERTY.read_text().split(f"cell ({name}) {{", 1)[1].split("\n  cell (", 1)[0]
    return float(re.search(r"\barea\s*:\s*([0-9.]+)", body).group(1))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    pins = load(RUN / "source-manifest.json")
    source_sim_path = RUN / "source-sim-v2/result.json"
    mapped_sim_path = RUN / "mapped-sim-v1/result.json"
    source_sim = checked(source_sim_path)
    mapped_sim = checked(mapped_sim_path)
    if source_sim["metrics"] != mapped_sim["metrics"]:
        raise ValueError("Source and final-map workloads differ")
    metrics = mapped_sim["metrics"]
    if any(metrics[f"{name}_accepted"] != 128 or metrics[f"{name}_retired"] != 128
           for name in DESIGNS) or metrics["pre_reset_accepts"] <= 0:
        raise ValueError("Insufficient mapped reset/stream coverage")
    old_tb_log = RUN / "original-anthony-test-v1/compile.log"
    if "Pin not found: 'flush_i'" not in old_tb_log.read_text():
        raise ValueError("Original Anthony testbench defect changed")
    original_test = {"schema_version": "monolith-upstream-anthony-original-test-audit-v1",
                     "status": "compile_failed_upstream_testbench_pin_mismatch",
                     "scope": "Original mac_tb.sv refers to a flush_i port absent from pinned mac.sv; original test cannot run without modifying upstream test code. Independent source and final-map oracles were run instead.",
                     "source": ref(DESIGNS["anthony"]["rtl"]),
                     "testbench": ref(DESIGNS["anthony"]["base"] / "sim/mac_tb.sv"),
                     "compile_log": ref(old_tb_log)}
    save(OUT / "original-test-audit.json", original_test)
    contract = {"id": "u8-running-mac-mod256-ordered-v1",
                "operation": "After each accepted request, emit the running sum of a*b modulo 256",
                "operand_domain": "All a[7:0], b[7:0] bit patterns; low 8 product bits are signedness-independent",
                "request": "An operand pair is accepted on rising edge when req_valid_i && req_ready_o",
                "response": "Exactly one ordered resp_valid_o indication for each accepted pair",
                "reset": "Active-low reset held through at least one rising edge clears sum and aborts in-flight work",
                "latency": "Candidate-specific positive latency and initiation interval are allowed",
                "result_width_bits": 8}
    contract_sha = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    save(OUT / "functional-contract.json", {**contract, "sha256": contract_sha})
    candidates = {}
    policy_digest = None
    for name, spec in DESIGNS.items():
        base = RUN / "candidates" / name
        suffix = "-output-repair-v1" if name == "anthony" else ""
        source_proof_path = base / "source-to-spec-v1/result.json"
        map_proof_path = base / "source-to-final-map-v1/result.json"
        repair_proof_path = base / "mapped-repair-equivalence-v1/result.json"
        source_proof = checked(source_proof_path)
        map_proof = checked(map_proof_path)
        repair_proof = checked(repair_proof_path)
        if map_proof["sequence_depth"] < metrics[f"{name}_latency"] + 1 or \
           "SUCCESS!" not in (base / "source-to-spec-v1/yosys.log").read_text():
            raise ValueError(f"Response-depth/source-spec proof gate failed: {name}")
        synth_path = base / ("synthesis" + suffix) / "result.json"
        elaboration_path = base / ("elaboration" + suffix) / "result.json"
        timing_path = base / "timing-repaired-v1/result.json"
        original_timing_path = base / ("timing" + suffix) / "result.json"
        repair_path = base / "electrical-repair-v1/repair.json"
        synth = checked(synth_path, expected="complete")
        elaboration = checked(elaboration_path, expected="complete")
        timing = checked(timing_path, status_key="measurement_status", expected="measured")
        repair = load(repair_path)
        if repair["timing_constraints_modified"] is not False:
            raise ValueError("Repair changed timing constraints")
        if policy_digest is None:
            policy_digest = timing["constraints_digest"]
        elif policy_digest != timing["constraints_digest"]:
            raise ValueError("Candidates used different timing policies")
        electrical = {key: timing["reference"]["timing_data"][key] for key in (
            "max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count")}
        if any(value != 0 for value in electrical.values()) or \
           timing["metrics"]["verified_setup_slack_ns"] < 0 or timing["metrics"]["verified_hold_slack_ns"] < 0:
            raise ValueError(f"Final timing failed for {name}")
        repaired_source = None
        extra_evidence = {}
        if name == "anthony":
            output_repair_path = base / "output-repair-v1/result.json"
            output_repair = checked(output_repair_path)
            repaired_source = ROOT / output_repair["repaired_source"]["path"]
            if sha(repaired_source) != output_repair["repaired_source"]["sha256"]:
                raise ValueError("Source repair changed")
            extra_evidence["source_output_repair"] = ref(output_repair_path)
            area_delta = 2 * (cell_area("NOR4_X2") - cell_area("NOR4_X1"))
        else:
            area_delta = 2 * cell_area("BUF_X1")
        original_area = synth["metrics"]["cell_area_library_units"]
        final_area = original_area + area_delta
        map_path = base / "electrical-repair-v1/mapped-electrically-repaired.v"
        hierarchy_path = base / ("elaboration" + suffix) / "hierarchy.json"
        if spec["top"].replace("_spec", "_stream") not in load(hierarchy_path)["modules"]:
            raise ValueError("Hierarchical graph top missing")
        source_manifest_path = OUT / f"source-manifest-{name}.json"
        source_manifest = {"schema_version": "monolith-mac8-candidate-source-manifest-v1",
                           "candidate": name, "top": spec["top"].replace("_spec", "_stream"),
                           "source_family": name + ("_systolic_array" if name == "anthony" else "_int8_matmul"),
                           "repository": pins["families"][name]["repository"],
                           "source_commit": pins["families"][name]["commit"], "license_spdx": "MIT",
                           "configuration": {"parameters": {"width_p": 8} if name == "anthony" else
                                             {"DATA_WIDTH": 8, "ACC_WIDTH": 8}, "defines": []},
                           "files": [ref(spec["rtl"]), ref(spec["wrapper"])] +
                                    ([ref(repaired_source)] if repaired_source else []),
                           "synthesis_source_repair": extra_evidence.get("source_output_repair"),
                           "pinned_upstream_manifest": ref(spec["base"] / "audit-manifest.json")}
        save(source_manifest_path, source_manifest)
        period = timing["metrics"]["operating_period_ns"]
        latency = metrics[f"{name}_latency"]
        ii = metrics[f"{name}_ii"]
        candidates[name] = {
            "candidate_id": f"{source_manifest['source_family']}__running_mac8_{name}",
            "architecture_name": ("Anthony multi-cycle MAC FSM" if name == "anthony" else "Bgordeev one-cycle PE MAC"),
            "architecture_fingerprint": sha(hierarchy_path), "graph_reference": ref(hierarchy_path),
            "source_family": source_manifest["source_family"],
            "source_commit": source_manifest["source_commit"],
            "repository": source_manifest["repository"], "license_spdx": "MIT",
            "source_manifest": ref(source_manifest_path),
            "rtl_source_hashes": source_manifest["files"],
            "elaboration": ref(elaboration_path), "synthesis": ref(synth_path),
            "original_timing": ref(original_timing_path), "repair": ref(repair_path),
            "mapped_repair_equivalence": ref(repair_proof_path),
            "source_to_spec": ref(source_proof_path), "source_to_mapped": ref(map_proof_path),
            "timing_receipt": ref(timing_path), "mapped_netlist": ref(map_path),
            **extra_evidence,
            "original_area_library_units": original_area, "electrical_repair_area_delta_library_units": area_delta,
            "area_library_units": final_area, "minimum_period_ns": timing["metrics"]["estimated_min_period_ns"],
            "operating_period_ns": period, "latency_cycles": latency, "latency_ns": latency * period,
            "steady_ii_cycles": ii, "steady_items_per_second": 1e9 / (ii * period),
            "setup_slack_ns": timing["metrics"]["verified_setup_slack_ns"],
            "hold_slack_ns": timing["metrics"]["verified_hold_slack_ns"],
            "electrical_violations": electrical,
            "evaluation_runtime_seconds": sum(float(item.get("elapsed_seconds", 0)) for item in
                (source_proof, map_proof, repair_proof, synth, timing)),
        }
        if not math.isclose(final_area, original_area + area_delta, abs_tol=1e-10):
            raise ValueError("Final mapped area arithmetic mismatch")
    result = {"schema_version": "monolith-authentic-mac8-repaired-source-comparison-v1",
              "status": "qualified_repaired_source_bounded_mapping_and_finite",
              "provenance_tier": "B_verified_nonarchitectural_source_repair",
              "pair_id": "anthony__bgordeev__u8_running_mac_mod256",
              "functional_contract": {"id": contract["id"], "sha256": contract_sha,
                                      "receipt": ref(OUT / "functional-contract.json")},
              "source_pins": ref(RUN / "source-manifest.json"),
              "library": ref(LIBERTY), "timing_policy_sha256": policy_digest,
              "evidence": {"source_oracle": ref(source_sim_path), "mapped_oracle": ref(mapped_sim_path),
                           "original_anthony_test_failure": ref(OUT / "original-test-audit.json")},
              "candidates": candidates,
              "pareto_front": [candidates["anthony"]["candidate_id"], candidates["bgordeev"]["candidate_id"]],
              "relative_tradeoffs": {
                  "bgordeev_area_reduction_fraction_vs_anthony": 1 - candidates["bgordeev"]["area_library_units"] / candidates["anthony"]["area_library_units"],
                  "anthony_min_period_reduction_fraction_vs_bgordeev": 1 - candidates["anthony"]["minimum_period_ns"] / candidates["bgordeev"]["minimum_period_ns"],
                  "bgordeev_latency_speedup_over_anthony": candidates["anthony"]["latency_ns"] / candidates["bgordeev"]["latency_ns"],
                  "bgordeev_throughput_ratio_over_anthony": candidates["bgordeev"]["steady_items_per_second"] / candidates["anthony"]["steady_items_per_second"]},
              "claim_limits": "Anthony includes a one-line repair of an undriven unused output, separately proven against all original observed outputs for 16 cycles. Each candidate has 16-cycle symbolic source-to-spec BMC, response-reaching initialized source-to-final-map SAT (8/4 cycles), and 128 finite source/final-map oracle transactions after an in-flight reset. No unbounded behavior proof, routed PPA, or power. Original Anthony testbench cannot compile because it refers to missing flush_i.",
              "reproduction_commands": [
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/anthony-bgordeev-mac8-pair-v1/run_source_pilot.py source-sim",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/anthony-bgordeev-mac8-pair-v1/run_source_pilot.py formal --candidate {anthony|bgordeev}",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/anthony-bgordeev-mac8-pair-v1/run_output_repair.py",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/anthony-bgordeev-mac8-pair-v1/run_hardware.py {anthony|bgordeev} {elaboration|synthesis|timing}",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/anthony-bgordeev-mac8-pair-v1/run_electrical_repair.py {anthony|bgordeev}",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/anthony-bgordeev-mac8-pair-v1/run_mapped_sim.py",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/anthony-bgordeev-mac8-pair-v1/build_qualification.py"],
    }
    save(OUT / "result.json", result)
    print(json.dumps({"status": result["status"], "candidates": {k: {field: item[field] for field in
                      ("area_library_units", "minimum_period_ns", "latency_cycles", "steady_ii_cycles")}
                      for k, item in candidates.items()}}, sort_keys=True))


if __name__ == "__main__":
    main()
