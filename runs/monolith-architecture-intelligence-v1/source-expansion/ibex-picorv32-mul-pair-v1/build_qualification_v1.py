#!/usr/bin/env python3
"""Record an authentic, timed Ibex/Pico comparison without promoting weak proof evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


CAMPAIGN = Path(__file__).resolve().parent
ROOT = CAMPAIGN.parents[3]
PRIOR = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/alexdsp-picorv32-mul-pair-v1"
PICO_PAIR = PRIOR / "result-v2.json"
IBEX_MANIFEST = CAMPAIGN / "records/ibex/source-manifest.json"
IBEX_MEASUREMENT = CAMPAIGN / "measurement-v1.json"
IBEX_TIMING = CAMPAIGN / "records/ibex/timing-original/result.json"
SOURCE_SIM = CAMPAIGN / "records/functional-simulation-v1/result.json"
MAPPED_SIM = CAMPAIGN / "records/mapped-functional-simulation-v1/result.json"
SHORT_PROOF = CAMPAIGN / "records/ibex/source-to-mapped-reset-v01/result.json"
FULL_PROOFS = [CAMPAIGN / f"records/ibex/source-to-mapped-reset-v0{i}/result.json" for i in (2, 3)]
EQY_ATTEMPTS = [CAMPAIGN / f"records/ibex/source-to-mapped-eqy-v{i}/result.json" for i in range(1, 5)]
OUT = CAMPAIGN / "qualification-v1.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def check_artifact(value: dict[str, str]) -> None:
    path = ROOT / value["path"]
    if not path.is_file() or sha(path) != value["sha256"]:
        raise ValueError(f"Missing or altered provenance artifact: {path}")


def require(condition: bool, message: str, checks: list[str]) -> None:
    if not condition:
        raise ValueError(message)
    checks.append(message)


def timing_qualified(data: dict, checks: list[str], name: str) -> None:
    require(data["status"] == "complete" and data["measurement_status"] == "measured",
            f"{name} OpenSTA timing measured", checks)
    verification = data["verification"]
    require(verification["status"] == "complete" and not verification["timed_out"],
            f"{name} operating-period timing completed", checks)
    metrics = verification["timing_data"]
    for key in ("max_capacitance_violation_count", "max_fanout_violation_count",
                "max_slew_violation_count"):
        require(metrics[key] == 0, f"{name} {key} is zero", checks)
    require(metrics["worst_setup_slack_ns"] >= 0 and metrics["worst_hold_slack_ns"] >= 0,
            f"{name} setup and hold slack nonnegative", checks)
    require(data["metrics"]["estimated_min_period_ns"] > 0 and
            data["metrics"]["operating_period_ns"] >= data["metrics"]["estimated_min_period_ns"],
            f"{name} legal minimum and operating periods", checks)


def main() -> None:
    checks: list[str] = []
    prior = load(PICO_PAIR)
    ibex_manifest = load(IBEX_MANIFEST)
    ibex_measurement = load(IBEX_MEASUREMENT)
    ibex_timing = load(IBEX_TIMING)
    source_sim = load(SOURCE_SIM)
    mapped_sim = load(MAPPED_SIM)
    short_proof = load(SHORT_PROOF)
    full_proofs = [load(path) for path in FULL_PROOFS]
    eqy = [load(path) for path in EQY_ATTEMPTS]
    pico = prior["candidates"]["picorv32"]
    pico_timing_path = ROOT / pico["timing"]["receipt"]["path"]
    pico_timing = load(pico_timing_path)

    for entry in ibex_manifest["files"] + ibex_manifest["included_headers"]:
        check_artifact(entry)
    for entry in (ibex_measurement["source_manifest"], ibex_measurement["mapped_verilog"],
                  ibex_measurement["hierarchical_graph"], ibex_measurement["technology_library"],
                  pico["source_manifest"], pico["source_to_mapped"]["receipt"],
                  pico["timing"]["receipt"]):
        check_artifact(entry)
    for entry in pico["source_file_hashes"]:
        check_artifact(entry)
    require(ibex_manifest["source_commit"] == "f4515520c0045bb8ef1e72d46ed82499a6ac5f18"
            and ibex_manifest["license_spdx"] == "Apache-2.0",
            "Ibex commit and license are pinned", checks)
    require(pico["commit"] == "ef203c2b0a3fb793280f5114941416c425c5b461"
            and pico["license_spdx"] == "ISC", "PicoRV32 commit and license are pinned", checks)
    require(source_sim["status"] == "passed" and mapped_sim["status"] == "passed",
            "source and mapped finite simulations passed", checks)
    require(mapped_sim["observed_metrics"] == source_sim["metrics"] == mapped_sim["expected_metrics"],
            "mapped and source transaction metrics match exactly", checks)
    stats = source_sim["metrics"]
    for name in ("ibex", "pico"):
        require(stats[f"{name}_accepted"] == stats[f"{name}_responses"] == 256
                and stats[f"{name}_errors"] == 0,
                f"{name} passed 256 ordered multiply-low transactions", checks)
        require(stats[f"{name}_latency_min"] == stats[f"{name}_latency_max"] > 0
                and stats[f"{name}_min_ii"] > 0,
                f"{name} latency and initiation interval are measured", checks)
    require(ibex_timing["constraints"] == pico_timing["constraints"],
            "Ibex and PicoRV32 use identical timing constraints", checks)
    require(ibex_timing["verification"]["specification"]["liberty_sha256"] ==
            pico_timing["verification"]["specification"]["liberty_sha256"] ==
            ibex_measurement["technology_library"]["sha256"],
            "Ibex and PicoRV32 use the same pinned Nangate45 Liberty", checks)
    timing_qualified(ibex_timing, checks, "Ibex")
    timing_qualified(pico_timing, checks, "PicoRV32")
    require(short_proof["status"] == "pass" and short_proof["sequence_depth_cycles"] == 4,
            "Ibex mapping passes only the short four-cycle bounded check", checks)
    require(all(item["status"] == "timeout" and item["sequence_depth_cycles"] == 36
                for item in full_proofs),
            "both response-depth Ibex mapping proofs timed out", checks)
    require(all(item["status"] == "fail" for item in eqy),
            "all recorded partitioned Ibex mapping attempts remain unresolved", checks)
    require(pico["source_to_mapped"]["status"] == "pass" and
            pico["source_to_mapped"]["sequence_depth_cycles"] >= 2,
            "PicoRV32 source-to-map proof reaches its response", checks)
    contract = prior["functional_contract"]["definition"].copy()
    contract.pop("adapter_policy")
    require(contract["operation"] == "unsigned 32-bit multiplication modulo 2^32 (low 32 bits)"
            and contract["operand_width_bits"] == contract["result_width_bits"] == 32,
            "shared U32 multiply-low semantics are pinned", checks)
    require(ibex_measurement["status"] == "timing_measured_mapping_pending",
            "Ibex remains mapping-pending and outside ranking labels", checks)

    ibex_area = ibex_measurement["mapped_area_library_units"]
    pico_area = pico["synthesis"]["mapped_area_library_units"]
    ibex_period = ibex_timing["metrics"]["operating_period_ns"]
    pico_period = pico_timing["metrics"]["operating_period_ns"]
    candidates = {}
    for name, area, timing, period, latency, ii, family, source in (
        ("ibex_slow", ibex_area, ibex_timing, ibex_period, stats["ibex_latency_min"],
         stats["ibex_min_ii"], "ibex", artifact(IBEX_MANIFEST)),
        ("picorv32_fast", pico_area, pico_timing, pico_period, stats["pico_latency_min"],
         stats["pico_min_ii"], "picorv32", pico["source_manifest"]),
    ):
        candidates[name] = {
            "source_family": family,
            "source_manifest": source,
            "mapped_area_library_units": area,
            "minimum_period_ns": timing["metrics"]["estimated_min_period_ns"],
            "operating_period_ns": period,
            "latency_cycles": latency,
            "end_to_end_latency_ns": latency * period,
            "minimum_initiation_interval_cycles": ii,
            "derived_sustained_operations_per_second": 1e9 / (ii * period),
            "timing_receipt": artifact(IBEX_TIMING if name == "ibex_slow" else pico_timing_path),
        }
    result = {
        "schema_version": "monolith-authentic-pair-qualification-v1",
        "comparison_id": "ibex_slow__picorv32_fast__u32_multiply_low_mod32",
        "status": "timing_measured_mapping_pending",
        "provenance_tier": "authentic_open_source_rtl_with_local_adapters",
        "ranking_eligible": False,
        "dataset_admitted": False,
        "exclusion_reason": "The complete Ibex adapter has no response-reaching source-to-mapped formal proof. Two 36-cycle SAT attempts timed out and four EQY configurations failed; finite mapped simulation is not an all-input proof.",
        "functional_contract": {
            "task_group": "u32_multiply_low_mod32",
            "shared_definition": contract,
            "prior_pair_contract": prior["functional_contract"]["id"],
            "prior_pair_contract_sha256": prior["functional_contract"]["sha256"],
            "adapter_note": "Ibex uses the unchanged lowRISC slow multdiv unit with an IMD/ALU shell. PicoRV32 uses its unchanged PCPI fast multiplier. Both expose ordered valid/ready requests and one-cycle responses.",
        },
        "technology": {
            "name": "Nangate45 typical",
            "liberty": artifact(ROOT / ibex_measurement["technology_library"]["path"]),
            "timing_constraints": ibex_timing["constraints"],
            "post_route": False,
            "electrical_repair_required": False,
        },
        "candidates": candidates,
        "descriptive_tradeoff_only": {
            "ibex_area_reduction_vs_pico_percent": 100 * (1 - ibex_area / pico_area),
            "ibex_minimum_period_reduction_vs_pico_percent": 100 * (1 - candidates["ibex_slow"]["minimum_period_ns"] /
                                                               candidates["picorv32_fast"]["minimum_period_ns"]),
            "ibex_latency_ratio_vs_pico": candidates["ibex_slow"]["end_to_end_latency_ns"] /
                                           candidates["picorv32_fast"]["end_to_end_latency_ns"],
            "pico_throughput_ratio_vs_ibex": candidates["picorv32_fast"]["derived_sustained_operations_per_second"] /
                                              candidates["ibex_slow"]["derived_sustained_operations_per_second"],
        },
        "verification": {
            "source_finite_simulation": artifact(SOURCE_SIM),
            "mapped_finite_simulation": artifact(MAPPED_SIM),
            "ibex_short_mapping_pass": artifact(SHORT_PROOF),
            "ibex_response_depth_timeouts": [artifact(path) for path in FULL_PROOFS],
            "ibex_partitioned_attempts": [artifact(path) for path in EQY_ATTEMPTS],
            "pico_response_reaching_mapping_pass": pico["source_to_mapped"]["receipt"],
        },
        "source_graph": ibex_measurement["hierarchical_graph"],
        "ibex_measurement": artifact(IBEX_MEASUREMENT),
        "prior_pico_pair": artifact(PICO_PAIR),
        "quality_checks_passed": checks,
        "quality_check_count": len(checks),
        "reproduction_commands": [
            "python runs/monolith-architecture-intelligence-v1/source-expansion/ibex-picorv32-mul-pair-v1/run_functional.py",
            "python runs/monolith-architecture-intelligence-v1/source-expansion/ibex-picorv32-mul-pair-v1/run_hardware.py",
            "python runs/monolith-architecture-intelligence-v1/source-expansion/ibex-picorv32-mul-pair-v1/run_mapped_functional.py",
            "python runs/monolith-architecture-intelligence-v1/source-expansion/ibex-picorv32-mul-pair-v1/build_qualification_v1.py",
        ],
        "claim_limit": "This is a pre-layout, finite-functionally checked, timing-qualified comparison. It is not a qualified ranking example until Ibex source-to-map equivalence reaches a response and passes.",
    }
    if OUT.exists():
        if load(OUT) != result:
            raise FileExistsError(f"Refusing to overwrite an existing qualification: {OUT}")
    else:
        OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "ranking_eligible": False,
                      "checks_passed": len(checks), "tradeoff": result["descriptive_tradeoff_only"]}))


if __name__ == "__main__":
    main()
