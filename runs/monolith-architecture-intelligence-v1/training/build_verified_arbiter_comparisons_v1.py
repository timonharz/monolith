#!/usr/bin/env python3
"""Build a provenance-locked same-spec OpenTitan arbiter PPA comparison."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
SOURCE = RUN / "source-expansion/opentitan-arbiter-pair-v1"
OUT = RUN / "dataset/verified-arbiter-comparisons-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict:
    path = path.resolve()
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()


def json_text(value) -> str:
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite dataset: {OUT}")
    qualification_path = SOURCE / "qualification-v1/result.json"
    qualified = json.loads(qualification_path.read_text())
    if qualified["status"] != "qualified_original_same_spec_pair":
        raise ValueError("Arbiter pair is not qualified")
    if qualified["training_eligible"] is not False:
        raise ValueError("One-family pair must not be used for training")
    contract = {
        "id": "opentitan-round-robin-arbiter-8x32-v1",
        "inputs": "Eight request bits, eight arbitrary 32-bit data words, and ready",
        "reset": "Active-low reset held through at least one rising edge",
        "valid": "valid equals OR of all requests in the current cycle",
        "grant": "Onehot grant for the selected request exactly when ready and valid",
        "selection": (
            "Lowest asserted requester after reset, then first asserted "
            "requester cyclically after the last accepted grant"
        ),
        "stall": (
            "Selected requester remains locked until accepted when pending "
            "request bits remain asserted"
        ),
        "data": "When valid, output index names the selected requester and output data equals its current input word",
        "observation": "Index and data are don't-care when no request is valid",
        "latency_cycles": 0,
    }
    contract_hash = canonical_hash(contract)
    pins = json.loads((SOURCE / "source-pins-v1.json").read_text())
    candidates = []
    for name in ("ppc", "tree"):
        item = qualified["candidates"][name]
        timing = json.loads((ROOT / item["timing"]["path"]).read_text())
        synthesis = json.loads((ROOT / item["synthesis"]["path"]).read_text())
        graph = json.loads((ROOT / item["graph"]["path"]).read_text())
        if (timing["measurement_status"] != "measured" or
                synthesis["status"] != "complete" or
                graph["authentic_source"] is not True):
            raise ValueError(f"Candidate lost qualification: {name}")
        for key in ("area_library_units", "operating_period_ns"):
            if not isinstance(item[key], (float, int)) or item[key] <= 0:
                raise ValueError(f"Missing measured {key}: {name}")
        candidates.append({
            "candidate_id": f"opentitan_prim_arbiter_{name}__N8_DW32",
            "architecture_name": "parallel-prefix PPC" if name == "ppc" else "binary-tree priority/mux",
            "source_family": "opentitan_prim",
            "source_commit": pins["commit"],
            "license_spdx": pins["license_spdx"],
            "provenance_tier": "A_authentic_unmodified_upstream_source",
            "original_module": item["original_module"],
            "graph": item["graph"],
            "hierarchical_netlist": item["hierarchical_netlist"],
            "mapped_netlist": item["mapped_netlist"],
            "source_to_final_map": item["source_to_final_map"],
            "synthesis_receipt": item["synthesis"],
            "timing_receipt": item["timing"],
            "area_library_units": item["area_library_units"],
            "cell_count": item["cell_count"],
            "flip_flop_count": item["flip_flop_count"],
            "estimated_min_period_ns": item["estimated_min_period_ns"],
            "operating_period_ns": item["operating_period_ns"],
            "verified_setup_slack_ns": item["verified_setup_slack_ns"],
            "verified_hold_slack_ns": item["verified_hold_slack_ns"],
            "electrical_violations": {
                "max_slew": item["max_slew_violations"],
                "max_capacitance": item["max_capacitance_violations"],
                "max_fanout": item["max_fanout_violations"],
            },
            "synthesis_runtime_seconds": item["synthesis_runtime_seconds"],
            "timing_runtime_seconds": item["timing_runtime_seconds"],
            "latency_cycles": None,
            "throughput_operations_per_second": None,
            "power_watts": None,
        })
    tree, ppc = candidates[1], candidates[0]
    if not (tree["area_library_units"] < ppc["area_library_units"] and
            tree["operating_period_ns"] < ppc["operating_period_ns"]):
        raise ValueError("Expected area/period dominance changed")
    row = {
        "schema_version": "monolith-verified-arbiter-comparison-v1",
        "comparison_id": "opentitan_prim_arbiter__ppc_vs_tree__N8_DW32",
        "status": "qualified_same_spec_original_source_pair",
        "functional_task_group": "round_robin_arbiter_valid_ready",
        "source_family_leakage_group": "opentitan",
        "source_manifest": ref(SOURCE / "source-pins-v1.json"),
        "qualification_receipt": ref(qualification_path),
        "pair_equivalence": qualified["pair_equivalence"],
        "independent_protocol_proof": qualified["independent_protocol_proof"],
        "protocol_reachability": qualified["protocol_reachability"],
        "mutant_control": qualified["intentional_mutant_control"],
        "functional_contract": {
            "definition": contract, "sha256": contract_hash
        },
        "technology": {
            "name": "Nangate45 typical",
            "library": qualified["liberty"],
            "timing_constraints": qualified["timing_constraints"],
            "timing_constraints_sha256": canonical_hash(qualified["timing_constraints"]),
            "physical_parasitics": False,
        },
        "candidates": candidates,
        "area_preferred_candidate_id": tree["candidate_id"],
        "operating_period_preferred_candidate_id": tree["candidate_id"],
        "pareto_front_area_period": [tree["candidate_id"]],
        "performance_is_not_scalarized": True,
        "data_split": "deferred_family_holdout",
        "training_eligible": False,
        "training_exclusion_reason": qualified["training_exclusion_reason"],
        "scope": qualified["scope"],
    }
    summary = {
        "schema_version": "monolith-verified-arbiter-comparison-summary-v1",
        "dataset_id": "verified-arbiter-comparisons-v1",
        "status": "complete_not_training_ready",
        "record_count": 1,
        "candidate_count": 2,
        "source_family_count": 1,
        "source_family_leakage_group": "opentitan",
        "functional_task_group_count": 1,
        "area_reduction_tree_vs_ppc_fraction": qualified["area_reduction_tree_vs_ppc_fraction"],
        "period_reduction_tree_vs_ppc_fraction": qualified["period_reduction_tree_vs_ppc_fraction"],
        "latency_labels": 0,
        "throughput_labels": 0,
        "power_labels": 0,
        "training_ready": False,
        "claim_limit": (
            "One authentic same-spec source pair provides verified relative "
            "area and pre-layout period labels, not a held-out training set "
            "or a Monolith-generated architecture-search win."
        ),
    }
    OUT.mkdir(parents=True)
    records = OUT / "comparisons.jsonl"
    records.write_text(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    (OUT / "summary.json").write_text(json_text(summary))
    manifest = {
        "schema_version": "monolith-verified-arbiter-dataset-manifest-v1",
        "dataset_id": summary["dataset_id"],
        "builder": ref(Path(__file__)),
        "qualification": ref(qualification_path),
        "source_manifest": ref(SOURCE / "source-pins-v1.json"),
        "records": ref(records),
        "summary": ref(OUT / "summary.json"),
        "record_count": 1,
        "reproduction_command": (
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/"
            "training/build_verified_arbiter_comparisons_v1.py && "
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/"
            "training/validate_verified_arbiter_comparisons_v1.py"
        ),
    }
    (OUT / "manifest.json").write_text(json_text(manifest))
    print(json.dumps({"dataset_id": summary["dataset_id"], "record_count": 1,
                      "training_ready": False}, sort_keys=True))


if __name__ == "__main__":
    main()
