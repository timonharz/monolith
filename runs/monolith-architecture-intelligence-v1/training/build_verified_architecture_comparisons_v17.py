#!/usr/bin/env python3
"""Add the verified CVA6/Ibex FF register-file outcome without altering v16."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from build_verified_architecture_comparisons_v10 import json_text, preference, ref, save, sha
from validate_verified_architecture_comparisons_v1 import canonical_sha, expected_front


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-architecture-comparisons-v16"
QUAL_PATH = RUN / "source-expansion/cva6-ibex-register-file-pair-v1/qualification-v2/result.json"
OUT = RUN / "dataset/verified-architecture-comparisons-v17"
TIER = "A_authentic_open_source_same_spec_architecture_pair"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    parent = load(PARENT / "manifest.json")
    if parent["dataset_id"] != "verified-architecture-comparisons-v16":
        raise ValueError("Wrong frozen parent")
    for key in ("records", "summary", "quarantine"):
        if sha(ROOT / parent[f"{key}_path"]) != parent[f"{key}_sha256"]:
            raise ValueError(f"Frozen parent {key} bytes changed")
    for name in ("quality-audit.json", "quality-audit-v16.json"):
        audit = load(PARENT / name)
        if audit["status"] != "passed" or audit["checks_failed"] != 0:
            raise ValueError(f"Frozen parent audit failed: {name}")
    prior = rows(PARENT / "comparisons.jsonl")
    if len(prior) != 8 or sum(row["provenance_tier"] == TIER for row in prior) != 7:
        raise ValueError("Frozen comparison population changed")
    qual = load(QUAL_PATH)
    if (qual["status"] != "qualified" or qual["quality_audit"]["passed_check_count"] != 52 or
            qual["training_ready"] is not False):
        raise ValueError("Register-file pair qualification is incomplete")
    pins = load(ROOT / qual["source_pins"]["path"])
    if (pins["cva6"]["repository"] != "https://github.com/openhwfoundation/cva6" or
            pins["provenance_correction"]["source_bytes_changed"] is not False):
        raise ValueError("CVA6 repository correction is missing")
    technology = {"name": "Nangate45 typical",
                  "library_artifact": qual["technology"]["library"],
                  "library_sha256": qual["technology"]["library"]["sha256"]}
    contract = {
        "contract_id": "rv32i-ff-register-file-32x32-one-write-two-read-v1",
        "description": "One 32-bit synchronous write port, two 32-bit asynchronous read ports, 32 five-bit addresses; x0 always reads zero and ignores writes; reset clears x1..x31.",
        "clock": "one rising-edge clock",
        "reset": "active-low asynchronous reset, modeled at clock edges in the formal miter",
        "accepted_write": "every we=1 rising edge while reset is deasserted",
        "write_to_sampled_read_latency_cycles": 1,
        "asynchronous_read_latency_cycles": 0,
        "write_acceptance_initiation_interval_cycles": 1,
        "measurement_convention": "A write requested before an edge is checked after that edge; a new write is accepted on each successive non-reset edge. Read addresses and outputs are otherwise combinational.",
        "original_source_modules_unedited": True,
        "adapter_sha256": pins["research_adapter"]["sha256"],
    }
    contract_sha = canonical_sha(contract)
    candidates = []
    for name in ("cva6", "ibex"):
        item = qual["candidates"][name]
        graph = item["graph"]
        for key in ("graph", "synthesis", "timing", "source_to_final_map",
                    "mutation_control"):
            values = [item[key]] if key not in ("source_to_final_map", "mutation_control") else [item[key]["receipt"]]
            for value in values:
                if sha(ROOT / value["path"]) != value["sha256"]:
                    raise ValueError(f"Qualification artifact changed: {name}:{key}")
        timing_receipt = load(ROOT / item["timing"]["path"])
        if (timing_receipt["constraints_digest"] != canonical_sha(qual["timing_constraints"]) or
                timing_receipt["measurement_status"] != "measured"):
            raise ValueError(f"Timing policy or status changed: {name}")
        electrical = {key: timing_receipt["verification"]["timing_data"][key]
                      for key in ("max_capacitance_violation_count",
                                  "max_fanout_violation_count", "max_slew_violation_count")}
        if any(value != 0 for value in electrical.values()):
            raise ValueError(f"Electrical violation remains: {name}")
        period = item["operating_period_ns"]
        sources = ([pins["cva6"]["config_package"], pins["cva6"]["original_register_file"]]
                   if name == "cva6" else pins["ibex"]["original_source_files"])
        sources = [*sources, pins["research_adapter"]]
        candidate = {
            "candidate_id": item["candidate_id"],
            "architecture_name": ("CVA6 original flip-flop register file"
                                  if name == "cva6" else "Ibex original flip-flop register file"),
            "architecture_fingerprint": graph["sha256"],
            "graph_reference": {"kind": "yosys_hierarchical_graph", **graph},
            "functional_contract_id": contract["contract_id"],
            "functional_contract_sha256": contract_sha,
            "source_family": name,
            "source_commit": pins[name]["commit"],
            "repository": pins[name]["repository"],
            "license_spdx": (pins["cva6"]["register_file_license_spdx"]
                             if name == "cva6" else pins["ibex"]["license_spdx"]),
            "rtl_source_hashes": sources,
            "source_manifest": qual["source_pins"],
            "outcome_artifact": ref(QUAL_PATH),
            "provenance_tier": TIER,
            "pair_result_eligible": True,
            "technology": technology,
            "timing": {
                "qualification_status": "qualified",
                "timing_receipt": item["timing"],
                "timing_policy": qual["timing_constraints"],
                "timing_policy_sha256": timing_receipt["constraints_digest"],
                "reference_clock_period_ns": qual["timing_constraints"]["clock_period_ns"],
                "physical_parasitics": False,
                "electrical_violations": electrical,
                "setup_slack_ns": item["verified_setup_slack_ns"],
                "hold_slack_ns": item["verified_hold_slack_ns"],
                "minimum_period_ns": item["minimum_period_ns"],
                "operating_period_ns": period,
                "period_role": "reference_clock_used_to_derive_candidate_minimum_period",
            },
            "verification": {
                "source_to_mapped": {"status": "pass", "receipt": item["source_to_final_map"]["receipt"],
                                     "scope": "Whole-output unbounded PDR after an initial reset edge; both read outputs and arbitrary later writes/reads/resets."},
                "functional_simulation": {"status": "passed", "receipt": qual["mapped_workload"],
                                          "scope": "1024 cycles, 1021 writes, 2047 two-port read checks and three resets against an independent model."},
                "mapped_functional_simulation": {"status": "passed", "receipt": qual["mapped_workload"]},
                "source_pair_unbounded_formal": qual["source_pair_unbounded_proof"],
                "source_oracle_unbounded_formal": qual["independent_oracle_unbounded_proof"],
                "mutation_control": item["mutation_control"],
                "automatic_eqy_failed_attempt": item["automatic_eqy_failed_attempt"],
            },
            "performance": {
                "mapped_area_library_units_after_buffer_repair": item["area_library_units"],
                "minimum_period_ns": item["minimum_period_ns"],
                "operating_period_ns": period,
                "mean_latency_cycles": 1,
                "mean_latency_ns": period,
                "mean_initiation_interval_cycles": 1,
                "mean_sustained_operations_per_second": 1e9 / period,
                "power_watts": None,
                "transaction_count": item["clocked_write_accepts"],
                "asynchronous_read_latency_cycles": 0,
                "postmap_repair_applied": False,
            },
            "evaluation_runtime_seconds": sum(
                item["runtime_seconds"][key] for key in
                ("elaboration", "synthesis", "timing", "source_to_final_map")
            ),
            "evaluation_runtime_breakdown_seconds": item["runtime_seconds"],
        }
        candidates.append(candidate)
    objectives = {
        "mapped_area_library_units": ("mapped_area_library_units_after_buffer_repair", "lower_is_better"),
        "minimum_period_ns": ("minimum_period_ns", "lower_is_better"),
        "mean_latency_ns": ("mean_latency_ns", "lower_is_better"),
        "mean_initiation_interval_cycles": ("mean_initiation_interval_cycles", "lower_is_better"),
        "mean_sustained_operations_per_second": ("mean_sustained_operations_per_second", "higher_is_better"),
    }
    row = {
        "schema_version": "monolith-verified-architecture-comparison-v1",
        "comparison_id": qual["pair_id"],
        "comparison_status": "qualified_same_spec_comparison",
        "provenance_tier": TIER,
        "functional_task_group": "rv32i_ff_register_file_32x32",
        "family_split_group": "rv32i_ff_register_file_32x32",
        "source_family_identity": ["cva6", "ibex"],
        "source_family_task_connected_component": "source_family_task_component_1",
        "functional_contract": {"definition": contract, "sha256": contract_sha},
        "scope": ("Pinned CVA6 and Ibex original flip-flop 32x32 register files under one explicit RV32I adapter. "
                  "Source pair and independent oracle unbounded PDR pass; both exact final-map whole-output PDR proofs pass, "
                  "and corrupted mapped outputs fail. Source and mapped RTL pass 1024-cycle repeated writes and two-port reads. "
                  "Nangate45 timing has zero electrical/setup/hold violations. Both designs share a FF-bank topology; "
                  "small implementation-level PPA differences are pre-layout estimates, not a learned Monolith edit."),
        "technology": technology,
        "timing_comparison_policy": {
            "description": "Identical Nangate45 library, mapping constraints, clock, IO delays, load, uncertainty, reset and wire-load model; no postmap repair needed.",
            "policy_sha256": canonical_sha(qual["timing_constraints"]),
            "reference_clock_period_ns": qual["timing_constraints"]["clock_period_ns"],
            "candidate_operating_periods_are_derived_separately": True,
        },
        "pair_formal_equivalence": {
            "status": "pass", "receipt": qual["source_pair_unbounded_proof"]["status_file"],
            "scope": "Unbounded source-to-source two-read-port equality after an initial reset edge, with arbitrary later reads, writes and resets.",
        },
        "candidates": candidates,
        "objective_preferences": {name: preference(candidates, *spec)
                                  for name, spec in objectives.items()},
        "pareto_front_area_period_latency_throughput": expected_front(candidates),
        "performance_is_not_scalarized": True,
        "label_eligible": True,
        "data_split": "deferred_family_holdout",
        "training_eligible": False,
        "training_exclusion_reason": "Only eight authentic pairs and three source-family/task leakage components; the near-identical FF-bank implementations have a small measured margin.",
    }
    admitted = [*prior, row]
    if len({item["comparison_id"] for item in admitted}) != len(admitted):
        raise ValueError("Duplicate comparison ID")
    authentic = [item for item in admitted if item["provenance_tier"] == TIER]
    groups = sorted({item["functional_task_group"] for item in authentic})
    families = sorted({candidate["source_family"] for item in authentic
                       for candidate in item["candidates"]})
    components: dict[str, list[str]] = {}
    for item in authentic:
        components.setdefault(item["source_family_task_connected_component"], []).append(item["comparison_id"])
    components = {key: sorted(value) for key, value in sorted(components.items())}
    if len(authentic) != 8 or len(groups) != 6 or len(families) != 10 or len(components) != 3:
        raise ValueError("Unexpected authentic pair, task, family or leakage component count")
    summary = deepcopy(load(PARENT / "summary.json"))
    summary.update({
        "dataset_id": "verified-architecture-comparisons-v17",
        "status": "complete_with_verified_register_file_pair",
        "record_count": len(admitted),
        "authentic_pair_count": len(authentic),
        "distinct_authentic_architectures": summary["distinct_authentic_architectures"] + 2,
        "authentic_functional_task_groups": groups,
        "authentic_functional_task_group_count": len(groups),
        "authentic_source_families": families,
        "authentic_source_family_count": len(families),
        "source_family_task_connected_components": components,
        "source_family_task_connected_component_count": len(components),
        "training_ready": False,
        "training_readiness_reason": "Eight authentic pairs across six tasks and ten source families still form only three leakage-free components. The ten-pair and held-out search gates remain unmet; no ranker training follows.",
        "addition": {
            "pair": row["comparison_id"],
            "qualification": ref(QUAL_PATH),
            "provenance_correction": qual["provenance_correction"],
            "architecture_diversity_note": "Both candidates retain 31x32 flop-bank storage; the measured difference is small and implementation-level.",
        },
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v17.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v1.py --dataset runs/monolith-architecture-intelligence-v1/dataset/verified-architecture-comparisons-v17 && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v17.py",
    })
    OUT.mkdir()
    records_path = OUT / "comparisons.jsonl"
    quarantine_path = OUT / "quarantined-comparisons.jsonl"
    summary_path = OUT / "summary.json"
    save(records_path, (PARENT / "comparisons.jsonl").read_text() +
         json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    save(quarantine_path, (PARENT / "quarantined-comparisons.jsonl").read_text())
    save(summary_path, json_text(summary))
    manifest = {
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "dataset_id": summary["dataset_id"],
        "builder_path": Path(__file__).resolve().relative_to(ROOT).as_posix(),
        "builder_sha256": sha(Path(__file__)),
        "records_path": records_path.relative_to(ROOT).as_posix(),
        "records_sha256": sha(records_path),
        "summary_path": summary_path.relative_to(ROOT).as_posix(),
        "summary_sha256": sha(summary_path),
        "quarantine_path": quarantine_path.relative_to(ROOT).as_posix(),
        "quarantine_sha256": sha(quarantine_path),
        "record_count": len(admitted),
        "parent_artifacts": [ref(PARENT / name) for name in
            ("manifest.json", "summary.json", "comparisons.jsonl",
             "quarantined-comparisons.jsonl", "quality-audit.json", "quality-audit-v16.json")],
        "new_qualification": ref(QUAL_PATH),
        "addition_scope": "One genuine CVA6/Ibex same-spec register-file implementation pair; all v16 records and quarantine rows are byte-identical.",
    }
    save(OUT / "manifest.json", json_text(manifest))
    print(json.dumps({"dataset_id": summary["dataset_id"], "authentic_pairs": len(authentic),
                      "task_groups": len(groups), "families": len(families),
                      "components": len(components), "training_ready": False}, sort_keys=True))


if __name__ == "__main__":
    main()
