#!/usr/bin/env python3
"""Assemble source and generated architecture comparisons without tier mixing."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
DATASET = TRACK / "dataset/verified-architecture-comparisons-v1"
OUTCOMES = TRACK / "dataset/multi-family-verified-source-outcomes-v2/records.jsonl"
SOURCE_GRAPHS = TRACK / "dataset/source-architecture/graphs.jsonl"
SOURCE_GRAPH_MANIFEST = TRACK / "dataset/source-architecture/manifest.json"
PICO_RESULT = TRACK / "source-expansion/picorv32-mul-source-outcomes-v1/qualification-v3/result.json"
BG_PAIR = TRACK / "source-expansion/bgordeev-int8-matmul-source-outcomes-v2/matched-pair.json"
BG_II = TRACK / "source-expansion/bgordeev-int8-matmul-ii-outcomes-v1/result.json"
GENERATED = TRACK / "dataset/verified-generated-n2-outcomes-v3.json"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def canonical_sha(value) -> str:
    return sha_bytes(canonical(value))


def load_json(path: Path):
    return json.loads(path.read_text())


def rooted(path: str | Path) -> Path:
    value = Path(path)
    if not value.is_absolute():
        value = ROOT / value
    return value.resolve()


def rel(path: str | Path) -> str:
    return str(rooted(path).relative_to(ROOT))


def artifact(path: str | Path, digest: str | None = None, **metadata) -> dict:
    resolved = rooted(path)
    return {"path": str(resolved.relative_to(ROOT)), "sha256": digest or sha(resolved), **metadata}


def policy_constraints(constraints: dict) -> tuple[dict, str | None, str]:
    policy = dict(constraints)
    period = policy.pop("clock_period_ns", None)
    return policy, period, canonical_sha(policy)


def point_from_opensta_receipt(path: str | Path) -> tuple[dict, dict]:
    receipt = load_json(rooted(path))
    ref_constraints = receipt["constraints"]
    policy, reference_period, policy_sha = policy_constraints(ref_constraints)
    metrics = receipt["metrics"]
    verify = receipt.get("verification", {})
    timing_data = verify.get("timing_data") or receipt.get("reference", {}).get("timing_data") or {}
    return {
        "timing_policy": policy,
        "timing_policy_sha256": policy_sha,
        "reference_clock_period_ns": reference_period,
        "minimum_period_ns": metrics.get("estimated_min_period_ns"),
        "operating_period_ns": metrics.get("operating_period_ns"),
        "setup_slack_ns": metrics.get("verified_setup_slack_ns"),
        "hold_slack_ns": metrics.get("verified_hold_slack_ns"),
        "electrical_violations": {key: timing_data.get(key) for key in (
            "max_capacitance_violation_count", "max_slew_violation_count",
            "max_fanout_violation_count")},
        "physical_parasitics": bool(ref_constraints.get("extracted_parasitics", False)),
        "qualification_status": "qualified" if receipt.get("measurement_status") == "measured" else receipt.get("measurement_status"),
        "timing_receipt": artifact(path),
        "period_role": "reference_clock_used_to_derive_candidate_minimum_period",
    }, receipt


def preferences(candidates: list[dict]) -> dict:
    objectives = {
        "mapped_area_library_units": ("mapped_area_library_units_after_buffer_repair", "min"),
        "minimum_period_ns": ("minimum_period_ns", "min"),
        "mean_latency_ns": ("mean_latency_ns", "min"),
        "mean_initiation_interval_cycles": ("mean_initiation_interval_cycles", "min"),
        "mean_sustained_operations_per_second": ("mean_sustained_operations_per_second", "max"),
    }
    output = {}
    for objective, (field, direction) in objectives.items():
        left, right = candidates
        a = left["performance"][field]
        b = right["performance"][field]
        if a == b:
            preferred = None
        elif (a < b) == (direction == "min"):
            preferred = left["candidate_id"]
        else:
            preferred = right["candidate_id"]
        output[objective] = {
            "direction": "lower_is_better" if direction == "min" else "higher_is_better",
            "candidate_values": {left["candidate_id"]: a, right["candidate_id"]: b},
            "preferred_candidate_id": preferred,
            "tie": preferred is None,
        }
    return output


def pareto_ids(candidates: list[dict]) -> list[str]:
    # Keep the actual area, minimum-period, end-to-end latency and throughput
    # objectives visible. No arbitrary weighted scalar is produced.
    dimensions = [
        ("mapped_area_library_units_after_buffer_repair", "min"),
        ("minimum_period_ns", "min"),
        ("mean_latency_ns", "min"),
        ("mean_sustained_operations_per_second", "max"),
    ]
    result = []
    for candidate in candidates:
        dominated = False
        for other in candidates:
            if other is candidate:
                continue
            values = []
            for field, direction in dimensions:
                a = other["performance"][field]
                b = candidate["performance"][field]
                values.append(a <= b if direction == "min" else a >= b)
            strict = any(
                other["performance"][field] != candidate["performance"][field]
                for field, _ in dimensions
            )
            if all(values) and strict:
                dominated = True
                break
        if not dominated:
            result.append(candidate["candidate_id"])
    return result


def finalize_pair(pair_id: str, tier: str, spec_id: str, spec: dict,
                  candidates: list[dict], family_group: str, description: str,
                  training_note: str) -> dict:
    spec_hash = canonical_sha(spec)
    for row in candidates:
        row["functional_contract_id"] = spec_id
        row["functional_contract_sha256"] = spec_hash
    if len({row["technology"]["library_sha256"] for row in candidates}) != 1:
        raise ValueError(f"Technology mismatch in {pair_id}")
    if len({row["timing"]["timing_policy_sha256"] for row in candidates}) != 1:
        raise ValueError(f"Timing policy mismatch in {pair_id}")
    if len({row["timing"]["reference_clock_period_ns"] for row in candidates}) != 1:
        raise ValueError(f"Reference timing target mismatch in {pair_id}")
    if len({row["functional_contract_sha256"] for row in candidates}) != 1:
        raise ValueError(f"Functional contract mismatch in {pair_id}")
    return {
        "schema_version": "monolith-verified-architecture-comparison-v1",
        "comparison_id": pair_id,
        "provenance_tier": tier,
        "source_family_identity": sorted({row["source_family"] for row in candidates}),
        "family_split_group": family_group,
        "data_split": "deferred_family_holdout",
        "functional_contract": {
            "contract_id": spec_id,
            "sha256": spec_hash,
            "definition": spec,
        },
        "technology": candidates[0]["technology"],
        "timing_comparison_policy": {
            "policy_sha256": candidates[0]["timing"]["timing_policy_sha256"],
            "reference_clock_period_ns": candidates[0]["timing"]["reference_clock_period_ns"],
            "candidate_operating_periods_are_derived_separately": True,
            "description": "Same library, IO assumptions, load, uncertainty, reset policy and wire-load model; each design receives its own valid operating period after min-period derivation.",
        },
        "candidates": candidates,
        "objective_preferences": preferences(candidates),
        "pareto_front_area_period_latency_throughput": pareto_ids(candidates),
        "performance_is_not_scalarized": True,
        "comparison_status": "qualified_same_spec_comparison",
        "label_eligible": True,
        "training_eligible": False,
        "training_exclusion_reason": training_note,
        "scope": description,
    }


def bg_candidate(outcome_path: Path, ii_records: dict, behavioral_artifact: dict,
                 family_id: str, graph_artifact: dict) -> dict:
    outcome = load_json(outcome_path)
    top = outcome["source"]["top"]
    metrics = outcome["ppa_outcome"]
    ii = ii_records[top]
    mean_latency = float(ii["mean_latency_cycles"])
    mean_ii = float(ii["mean_initiation_interval_cycles"])
    timing_path = outcome["timing"]["receipt"]
    timing, receipt = point_from_opensta_receipt(timing_path)
    if timing["qualification_status"] != "qualified":
        raise ValueError(f"Timing not qualified for {top}")
    proof = outcome["verification"]["source_to_final_mapped_bounded_equivalence"]
    simulation = outcome["verification"]["shared_upstream_behavioral_test"]
    source = outcome["source"]
    return {
        "candidate_id": outcome["record_id"],
        "architecture_name": top,
        "architecture_fingerprint": outcome["architecture_graph"]["sha256"],
        "source_family": family_id,
        "source_commit": source["commit"],
        "repository": source["repository"],
        "license_spdx": source["license"],
        "source_manifest": artifact(source["manifest_path"], source["manifest_sha256"]),
        "rtl_source_hashes": source["source_files"],
        "graph_reference": graph_artifact,
        "outcome_artifact": artifact(outcome_path),
        "performance": {
            "mapped_area_library_units_after_buffer_repair": metrics["mapped_cell_area_library_units_after_repair"],
            "minimum_period_ns": timing["minimum_period_ns"],
            "operating_period_ns": timing["operating_period_ns"],
            "mean_latency_cycles": mean_latency,
            "mean_latency_ns": mean_latency * timing["operating_period_ns"],
            "mean_initiation_interval_cycles": mean_ii,
            "mean_sustained_operations_per_second": 1e9 / (mean_ii * timing["operating_period_ns"]),
            "transaction_count": ii["transactions"],
            "power_watts": None,
        },
        "technology": {"name": "Nangate45 typical", "library_sha256": sha(LIBERTY),
                       "library_artifact": artifact(LIBERTY)},
        "timing": timing,
        "verification": {
            "source_to_mapped": {
                "status": proof["status"],
                "scope": proof["scope"],
                "receipt": artifact(proof["log"], proof["log_sha256"], kind="bounded_source_to_final_mapping_proof"),
            },
            "functional_simulation": {
                "status": simulation["status"],
                "scope": "14 finite upstream-derived arithmetic and repeated-transaction checks, plus an independent Python golden-file check; reset at initialization.",
                "receipt": behavioral_artifact,
            },
            "initiation_interval_measurement": artifact(
                TRACK / "source-expansion/bgordeev-int8-matmul-ii-outcomes-v1/result.json"),
        },
        "provenance_tier": "A_authentic_open_source_same_spec_architecture_pair",
        "pair_result_eligible": True,
    }


def build_bg() -> dict:
    pair = load_json(BG_PAIR)
    ii = load_json(BG_II)
    if pair["status"] != "qualified_same_spec_pair" or ii["status"] != "passed":
        raise ValueError("Bgordeev pair or measured initiation-interval receipt is not passing")
    behavior = artifact(pair["shared_behavioral_test"])
    candidates = []
    root = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/bgordeev-int8-matmul-source-outcomes-v2"
    for key in ("sequential", "systolic"):
        ref = pair["alternatives"][key]
        outcome_path = rooted(ref["record_path"])
        outcome = load_json(outcome_path)
        graph_ref = artifact(outcome["architecture_graph"]["path"], outcome["architecture_graph"]["sha256"], kind="yosys_hierarchical_graph")
        top = outcome["source"]["top"]
        candidate = bg_candidate(outcome_path, ii["records"], behavior,
                                 outcome["source"]["family"], graph_ref)
        candidates.append(candidate)
    specification = pair["specification"]
    spec = {
        "operation": specification["operation"],
        "matrix_size": specification["matrix_size"],
        "data_width_bits": 8,
        "accumulator_width_bits": specification["accumulator_width"],
        "interface": specification["interface"],
        "transaction_order": "one output matrix per accepted start; row-major result",
    }
    return finalize_pair(
        pair["pair_id"], "A_authentic_open_source_same_spec_architecture_pair",
        specification.get("contract_id", "int8-signed-matmul-N4-acc32-single-start-done"),
        spec, candidates, "bgordeev_int8_matmul",
        "Pinned MIT N=4 signed-INT8 matrix multiplication with INT32 accumulation. Both designs passed finite repeated-transaction checks, bounded reset-initialized source-to-final mapping SAT, and clean matched Nangate45 pre-layout timing.",
        "Only one pair from this family is available; no training/validation split may place sibling architectures in separate partitions.")


def build_pico() -> dict:
    result = load_json(PICO_RESULT)
    if result["status"] != "passed":
        raise ValueError("PicoRV32 pair behavioral qualification did not pass")
    rows = {row["design_id"]: row for row in map(json.loads, OUTCOMES.read_text().splitlines()) if row.get("design_id")}
    graph_manifest = load_json(SOURCE_GRAPH_MANIFEST)
    candidates = []
    names = {
        "shared": "picorv32__picorv32_pcpi_mul",
        "fast": "picorv32__picorv32_pcpi_fast_mul",
    }
    for key, design_id in names.items():
        row = rows[design_id]
        proof_path = row["verification"]["source_to_mapped_proof_receipt"]
        proof_hash = row["verification"]["source_to_mapped_proof_receipt_sha256"]
        proof_data = load_json(rooted(proof_path))
        timing_path = result["timing"][key]["timing_result_path"]
        timing, _ = point_from_opensta_receipt(timing_path)
        behavior = artifact(PICO_RESULT)
        timing["qualification_status"] = "qualified"
        timing["electrical_violations"] = result["timing"][key]["electrical_violations"]
        graph_id = row["graph_record_id"]
        graph_ref = {
            "kind": "source_graph_corpus_record",
            "corpus_path": str(SOURCE_GRAPHS.relative_to(ROOT)),
            "corpus_sha256": graph_manifest["corpus_sha256"],
            "record_id": graph_id,
        }
        performance = result["measured_transaction_behavior"][key]
        timing_point = result["timing"][key]
        candidates.append({
            "candidate_id": design_id,
            "architecture_name": "shared iterative multiplier" if key == "shared" else "fast pipelined multiplier",
            "architecture_fingerprint": graph_id,
            "source_family": row["source_family"],
            "source_commit": row["source_commit"],
            "repository": row["repository"],
            "license_spdx": row["license_spdx"],
            "source_manifest": artifact(row["source_manifest"], row["source_manifest_sha256"]),
            "rtl_source_hashes": row["source_file_hashes"],
            "graph_reference": graph_ref,
            "outcome_artifact": artifact(OUTCOMES),
            "performance": {
                "mapped_area_library_units_after_buffer_repair": row["ppa_outcome"]["area_library_units_after_buffer_repair"],
                "minimum_period_ns": timing_point["minimum_period_ns"],
                "operating_period_ns": timing_point["operating_period_ns"],
                "mean_latency_cycles": performance["latency_cycles"]["mean"],
                "mean_latency_ns": performance["latency_cycles"]["mean"] * timing_point["operating_period_ns"],
                "mean_initiation_interval_cycles": performance["initiation_interval_cycles"]["mean"],
                "mean_sustained_operations_per_second": 1e9 / (
                    performance["initiation_interval_cycles"]["mean"] * timing_point["operating_period_ns"]),
                "transaction_count": performance["transaction_count"],
                "power_watts": None,
            },
            "technology": {"name": "Nangate45 typical", "library_sha256": row["synthesis"]["technology_library_sha256"],
                           "library_artifact": artifact(row["synthesis"]["technology_library"])},
            "timing": timing,
            "verification": {
                "source_to_mapped": {
                    "status": row["verification"]["status"],
                    "scope": row["verification"]["scope"],
                    "receipt": artifact(proof_path, proof_hash, kind="bounded_source_to_mapped_mapping_proof"),
                },
                "functional_simulation": {
                    "status": result["status"],
                    "scope": result["simulation"]["claim_limit"],
                    "receipt": behavior,
                },
            },
            "provenance_tier": "A_authentic_open_source_same_spec_architecture_pair",
            "pair_result_eligible": True,
        })
    return finalize_pair(
        "picorv32__pcpi_shared_vs_fast_multiplier",
        "A_authentic_open_source_same_spec_architecture_pair",
        result["functional_contract"]["contract_id"],
        {"operation": "RV32M multiply subset", "operations": ["MUL", "MULH", "MULHSU", "MULHU"],
         "operand_width_bits": 32, "result_width_bits": 32, "interface": "Pico Co-Processor Interface (PCPI)"},
        candidates, "picorv32",
        "Same pinned PicoRV32 source file and PCPI contract. Both implementations pass 512 deterministic signed/unsigned RV32M vector checks per architecture with stable-valid-until-ready requests, and each has a passing bounded source-to-map proof and clean Nangate45 timing.",
        "Only one pair from this family is available; no training/validation split may place sibling architectures in separate partitions.")


def build_generated() -> dict:
    parent = load_json(GENERATED)
    candidates_by_fingerprint = {row["candidate_fingerprint"]: row for row in parent["records"]}
    comparison = parent["matched_pair_comparison"]
    ids = [comparison["uniform_candidate"], comparison["decoder_candidate"]]
    parent_hash = sha(GENERATED)
    candidates = []
    for idx, fingerprint in enumerate(ids):
        row = candidates_by_fingerprint[fingerprint]
        hw = row["hardware_outcome"]
        timings = [item for item in row["evidence"] if item["path"].endswith("/timing/verification/result.json")]
        if not timings:
            raise ValueError(f"Generated candidate has no final OpenSTA receipt: {fingerprint}")
        timing_path = timings[0]["path"]
        timing_result = load_json(rooted(timing_path))
        raw_constraints = timing_result["specification"]["constraints"]
        policy, per_candidate_period, policy_hash = policy_constraints(raw_constraints)
        timing_data = timing_result["timing_data"]
        performance = {
            "mapped_area_library_units_after_buffer_repair": hw["mapped_area_library_units_after_buffer_repair"],
            "minimum_period_ns": hw["estimated_min_period_ns"],
            "operating_period_ns": hw["operating_period_ns"],
            "mean_latency_cycles": hw["latency_cycles"],
            "mean_latency_ns": hw["latency_ns_derived"],
            "mean_initiation_interval_cycles": hw["observed_initiation_interval_cycles"],
            "mean_sustained_operations_per_second": hw["throughput_matrices_per_second_derived"],
            "transaction_count": row["verification"]["finite_simulation"].get("transactions"),
            "power_watts": None,
        }
        artifacts = [artifact(item["path"], item["sha256"]) for item in row["evidence"]]
        graph_file = next(item for item in row["evidence"] if item["path"].endswith("/compile/architecture.json"))
        rtl_file = next(item for item in row["evidence"] if item["path"].endswith("/compile/architecture.v"))
        source_family = "monolith_generated_n2_seed23"
        candidate = {
            "candidate_id": fingerprint,
            "architecture_name": row["search_policy"],
            "architecture_fingerprint": fingerprint,
            "source_family": source_family,
            "source_commit": None,
            "repository": "Monolith generated descendant; excluded from authentic-source tier",
            "license_spdx": None,
            "source_manifest": artifact(GENERATED, parent_hash, kind="parent_generated_outcome_dataset"),
            "rtl_source_hashes": [
                {"path": rtl_file["path"], "sha256": rtl_file["sha256"]},
                {"path": next(item["path"] for item in row["evidence"] if item["path"].endswith("/compile/primitives.v")),
                 "sha256": row["primitive_sha256"]},
            ],
            "graph_reference": {
                "kind": "generated_architecture_graph_in_parent_dataset",
                "parent_dataset_path": str(GENERATED.relative_to(ROOT)),
                "parent_dataset_sha256": parent_hash,
                "json_pointer": f"/records/{parent['records'].index(row)}/architecture_graph",
                "graph_fingerprint": graph_file["sha256"],
                "graph_artifact": artifact(graph_file["path"], graph_file["sha256"]),
            },
            "outcome_artifact": artifact(GENERATED, parent_hash),
            "performance": performance,
            "technology": {"name": hw["technology"], "library_sha256": hw["technology_library_sha256"],
                           "library_artifact": artifact(next(item["path"] for item in row["evidence"]
                                                             if item["path"].endswith("NangateOpenCellLibrary_typical.lib")))},
            "timing": {
                "timing_policy": policy,
                "timing_policy_sha256": policy_hash,
                "reference_clock_period_ns": None,
                "candidate_recheck_period_ns": per_candidate_period,
                "minimum_period_ns": hw["estimated_min_period_ns"],
                "operating_period_ns": hw["operating_period_ns"],
                "setup_slack_ns": hw["verified_setup_slack_ns"],
                "hold_slack_ns": hw["verified_hold_slack_ns"],
                "electrical_violations": {
                    "max_capacitance_violation_count": hw["max_capacitance_violation_count"],
                    "max_slew_violation_count": hw["max_slew_violation_count"],
                    "max_fanout_violation_count": hw["max_fanout_violation_count"],
                },
                "physical_parasitics": hw["extracted_parasitics"],
                "qualification_status": "qualified",
                "timing_receipt": artifact(timing_path),
                "period_role": "candidate_operating_point_recheck",
            },
            "verification": {
                "bounded_multi_transaction_formal": row["verification"]["bounded_multi_transaction_formal"]["status"],
                "finite_simulation": row["verification"]["finite_simulation"]["status"],
                "mapped_netlist_repair_equivalence": row["verification"]["mapped_netlist_buffer_repair_equivalence"]["status"],
                "evidence_artifacts": artifacts,
                "scope": row["verification"]["bounded_multi_transaction_formal"]["claim_limit"],
            },
            "provenance_tier": "D_verified_generated_descendant_diagnostic_only",
            "pair_result_eligible": True,
        }
        candidates.append(candidate)
    spec = {
        "operation": "N=2 signed8/acc32 matrix accelerator",
        "matrix_size": 2,
        "input_width_bits": 8,
        "accumulator_width_bits": 32,
        "compiler_variant": candidates_by_fingerprint[ids[0]]["compiler_variant"],
        "compiler_variant_shared": candidates_by_fingerprint[ids[1]]["compiler_variant"],
        "latency_contract": "same 9-cycle output latency in the qualification bench",
        "initiation_interval_cycles": 11,
    }
    return finalize_pair(
        "generated_n2_uniform_vs_typed_decoder_seed23",
        "D_verified_generated_descendant_diagnostic_only",
        "monolith-n2-signed-int8-acc32-v1", spec, candidates,
        "monolith_generated_n2_seed23",
        "Verified generated N=2 candidates, retained only as a separate diagnostic provenance tier. Their policy proposal/evaluation budgets were not matched, so this is not a search-policy win.",
        "Generated descendants are excluded from authentic-source learning and this single N=2 task family cannot establish policy generalization.")


def main() -> None:
    if DATASET.exists() and any(DATASET.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing comparison dataset: {DATASET}")
    DATASET.mkdir(parents=True, exist_ok=True)
    records = [build_bg(), build_pico(), build_generated()]
    records_path = DATASET / "comparisons.jsonl"
    payload = "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in records)
    records_path.write_text(payload)
    summary = {
        "dataset_id": "verified-architecture-comparisons-v1",
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "status": "complete",
        "record_count": len(records),
        "authentic_pair_count": sum(row["provenance_tier"].startswith("A_") for row in records),
        "generated_diagnostic_pair_count": sum(row["provenance_tier"].startswith("D_") for row in records),
        "authentic_source_family_count": len({family for row in records if row["provenance_tier"].startswith("A_") for family in row["source_family_identity"]}),
        "authentic_comparison_ids": [row["comparison_id"] for row in records if row["provenance_tier"].startswith("A_")],
        "generated_comparison_ids": [row["comparison_id"] for row in records if row["provenance_tier"].startswith("D_")],
        "training_ready": False,
        "training_readiness_reason": "Two authentic pair labels across two held-out source families do not provide independent train, validation, and held-out-family evaluation groups. Generated descendants remain in a separate tier.",
        "training_split_policy": "Family-level group is the split unit; all variants from a source family remain together. Current pairs are deferred rather than randomly split.",
        "pareto_labels_preserve_objectives": True,
        "physical_or_silicon_ppa_claims": False,
        "no_power_labels": True,
        "reproduction_command": "python3 runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v1.py && python3 runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v1.py",
    }
    (DATASET / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    source_graph_manifest = load_json(SOURCE_GRAPH_MANIFEST)
    manifest = {
        "dataset_id": summary["dataset_id"],
        "schema_version": summary["schema_version"],
        "records_path": str(records_path.relative_to(ROOT)),
        "records_sha256": sha(records_path),
        "summary_path": str((DATASET / "summary.json").relative_to(ROOT)),
        "summary_sha256": sha(DATASET / "summary.json"),
        "record_count": len(records),
        "builder_path": "runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v1.py",
        "builder_sha256": sha(Path(__file__)),
        "parent_artifacts": [
            artifact(OUTCOMES), artifact(SOURCE_GRAPHS), artifact(SOURCE_GRAPH_MANIFEST),
            artifact(PICO_RESULT), artifact(BG_PAIR), artifact(BG_II), artifact(GENERATED),
        ],
        "source_graph_corpus_sha256": source_graph_manifest["corpus_sha256"],
    }
    (DATASET / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
