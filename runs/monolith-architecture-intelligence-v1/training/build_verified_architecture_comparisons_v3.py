#!/usr/bin/env python3
"""Build comparison dataset v3 with the TMS versus Bgordeev sequential pair."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
DATASET = TRACK / "dataset/verified-architecture-comparisons-v3"
TRIPLE_SIM = TRACK / "source-expansion/tms-bgordeev-cross-pair-v1/shared-workload-triple-simulation-v2/result.json"
TRIPLE_SCRIPT = TRACK / "training/qualify_tms_bgordeev_n4_triple_v2.py"
TRIPLE_TEMPLATE = TRACK / "source-expansion/tms-bgordeev-cross-pair-v1/tb_tms_bgordeev_n4_triple_match.sv"
TRIPLE_DERIVED = TRACK / "source-expansion/tms-bgordeev-cross-pair-v1/shared-workload-triple-simulation-v2/tb_tms_bgordeev_n4_triple_match_drain.sv"
sys.path.insert(0, str(TRACK / "training"))
import build_verified_architecture_comparisons_v1 as base  # noqa: E402
import build_verified_architecture_comparisons_v2 as v2  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")


def build_tms_vs_sequential() -> dict:
    source_pair = base.build_bg()
    seq = copy.deepcopy(next(row for row in source_pair["candidates"]
                             if row["candidate_id"] == "bgordeev_int8_matmul__sequential_matmul__N4"))
    tms = v2.tms_candidate()
    behavior = base.load_json(TRIPLE_SIM)
    shared_ref = base.artifact(TRIPLE_SIM)
    scope = "Eight common N=4 matrix transactions in [0,127], tested against the same independent dot-product oracle. TMS latency 10 cycles at safe II 12; Bgordeev sequential latency 81 cycles at its measured safe II 82."
    for candidate in (tms, seq):
        candidate["family_split_group"] = "matmul_n4"
        v2.normalized_timing(candidate)
        candidate["verification"]["functional_simulation"] = {
            "status": behavior["status"], "scope": scope, "receipt": shared_ref,
        }
        candidate["performance"]["transaction_count"] = 8
    spec = {
        "operation": "C=A*B matrix multiplication",
        "matrix_size": 4,
        "input_width_bits": 8,
        "input_domain": "All 16 elements of each input matrix are integers in [0,127].",
        "accumulator_width_bits": 32,
        "output_order": "Row-major 4x4 result matrix.",
        "transaction_semantics": "One input matrix pair produces one output matrix; candidate-specific start/valid and completion signals are recorded separately.",
        "arithmetic_note": "For inputs in [0,127], TMS unsigned and Bgordeev signed 8-bit implementations have identical operand values and products.",
    }
    return base.finalize_pair(
        "tms_n4_systolic_vs_bgordeev_n4_sequential__nonnegative_int8",
        "A_authentic_open_source_same_spec_architecture_pair",
        "matmul-n4-nonnegative-int8-acc32-v1", spec, [tms, seq],
        "matmul_n4",
        "Pinned MIT TMS and Bgordeev N=4 matrix multiplier alternatives measured against one shared nonnegative 8-bit contract. Eight common inputs pass on both candidates against an independent golden calculation; repeated latency/interval measurements, bounded source-to-map proofs, and clean same-library Nangate45 timing receipts are linked.",
        "This pair shares the N=4 matmul workload group with two other comparisons among the same three candidates. Keep the full group together; never count its pairwise rows as independent workload families.")


def main() -> None:
    if DATASET.exists() and any(DATASET.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing comparison dataset: {DATASET}")
    if base.load_json(TRIPLE_SIM)["status"] != "passed":
        raise ValueError("The triple shared-workload simulation has not passed")
    DATASET.mkdir(parents=True)
    bg_pair = base.build_bg()
    bg_pair["family_split_group"] = "matmul_n4"
    matrix_cross = v2.build_cross_pair()
    records = [bg_pair, base.build_pico(), base.build_generated(), matrix_cross, build_tms_vs_sequential()]
    records_path = DATASET / "comparisons.jsonl"
    records_path.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in records))
    authentic = [row for row in records if row["provenance_tier"].startswith("A_")]
    families = sorted({family for row in authentic for family in row["source_family_identity"]})
    groups = sorted({row["family_split_group"] for row in authentic})
    summary = {
        "dataset_id": "verified-architecture-comparisons-v3",
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "status": "complete",
        "record_count": len(records),
        "authentic_pair_count": len(authentic),
        "generated_diagnostic_pair_count": sum(row["provenance_tier"].startswith("D_") for row in records),
        "authentic_source_family_count": len(families),
        "authentic_source_families": families,
        "authentic_functional_task_group_count": len(groups),
        "authentic_functional_task_groups": groups,
        "authentic_comparison_ids": [row["comparison_id"] for row in authentic],
        "generated_comparison_ids": [row["comparison_id"] for row in records if row["provenance_tier"].startswith("D_")],
        "distinct_authentic_architectures": 5,
        "training_ready": False,
        "training_readiness_reason": "Four authentic pair rows describe five unique architectures but only two functional task groups, with three pairwise comparisons sharing one N=4 matrix group. The ten-pair/five-family gate and independent train/validation/test family groups remain unmet.",
        "training_split_policy": "Family/task-group split; every alternative under a common functional task stays together. No random row split is allowed and no train/validation/test assignment is made at this data size.",
        "pareto_labels_preserve_objectives": True,
        "physical_or_silicon_ppa_claims": False,
        "no_power_labels": True,
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v3.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v1.py --dataset runs/monolith-architecture-intelligence-v1/dataset/verified-architecture-comparisons-v3",
    }
    summary_path = DATASET / "summary.json"
    write_json(summary_path, summary)
    parent_artifacts = [
        base.artifact(TRACK / "training/build_verified_architecture_comparisons_v1.py"),
        base.artifact(TRACK / "training/build_verified_architecture_comparisons_v2.py"),
        base.artifact(TRACK / "dataset/verified-architecture-comparisons-v2/manifest.json"),
        base.artifact(TRACK / "dataset/verified-architecture-comparisons-v2/summary.json"),
        base.artifact(TRACK / "dataset/source-architecture/graphs.jsonl"),
        base.artifact(TRACK / "dataset/source-architecture/manifest.json"),
        base.artifact(base.OUTCOMES), base.artifact(base.PICO_RESULT), base.artifact(base.BG_PAIR),
        base.artifact(base.BG_II), base.artifact(base.GENERATED),
        base.artifact(v2.TMS_OUTCOME), base.artifact(v2.TMS_QUALIFICATION), base.artifact(v2.CROSS_SIM),
        base.artifact(TRIPLE_SIM), base.artifact(TRIPLE_SCRIPT), base.artifact(TRIPLE_TEMPLATE),
        base.artifact(TRIPLE_DERIVED), base.artifact(v2.TMS_IISWEEP_SCRIPT),
        base.artifact(v2.CROSS_SIM_SCRIPT), base.artifact(v2.CROSS_TB), base.artifact(v2.LIBERTY),
    ]
    manifest = {
        "dataset_id": summary["dataset_id"], "schema_version": summary["schema_version"],
        "records_path": str(records_path.relative_to(ROOT)), "records_sha256": sha(records_path),
        "summary_path": str(summary_path.relative_to(ROOT)), "summary_sha256": sha(summary_path),
        "record_count": len(records), "builder_path": str(Path(__file__).relative_to(ROOT)),
        "builder_sha256": sha(Path(__file__)), "parent_artifacts": parent_artifacts,
    }
    write_json(DATASET / "manifest.json", manifest)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
