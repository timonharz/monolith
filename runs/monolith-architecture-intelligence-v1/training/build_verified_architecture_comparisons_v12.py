#!/usr/bin/env python3
"""Supersede v11 with exact FIFO parameter provenance; preserve all PPA labels."""

from __future__ import annotations

import json
from pathlib import Path

from build_verified_architecture_comparisons_v10 import json_text, ref, save, sha


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-architecture-comparisons-v11"
OUT = RUN / "dataset/verified-architecture-comparisons-v12"
BUILDER = Path(__file__).resolve()
QUALIFIERS = {
    "pulp_common_cells__generic_vs_fifo_v3__32x8":
        RUN / "source-expansion/pulp-fifo-pair-v1/qualification-v2/result.json",
    "zprize__pulp__fifo_32x1":
        RUN / "source-expansion/zprize-pulp-fifo-d1-v1/qualification-v2/result.json",
}
NAME_BY_CANDIDATE = {
    "pulp_common_cells__fifo_generic_32x8": "generic",
    "pulp_common_cells__fifo_v3_32x8": "v3",
    "zprize_fpga_ntt__fifo_32x1": "zprize",
    "pulp_common_cells_in_cva6__fifo_32x1": "pulp",
}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    parent = [json.loads(line) for line in (PARENT / "comparisons.jsonl").read_text().splitlines() if line.strip()]
    if len(parent) != 6 or sum(row["provenance_tier"].startswith("A_") for row in parent) != 5:
        raise ValueError("Frozen v11 parent changed")
    rows = []
    for row in parent:
        if row["comparison_id"] not in QUALIFIERS:
            rows.append(row)
            continue
        qualification_path = QUALIFIERS[row["comparison_id"]]
        qualification = json.loads(qualification_path.read_text())
        if "exact-parameters-v2" not in qualification["protocol"]:
            raise ValueError("Corrected qualification is absent")
        amended = dict(row)
        amended["candidates"] = []
        for old in row["candidates"]:
            candidate = dict(old)
            name = NAME_BY_CANDIDATE[candidate["candidate_id"]]
            corrected_manifest = qualification["candidates"][name]["source_manifest"]
            if sha(ROOT / corrected_manifest["path"]) != corrected_manifest["sha256"]:
                raise ValueError(f"Corrected source manifest hash changed: {name}")
            candidate["source_manifest"] = corrected_manifest
            candidate["outcome_artifact"] = ref(qualification_path)
            candidate["source_manifest_correction"] = qualification["supersedes"]
            amended["candidates"].append(candidate)
        amended["qualification_parameter_correction"] = ref(qualification_path)
        if amended["comparison_id"] == "zprize__pulp__fifo_32x1":
            amended["pair_formal_equivalence"] = dict(amended["pair_formal_equivalence"])
            amended["pair_formal_equivalence"]["receipt"] = ref(qualification_path)
        rows.append(amended)
    records_path = OUT / "comparisons.jsonl"
    save(records_path, "".join(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for row in rows))
    quarantine_path = OUT / "quarantined-comparisons.jsonl"
    save(quarantine_path, (PARENT / "quarantined-comparisons.jsonl").read_text())
    inherited_summary = json.loads((PARENT / "summary.json").read_text())
    summary = dict(inherited_summary)
    summary["dataset_id"] = "verified-architecture-comparisons-v12"
    summary["status"] = "complete_with_corrected_fifo_parameter_provenance"
    summary["qualification_note"] = (
        "The two FIFO outcome rows retain all v11 proof, graph, area, timing, latency and throughput labels. "
        "Versioned qualification-v2 receipts correct module-specific parameter manifests; related FIFO "
        "depths still count as one independent task group."
    )
    summary["reproduction_command"] = (
        "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/correct_fifo_source_manifests_v1.py && "
        "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v12.py && "
        "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v1.py "
        "--dataset runs/monolith-architecture-intelligence-v1/dataset/verified-architecture-comparisons-v12"
    )
    summary_path = OUT / "summary.json"
    save(summary_path, json_text(summary))
    manifest = {
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "dataset_id": summary["dataset_id"],
        "builder_path": BUILDER.relative_to(ROOT).as_posix(), "builder_sha256": sha(BUILDER),
        "records_path": records_path.relative_to(ROOT).as_posix(), "records_sha256": sha(records_path),
        "summary_path": summary_path.relative_to(ROOT).as_posix(), "summary_sha256": sha(summary_path),
        "quarantine_path": quarantine_path.relative_to(ROOT).as_posix(), "quarantine_sha256": sha(quarantine_path),
        "record_count": len(rows),
        "parent_artifacts": [ref(PARENT / name) for name in ("manifest.json", "summary.json", "comparisons.jsonl", "quarantined-comparisons.jsonl")]
        + [ref(path) for path in QUALIFIERS.values()],
        "functional_task_group_rule": "v11 task and family split grouping is unchanged; only FIFO parameter provenance is corrected.",
    }
    save(OUT / "manifest.json", json_text(manifest))
    print(json.dumps({"dataset_id": summary["dataset_id"], "authentic_pair_count": summary["authentic_pair_count"],
                      "authentic_functional_task_group_count": summary["authentic_functional_task_group_count"],
                      "training_ready": summary["training_ready"]}, sort_keys=True))


if __name__ == "__main__":
    main()
