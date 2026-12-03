#!/usr/bin/env python3
"""Audit the additive v16 task-group correction against frozen v15 bytes."""

from __future__ import annotations

import json
from pathlib import Path

from build_verified_architecture_comparisons_v10 import save
from validate_verified_architecture_comparisons_v1 import check_artifact, rooted, sha


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-architecture-comparisons-v15"
DATASET = RUN / "dataset/verified-architecture-comparisons-v16"
TIER = "A_authentic_open_source_same_spec_architecture_pair"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    checks: list[dict] = []
    manifest = load(DATASET / "manifest.json")
    if (manifest["dataset_id"] != "verified-architecture-comparisons-v16" or
            sha(rooted(manifest["builder_path"])) != manifest["builder_sha256"]):
        raise ValueError("Wrong builder or dataset")
    for key in ("records", "summary", "quarantine"):
        if sha(rooted(manifest[f"{key}_path"])) != manifest[f"{key}_sha256"]:
            raise ValueError(f"Changed v16 {key} artifact")
    for reference in manifest["parent_artifacts"]:
        check_artifact(reference, f"parent:{reference['path']}", checks)
    if (DATASET / "comparisons.jsonl").read_bytes() != (PARENT / "comparisons.jsonl").read_bytes():
        raise ValueError("Comparison records changed during metadata correction")
    if (DATASET / "quarantined-comparisons.jsonl").read_bytes() != \
       (PARENT / "quarantined-comparisons.jsonl").read_bytes():
        raise ValueError("Quarantine records changed during metadata correction")
    parent_summary = load(PARENT / "summary.json")
    summary = load(DATASET / "summary.json")
    rows = [json.loads(line) for line in (DATASET / "comparisons.jsonl").read_text().splitlines()
            if line.strip()]
    authentic = [row for row in rows if row["provenance_tier"] == TIER]
    groups = sorted({row["functional_task_group"] for row in authentic})
    families = sorted({item["source_family"] for row in authentic for item in row["candidates"]})
    components: dict[str, list[str]] = {}
    for row in authentic:
        components.setdefault(row["source_family_task_connected_component"], []).append(row["comparison_id"])
    components = {key: sorted(value) for key, value in sorted(components.items())}
    if (len(rows) != 8 or len(authentic) != 7 or len(groups) != 5 or
            len(parent_summary["authentic_functional_task_groups"]) != 4 or
            parent_summary["authentic_functional_task_group_count"] != 5 or
            "u8_running_mac_mod256" in parent_summary["authentic_functional_task_groups"] or
            summary["authentic_functional_task_groups"] != groups or
            summary["authentic_functional_task_group_count"] != len(groups) or
            summary["authentic_source_families"] != families or
            summary["authentic_source_family_count"] != len(families) or
            summary["source_family_task_connected_components"] != components or
            summary["source_family_task_connected_component_count"] != len(components) or
            len(components) != 3 or summary["training_ready"] is not False):
        raise ValueError("Task group, family, component or training gate metadata inaccurate")
    changed = {key for key in set(parent_summary) | set(summary)
               if parent_summary.get(key) != summary.get(key)}
    allowed = {"dataset_id", "status", "authentic_functional_task_groups",
               "training_readiness_reason", "metadata_correction", "reproduction_command"}
    if changed != allowed:
        raise ValueError(f"Unexpected summary metadata differences: {changed ^ allowed}")
    if summary["metadata_correction"] != {
        "frozen_parent": "verified-architecture-comparisons-v15",
        "field": "authentic_functional_task_groups",
        "omitted_group": "u8_running_mac_mod256",
        "label_or_provenance_row_changed": False,
    }:
        raise ValueError("Metadata correction scope not accurately declared")
    generic = load(DATASET / "quality-audit.json")
    if (generic["status"] != "passed" or generic["checks_failed"] != 0 or
            generic["checks_passed"] != 251 or generic["authentic_pair_count"] != 7 or
            generic["training_ready"] is not False):
        raise ValueError("Generic 251-check dataset audit did not pass")
    audit = {
        "schema_version": "monolith-verified-architecture-comparison-quality-audit-v16",
        "status": "passed", "comparison_count": 8, "authentic_pair_count": 7,
        "functional_task_group_count": 5,
        "source_family_task_component_count": 3,
        "inherited_generic_checks": generic["checks_passed"],
        "new_checks_passed": len(checks), "checks_failed": 0,
        "training_ready": False, "checks": checks,
        "claim_limit": "Only v15 summary metadata was corrected: the MAC task group was missing from its four-item list despite a count of five. All comparison and quarantine rows are byte-identical. Seven authentic pairs span five task groups but only three leakage-free components; no new model training or learned-search claim follows.",
    }
    save(DATASET / "quality-audit-v16.json", json.dumps(audit, sort_keys=True,
                                                       indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: audit[key] for key in ("status", "comparison_count",
                      "authentic_pair_count", "functional_task_group_count",
                      "source_family_task_component_count", "new_checks_passed",
                      "training_ready")}, sort_keys=True))


if __name__ == "__main__":
    main()
