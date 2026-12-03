#!/usr/bin/env python3
"""Prepare authentic v8 graph-pair inputs and record the hard MPS device gate."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
DATASET = TRACK / "dataset/verified-architecture-comparisons-v8"
OUT = TRACK / "training/ppa-ranker-v8-preflight-v1"
SELECTED_PAIR = "alexforencich_dsp__picorv32__u32_mul_low_mod32"
sys.path.insert(0, str(ROOT))

from monolith.architecture_extraction import extract_observed_architecture  # noqa: E402
from monolith.architecture_graph import validate_architecture  # noqa: E402
from graph_ir import normalize_record  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rooted(reference: str) -> Path:
    path = Path(reference)
    path = path if path.is_absolute() else ROOT / path
    path = path.resolve()
    path.relative_to(ROOT)
    return path


def check_ref(ref: dict[str, str]) -> Path:
    path = rooted(ref["path"])
    if not path.is_file() or sha(path) != ref["sha256"]:
        raise ValueError(f"Missing or altered input artifact: {path}")
    return path


def save(path: Path, value: dict) -> None:
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != payload:
            raise FileExistsError(f"Refusing to overwrite an existing preflight artifact: {path}")
    else:
        path.write_text(payload)


def main() -> None:
    summary = json.loads((DATASET / "summary.json").read_text())
    quality = json.loads((DATASET / "quality-audit-depth-v2.json").read_text())
    if summary["training_ready"] is not False or quality["status"] != "passed_with_quarantine":
        raise ValueError("The v8 response-depth gate is missing or unexpectedly open")
    pairs = [json.loads(line) for line in (DATASET / "comparisons.jsonl").read_text().splitlines() if line.strip()]
    pair = next((row for row in pairs if row["comparison_id"] == SELECTED_PAIR), None)
    if pair is None or not pair["provenance_tier"].startswith("A_") or not pair["label_eligible"]:
        raise ValueError("Selected smoke pair is not an admitted authentic comparison")
    graph_inputs = []
    graph_receipts = []
    for candidate in pair["candidates"]:
        graph_ref = candidate["graph_reference"]
        if graph_ref["kind"] != "yosys_hierarchical_graph":
            raise ValueError("The diagnostic requires a pinned authentic RTL hierarchy")
        hierarchy_path = check_ref(graph_ref)
        manifest_path = check_ref(candidate["source_manifest"])
        manifest = json.loads(manifest_path.read_text())
        if manifest["top"] not in json.loads(hierarchy_path.read_text())["modules"]:
            raise ValueError("Pinned hierarchy lacks its source top")
        files = []
        for item in manifest["files"]:
            path = check_ref(item)
            files.append({"path": str(path), "sha256": item["sha256"]})
        design = {
            "design_id": candidate["candidate_id"],
            "family": candidate["source_family"],
            "source_repository": manifest["repository"],
            "source_commit": manifest["source_commit"],
            "license_spdx": manifest["license_spdx"],
            "top": manifest["top"],
            "source_files": files,
            "hierarchical_json": str(hierarchy_path),
            "authentic_source": True,
            "augmentation": False,
            "training_eligible": False,
        }
        raw = extract_observed_architecture(design, elaboration={"hierarchical_json": str(hierarchy_path)})
        checked = validate_architecture(raw)
        if not checked["valid"] or checked["executable"]:
            raise ValueError(f"Observed source graph failed structural checks: {candidate['candidate_id']}")
        raw["split"] = "train"  # one-pair diagnostic only; not a held-out evaluation split
        normalized = normalize_record(raw, graph_ref["path"], split_override="train")
        if normalized["measurement_labels"] or normalized["provenance"]["design_id"] != candidate["candidate_id"]:
            raise ValueError("Graph normalization introduced labels or changed source identity")
        graph_inputs.append(normalized)
        graph_receipts.append({
            "candidate_id": candidate["candidate_id"],
            "source_family": candidate["source_family"],
            "source_manifest": candidate["source_manifest"],
            "hierarchy": graph_ref,
            "record_id": normalized["record_id"],
            "node_count": len(normalized["nodes"]),
            "edge_count": len(normalized["edges"]),
            "group_count": len(normalized["groups"]),
        })
    if len({record["record_id"] for record in graph_inputs}) != 2:
        raise ValueError("Candidate graph IDs are not unique")
    mps_built = torch.backends.mps.is_built()
    mps_available = torch.backends.mps.is_available()
    OUT.mkdir(parents=True, exist_ok=True)
    for item, record in zip(graph_receipts, graph_inputs):
        path = OUT / (item["source_family"] + "-graph.json")
        save(path, record)
        item["normalized_graph"] = {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}
    result = {
        "schema_version": "monolith-pairwise-ranker-v8-preflight-v1",
        "status": "inputs_ready_mps_available" if mps_available else "blocked_mps_unavailable",
        "comparison_id": SELECTED_PAIR,
        "dataset_manifest_sha256": sha(DATASET / "manifest.json"),
        "dataset_depth_quality_audit_sha256": sha(DATASET / "quality-audit-depth-v2.json"),
        "authentic_pair_count": summary["authentic_pair_count"],
        "independent_task_group_count": summary["authentic_functional_task_group_count"],
        "training_gate_passed": False,
        "candidate_graphs": graph_receipts,
        "device": {
            "requested": "mps",
            "selected": "mps" if mps_available else None,
            "mps_built": mps_built,
            "mps_available": mps_available,
            "cpu_fallback_used": False,
            "machine": platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "optimizer_updates": 0,
        "checkpoint_written": False,
        "training_started": False,
        "claim_limit": "Graphs are deterministic model views of pinned authentic RTL hierarchies. This preflight performs no neural training and gives no ranking, MPS speedup, or generalization result.",
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/prepare_pairwise_ranker_v8.py",
    }
    save(OUT / "result.json", result)
    print(json.dumps({"status": result["status"], "candidate_graphs": graph_receipts,
                      "device": result["device"], "optimizer_updates": 0}, indent=2))


if __name__ == "__main__":
    main()
