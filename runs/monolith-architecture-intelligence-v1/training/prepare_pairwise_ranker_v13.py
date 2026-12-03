#!/usr/bin/env python3
"""Prepare v13 popcount graphs and record data/MPS gates without training."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
DATASET = RUN / "dataset/verified-architecture-comparisons-v13"
OUT = RUN / "training/ppa-ranker-v13-preflight-v1"
PAIR_ID = "pulp_common_cells__ibex__u32_popcount"
ENCODER = RUN / "training/source-architecture-conditioned-pilot/checkpoint.pt"
sys.path.insert(0, str(ROOT))

from monolith.architecture_extraction import extract_observed_architecture  # noqa: E402
from monolith.architecture_graph import validate_architecture  # noqa: E402
from graph_ir import normalize_record  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_ref(reference: dict) -> Path:
    path = (ROOT / reference["path"]).resolve()
    path.relative_to(ROOT)
    if not path.is_file() or sha(path) != reference["sha256"]:
        raise ValueError(f"Missing or altered source evidence: {path}")
    return path


def save(path: Path, value: dict) -> None:
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != payload:
        raise FileExistsError(f"Refusing to overwrite changed preflight artifact: {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload)


def main() -> None:
    summary = json.loads((DATASET / "summary.json").read_text())
    quality = json.loads((DATASET / "quality-audit.json").read_text())
    focused = json.loads((DATASET / "quality-audit-v13.json").read_text())
    if quality["status"] != "passed" or focused["status"] != "passed":
        raise ValueError("Qualified v13 audits are required")
    if summary["training_ready"] or summary["source_family_task_connected_component_count"] != 2:
        raise ValueError("Unexpected v13 family-split data gate")
    rows = [json.loads(line) for line in (DATASET / "comparisons.jsonl").read_text().splitlines() if line.strip()]
    pair = next(row for row in rows if row["comparison_id"] == PAIR_ID)
    if pair["training_eligible"] or not pair["label_eligible"] or len(pair["candidates"]) != 2:
        raise ValueError("Selected popcount pair is not qualified for a no-training diagnostic")
    family_allowlist = frozenset(summary["authentic_source_families"])
    actual_families = frozenset(family for row in rows if row["provenance_tier"].startswith("A_")
                                for family in row["source_family_identity"])
    if family_allowlist != actual_families:
        raise ValueError("Explicit source-family allowlist differs from the qualified rows")
    OUT.mkdir(exist_ok=True)
    graph_receipts = []
    for candidate in pair["candidates"]:
        graph_ref = candidate["graph_reference"]
        if graph_ref["kind"] != "yosys_hierarchical_graph":
            raise ValueError("Expected a real-source hierarchical graph")
        hierarchy_path = check_ref(graph_ref)
        manifest_path = check_ref(candidate["source_manifest"])
        manifest = json.loads(manifest_path.read_text())
        if manifest["source_family"] != candidate["source_family"] or manifest["top"] not in json.loads(hierarchy_path.read_text())["modules"]:
            raise ValueError("Source family or top does not match pinned hierarchy")
        files = [{"path": str(check_ref(item)), "sha256": item["sha256"]} for item in manifest["files"]]
        design = {"design_id": candidate["candidate_id"], "family": candidate["source_family"],
                  "source_repository": manifest["repository"], "source_commit": manifest["source_commit"],
                  "license_spdx": manifest["license_spdx"], "top": manifest["top"],
                  "source_files": files, "hierarchical_json": str(hierarchy_path),
                  "authentic_source": True, "augmentation": False, "training_eligible": False}
        raw = extract_observed_architecture(design, elaboration={"hierarchical_json": str(hierarchy_path)})
        checked = validate_architecture(raw)
        if not checked["valid"] or checked["executable"]:
            raise ValueError("Observed authentic source graph failed structural validation")
        raw["split"] = "train"  # Diagnostic graph view only; no train/test allocation or optimization.
        if candidate["source_family"] == "pulp_common_cells_in_cva6":
            try:
                normalize_record(raw, graph_ref["path"], split_override="train")
            except ValueError as exc:
                if "Family is not admitted" not in str(exc):
                    raise
            else:
                raise ValueError("Frozen v1 family gate unexpectedly admitted the new PULP source")
        normalized = normalize_record(raw, graph_ref["path"], split_override="train",
                                      admitted_source_families=family_allowlist)
        if normalized["measurement_labels"] or normalized["provenance"]["design_id"] != candidate["candidate_id"]:
            raise ValueError("Normalization introduced a label or changed source identity")
        graph_path = OUT / (candidate["source_family"] + "-popcount-graph.json")
        save(graph_path, normalized)
        graph_receipts.append({"candidate_id": candidate["candidate_id"],
                               "source_family": candidate["source_family"],
                               "hierarchy": graph_ref, "source_manifest": candidate["source_manifest"],
                               "normalized_graph": {"path": graph_path.relative_to(ROOT).as_posix(),
                                                    "sha256": sha(graph_path)},
                               "record_id": normalized["record_id"],
                               "node_count": len(normalized["nodes"]),
                               "edge_count": len(normalized["edges"]),
                               "group_count": len(normalized["groups"])})
    if len({item["record_id"] for item in graph_receipts}) != 2:
        raise ValueError("Candidate normalized graph identities collide")
    if not ENCODER.is_file():
        raise FileNotFoundError(ENCODER)
    mps_built, mps_available = torch.backends.mps.is_built(), torch.backends.mps.is_available()
    data_ready = summary["authentic_pair_count"] >= 10 and summary["authentic_source_family_count"] >= 5 and \
        summary["authentic_functional_task_group_count"] >= 5 and \
        summary["source_family_task_connected_component_count"] >= 3
    if data_ready != summary["training_ready"]:
        raise ValueError("Deterministic data gate and dataset summary disagree")
    result = {"protocol": "monolith-pairwise-ranker-v13-no-training-preflight-v1",
              "status": "blocked_data_gate_and_mps_unavailable" if not mps_available else "blocked_data_gate",
              "comparison_id": PAIR_ID, "dataset_manifest_sha256": sha(DATASET / "manifest.json"),
              "dataset_quality_audit_sha256": sha(DATASET / "quality-audit.json"),
              "focused_quality_audit_sha256": sha(DATASET / "quality-audit-v13.json"),
              "authentic_pair_count": summary["authentic_pair_count"],
              "independent_task_group_count": summary["authentic_functional_task_group_count"],
              "leakage_free_component_count": summary["source_family_task_connected_component_count"],
              "training_gate_passed": False,
              "encoder_checkpoint": {"path": ENCODER.relative_to(ROOT).as_posix(), "sha256": sha(ENCODER)},
              "candidate_graphs": graph_receipts,
              "device": {"requested": "mps", "selected": None, "mps_built": mps_built,
                         "mps_available": mps_available, "cpu_fallback_used": False,
                         "machine": platform.machine(), "platform": platform.platform(),
                         "python": platform.python_version(), "torch": torch.__version__},
              "optimizer_updates": 0, "checkpoint_written": False, "training_started": False,
              "claim_limit": "This preflight only normalizes source graphs and checks data/device gates. It does not train a model or estimate ranking quality.",
              "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/prepare_pairwise_ranker_v13.py"}
    save(OUT / "result.json", result)
    print(json.dumps({"status": result["status"], "candidate_graphs": graph_receipts,
                      "data_gate": data_ready, "device": result["device"]}, sort_keys=True))


if __name__ == "__main__":
    main()
