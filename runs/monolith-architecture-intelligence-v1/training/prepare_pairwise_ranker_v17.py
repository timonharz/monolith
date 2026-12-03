#!/usr/bin/env python3
"""Normalize v17 register-file graphs and check data/MPS gates without training."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
DATASET = RUN / "dataset/verified-architecture-comparisons-v17"
PAIR = RUN / "source-expansion/cva6-ibex-register-file-pair-v1"
OUT = RUN / "training/ppa-ranker-v17-preflight-v1"
PAIR_ID = "cva6__ibex__rv32i_ff_register_file_32x32"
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


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    summary = json.loads((DATASET / "summary.json").read_text())
    generic = json.loads((DATASET / "quality-audit.json").read_text())
    focused = json.loads((DATASET / "quality-audit-v17.json").read_text())
    if generic["status"] != "passed" or focused["status"] != "passed":
        raise ValueError("Qualified v17 audits are required")
    rows = [json.loads(line) for line in (DATASET / "comparisons.jsonl").read_text().splitlines()
            if line.strip()]
    pair = next(row for row in rows if row["comparison_id"] == PAIR_ID)
    if pair["training_eligible"] or not pair["label_eligible"] or len(pair["candidates"]) != 2:
        raise ValueError("Selected pair is not qualified for a no-training diagnostic")
    family_allowlist = frozenset(summary["authentic_source_families"])
    actual_families = frozenset(family for row in rows if row["provenance_tier"].startswith("A_")
                                for family in row["source_family_identity"])
    if family_allowlist != actual_families:
        raise ValueError("Source-family allowlist differs from the qualified rows")
    pins = json.loads(check_ref(pair["candidates"][0]["source_manifest"]).read_text())
    prepared = []
    for candidate in pair["candidates"]:
        family = candidate["source_family"]
        graph_ref = candidate["graph_reference"]
        if graph_ref["kind"] != "yosys_hierarchical_graph":
            raise ValueError("Expected an authentic hierarchical graph")
        graph = json.loads(check_ref(graph_ref).read_text())
        if graph["provenance"]["source_manifest"]["sha256"] != \
           candidate["source_manifest"]["sha256"]:
            raise ValueError("Graph and candidate source manifest differ")
        top = graph["top_modules"][0]
        hierarchy = PAIR / "candidates" / family / "elaboration/hierarchy.json"
        if top not in json.loads(hierarchy.read_text())["modules"]:
            raise ValueError("Pinned hierarchy lacks its declared top")
        source_refs = (pins["cva6"]["config_package"], pins["cva6"]["original_register_file"])
        if family == "ibex":
            source_refs = pins["ibex"]["original_source_files"]
        source_refs = [*source_refs, pins["research_adapter"]]
        files = [{"path": str(check_ref(item)), "sha256": item["sha256"]} for item in source_refs]
        descriptor = {
            "design_id": candidate["candidate_id"],
            "family": family,
            "source_repository": pins[family]["repository"],
            "source_commit": pins[family]["commit"],
            "license_spdx": candidate["license_spdx"],
            "top": top,
            "source_files": files,
            "hierarchical_json": str(hierarchy),
            "authentic_source": True,
            "augmentation": False,
            "training_eligible": False,
        }
        raw = extract_observed_architecture(descriptor, elaboration={"hierarchical_json": str(hierarchy)})
        checked = validate_architecture(raw)
        if not checked["valid"] or checked["executable"]:
            raise ValueError(f"Invalid observed source architecture: {family}")
        raw["split"] = "train"  # Diagnostic normalization only; no optimizer or actual split allocation.
        normalized = normalize_record(raw, graph_ref["path"], split_override="train",
                                      admitted_source_families=family_allowlist)
        if normalized["measurement_labels"] or \
           normalized["provenance"]["design_id"] != candidate["candidate_id"]:
            raise ValueError("Normalization introduced a label or changed source identity")
        prepared.append((family, candidate, hierarchy, normalized))
    if len({item[3]["record_id"] for item in prepared}) != 2:
        raise ValueError("Candidate graph identities collide")
    if not ENCODER.is_file():
        raise FileNotFoundError(ENCODER)
    data_ready = (summary["authentic_pair_count"] >= 10 and
                  summary["authentic_source_family_count"] >= 5 and
                  summary["authentic_functional_task_group_count"] >= 5 and
                  summary["source_family_task_connected_component_count"] >= 3)
    if data_ready != summary["training_ready"] or data_ready:
        raise ValueError("Unexpected v17 training gate")
    OUT.mkdir(parents=True)
    graph_receipts = []
    for family, candidate, hierarchy, normalized in prepared:
        path = OUT / f"{family}-register-file-graph.json"
        path.write_text(json.dumps(normalized, sort_keys=True, indent=2, allow_nan=False) + "\n")
        graph_receipts.append({
            "candidate_id": candidate["candidate_id"],
            "source_family": family,
            "hierarchy": {"path": hierarchy.relative_to(ROOT).as_posix(), "sha256": sha(hierarchy)},
            "source_graph": candidate["graph_reference"],
            "normalized_graph": {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)},
            "record_id": normalized["record_id"],
            "node_count": len(normalized["nodes"]),
            "edge_count": len(normalized["edges"]),
            "group_count": len(normalized["groups"]),
        })
    mps_built, mps_available = torch.backends.mps.is_built(), torch.backends.mps.is_available()
    result = {
        "protocol": "monolith-pairwise-ranker-v17-no-training-preflight-v1",
        "status": "blocked_data_gate" if mps_available else "blocked_data_gate_and_mps_unavailable_in_process",
        "comparison_id": PAIR_ID,
        "dataset_manifest_sha256": sha(DATASET / "manifest.json"),
        "dataset_generic_audit_sha256": sha(DATASET / "quality-audit.json"),
        "dataset_focused_audit_sha256": sha(DATASET / "quality-audit-v17.json"),
        "authentic_pair_count": summary["authentic_pair_count"],
        "functional_task_group_count": summary["authentic_functional_task_group_count"],
        "leakage_free_component_count": summary["source_family_task_connected_component_count"],
        "training_gate_passed": False,
        "encoder_checkpoint": {"path": ENCODER.relative_to(ROOT).as_posix(), "sha256": sha(ENCODER)},
        "candidate_graphs": graph_receipts,
        "device": {"requested": "mps", "selected": None, "mps_built": mps_built,
                   "mps_available": mps_available, "cpu_fallback_used": False,
                   "machine": platform.machine(), "platform": platform.platform(),
                   "python": platform.python_version(), "torch": torch.__version__},
        "optimizer_updates": 0,
        "checkpoint_written": False,
        "training_started": False,
        "claim_limit": "This preflight only normalizes two authentic register-file source graphs and checks data/device gates; it does not train a model or measure ranking quality.",
        "reproduction_command": f"./.venv/bin/python {Path(__file__).relative_to(ROOT)}",
    }
    (OUT / "result.json").write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "graph_counts": [
        {"family": g["source_family"], "nodes": g["node_count"], "edges": g["edge_count"]}
        for g in graph_receipts], "device": result["device"], "optimizer_updates": 0}, sort_keys=True))


if __name__ == "__main__":
    main()
