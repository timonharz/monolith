"""Create one lossless, provenance-checked graph per pinned source RTL top.

The older v1 corpus is retained as a module-window reconstruction study. This
corpus instead uses complete hierarchy abstractions from the frozen Yosys
elaboration outputs, so a full-top measurement is attached only to the exact
top-level graph that was synthesized.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from monolith.architecture_extraction import extract_observed_architecture  # noqa: E402
from monolith.architecture_graph import validate_architecture  # noqa: E402
from graph_ir import ARCH_SCHEMA, SCHEMA_VERSION, normalize_record  # noqa: E402

FAMILY_SPLITS = {"ibex": "train", "picorv32": "train", "serv": "validation", "aes": "test"}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows))
    temporary.replace(path)


def _elaboration(design):
    path = REPO_ROOT / "runs/monolith-real-1/eda/elaboration" / design["design_id"] / "result.json"
    result = json.loads(path.read_text())
    if result.get("status") != "complete":
        raise ValueError(f"Pinned source top did not elaborate: {design['design_id']}")
    hierarchy = Path(result["hierarchical_json"])
    expected = result.get("output_sha256", {}).get("hierarchy.json")
    if not hierarchy.is_file() or not expected or _sha(hierarchy) != expected:
        raise ValueError(f"Elaboration graph hash mismatch for {design['design_id']}")
    for filename, digest in result.get("specification", {}).get("source", {}).get("dependency_sha256", {}).items():
        if not Path(filename).is_file() or _sha(Path(filename)) != digest:
            raise ValueError(f"An elaboration dependency changed for {design['design_id']}: {filename}")
    return result, path


def _baseline_index(path: Path):
    summary_path = path.parent / "summary.json"
    summary = json.loads(summary_path.read_text())
    if summary.get("status") != "complete" or summary.get("counts", {}).get("area_labels") != 41:
        raise ValueError("All 41 source-baseline area measurements must complete before attaching labels")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != 41 or len({row["source"]["design_id"] for row in rows}) != 41:
        raise ValueError("Source-baseline measurement ledger must contain 41 unique exact tops")
    return {row["source"]["design_id"]: row for row in rows}, summary_path


def build(output_dir: Path):
    source_manifest_path = REPO_ROOT / "runs/monolith-real-1/sources/manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text())
    if source_manifest.get("status") != "acquired" or len(source_manifest.get("designs", [])) != 41:
        raise ValueError("The frozen Real-1 source manifest is missing or changed")
    measurement_path = REPO_ROOT / "runs/monolith-architecture-intelligence-v1/measurements/source-baselines/records.jsonl"
    measurements, measurement_summary_path = _baseline_index(measurement_path)

    raw_rows, normalized_rows, index_rows = [], [], []
    for design in source_manifest["designs"]:
        design_id, family = design["design_id"], design["family"]
        if family not in FAMILY_SPLITS or design.get("authentic_source") is not True or design.get("augmentation") is not False:
            raise ValueError(f"Unadmitted source lineage for {design_id}")
        label = measurements.get(design_id)
        if not label or label.get("status") != "complete" or "cell_area_library_units" not in label.get("metrics", {}):
            raise ValueError(f"No completed area measurement is linked to {design_id}")
        elaboration, elaboration_path = _elaboration(design)
        extraction_design = {**design, "hierarchical_json": elaboration["hierarchical_json"]}
        raw = extract_observed_architecture(extraction_design, elaboration=elaboration)
        check = validate_architecture(raw)
        if not check.get("valid") or check.get("executable"):
            raise ValueError(f"Extracted source hierarchy failed observed-graph validation for {design_id}: {check.get('errors')}")
        raw["split"] = FAMILY_SPLITS[family]
        raw["training_eligible"] = True
        raw["complete_source_hierarchy"] = True
        raw_rows.append(raw)
        normalized = normalize_record(raw, "runs/monolith-architecture-intelligence-v1/dataset/source-architecture/real1-observed.jsonl",
                                     len(raw_rows), split_override=FAMILY_SPLITS[family])
        metric_labels = {}
        for target, metric_name in (("log_area", "cell_area_library_units"),
                                    ("log_cell_count", "cell_count"),
                                    ("log_combinational_delay", "critical_path_ns")):
            metric = label.get("metrics", {}).get(metric_name)
            if metric is None:
                continue
            metric_labels[target] = {
                "value": metric["value"], "unit": metric["unit"],
                "label_kind": metric["label_kind"], "measurement_id": label["measurement_id"],
                "measurement_record_path": "runs/monolith-architecture-intelligence-v1/measurements/source-baselines/records.jsonl",
                "measurement_record_sha256": _sha(measurement_path),
                "receipt_path": metric["source_report"],
                "receipt_sha256": metric["source_report_sha256"],
                "context": {
                    "technology": "Nangate45 typical",
                    "library_sha256": label["technology_and_constraints"]["library_sha256"],
                    "synthesis_flow": "Yosys Slang + synth + DFFLIBMAP + ABC, mapped synthesis estimate",
                    "timing_constraints": label["technology_and_constraints"]["timing"] if target == "log_combinational_delay" else None,
                    "scope": "Exact source top; no floorplan, routing, power, or silicon claim",
                },
            }
        normalized["measurement_labels"] = metric_labels
        normalized["measurement_scope"] = "source_top_baseline"
        normalized["condition"] = {
            "values": {"technology_id": 1.0, "library_id": 1.0},
            "source": "Frozen measurement context: generic open research technology ID 1, Nangate45 typical library ID 1; mapping is recorded in the corpus manifest.",
        }
        normalized_rows.append(normalized)
        index_rows.append({
            "design_id": design_id, "family": family, "split": FAMILY_SPLITS[family],
            "record_id": normalized["record_id"], "source_commit": design["commit"],
            "source_manifest_design_digest": _digest(design),
            "elaboration_receipt": str(elaboration_path.relative_to(REPO_ROOT)),
            "elaboration_receipt_sha256": _sha(elaboration_path),
            "hierarchical_netlist": str(Path(elaboration["hierarchical_json"]).relative_to(REPO_ROOT)),
            "hierarchical_netlist_sha256": _sha(Path(elaboration["hierarchical_json"])),
            "source_baseline_measurement_id": label["measurement_id"],
            "measurement_labels": sorted(metric_labels),
            "source_graph_node_count": len(raw["nodes"]), "source_graph_edge_count": len(raw["edges"]),
            "source_graph_group_count": len(raw["hierarchy"]), "graph_validation": check,
        })

    # Reuse only the admitted authentic v0.3 observed records. They remain
    # architecture-only context with their original split and no copied labels.
    existing_universal = REPO_ROOT / "runs/monolith-architecture-intelligence-v1/dataset/universal-graphs.jsonl"
    existing_arch = [json.loads(line) for line in existing_universal.read_text().splitlines() if line.strip()]
    v03_rows = [row for row in existing_arch
                if row.get("source_schema_version") == ARCH_SCHEMA and row.get("admission", {}).get("training_eligible") is True]
    if len(v03_rows) != 6:
        raise ValueError(f"Expected six already-admitted v0.3 architecture observations, got {len(v03_rows)}")
    for row in v03_rows:
        if row.get("measurement_labels"):
            raise ValueError("The reused source-only v0.3 records unexpectedly contain labels")
        normalized_rows.append(row)

    family_splits = defaultdict(set)
    counts_by_split = Counter()
    labels_by_target = Counter()
    for row in normalized_rows:
        family_splits[row["provenance"]["family"]].add(row["split"])
        counts_by_split[row["split"]] += 1
        labels_by_target.update(row.get("measurement_labels", {}).keys())
    if any(len(sides) != 1 for sides in family_splits.values()):
        raise ValueError("Source architecture family leakage detected")

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "real1-observed.jsonl"
    corpus_path = output_dir / "graphs.jsonl"
    index_path = output_dir / "source-index.jsonl"
    _jsonl(raw_path, raw_rows)
    _jsonl(corpus_path, normalized_rows)
    _jsonl(index_path, index_rows)
    manifest = {
        "schema_version": "monolith-v1-source-architecture-corpus-v1",
        "status": "complete",
        "record_count": len(normalized_rows),
        "real1_complete_hierarchy_top_count": len(raw_rows),
        "v03_admitted_architecture_context_count": len(v03_rows),
        "record_count_by_split": dict(counts_by_split),
        "independent_families_by_split": {
            split: sorted(family for family, sides in family_splits.items() if split in sides)
            for split in sorted({row["split"] for row in normalized_rows})
        },
        "measurement_label_count_by_target": dict(labels_by_target),
        "families_are_split_units": True,
        "technology_context": "Nangate45 typical, same pinned Yosys/ABC source-baseline recipe; only seven combinational delay labels and all 41 area/cell-count labels",
        "condition_id_mapping": {"technology_id": {"1": "generic open research technology"},
                                 "library_id": {"1": "Nangate45 typical"}},
        "condition_context_limit": "This corpus contains one library/flow and one combinational timing constraint context. Other contexts require separate IDs or a separately audited dataset.",
        "source_artifacts": [
            {"path": str(source_manifest_path.relative_to(REPO_ROOT)), "sha256": _sha(source_manifest_path)},
            {"path": str(measurement_path.relative_to(REPO_ROOT)), "sha256": _sha(measurement_path)},
            {"path": str(measurement_summary_path.relative_to(REPO_ROOT)), "sha256": _sha(measurement_summary_path)},
            {"path": str(existing_universal.relative_to(REPO_ROOT)), "sha256": _sha(existing_universal)},
        ],
        "raw_source_graphs": str(raw_path.relative_to(REPO_ROOT)),
        "source_index": str(index_path.relative_to(REPO_ROOT)),
        "split_policy": "runs/monolith-architecture-intelligence-v1/splits/family-policy.json",
        "split_policy_sha256": _sha(REPO_ROOT / "runs/monolith-architecture-intelligence-v1/splits/family-policy.json"),
        "limitations": [
            "This corpus uses one graph per exact source top for 41 Real-1 module configurations; submodule/window views are not relabeled with top-level PPA.",
            "Each module top is a correlated observation within one of four parent RTL families; top count is not family count.",
            "Mapped area and cell count are source-baseline estimates from one library/flow; no physical route, power, or throughput labels exist.",
            "Only combinational source tops receive static timing; sequential timing remains unmeasured in this campaign.",
            "Functional verification receipts are separate and are not implied by a successful synthesis measurement.",
            "The six v0.3 source observations contribute structural context without Tier-B labels.",
        ],
    }
    manifest["corpus_sha256"] = _sha(corpus_path)
    _write(output_dir / "manifest.json", manifest)
    return manifest


def main():
    output = Path(__file__).resolve().parents[1] / "dataset/source-architecture"
    print(json.dumps(build(output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
