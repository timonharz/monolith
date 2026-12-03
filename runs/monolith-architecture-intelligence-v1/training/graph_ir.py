"""Provenance-preserving adapters into the v1 universal hardware graph IR.

The adapters normalize types and links for shared model inputs while retaining
native names, attributes, hierarchy, source lineage, and a pointer to each
complete parent record. This IR is a model view, not a replacement for RTL or
the original lossless graph formats.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "monolith-universal-hw-graph-v1"
REAL_VIEW_SCHEMA = "monolith-rtl-view-v1"
ARCH_SCHEMA = "monolith-architecture-v03"
FEATURES = (
    "width", "input_width", "output_width", "depth", "read_ports",
    "write_ports", "latency", "signed", "sequential", "memory",
)


def _digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and math.isfinite(float(value)) and value >= 0:
        return float(value)
    if isinstance(value, str):
        try:
            parsed = int(value, 2) if value and set(value) <= {"0", "1"} else int(value, 0)
            return float(parsed) if parsed >= 0 else None
        except ValueError:
            return None
    return None


def _role(kind: str, native_role: str | None = None, *, sequential=False, semantic=None) -> str:
    lowered = kind.lower().split(":", 1)[-1]
    if sequential or any(x in lowered for x in ("dff", "latch", "register", "state")):
        return "sequential"
    if lowered in {"mul", "mac", "add", "subtract", "alu", "arithmetic"} or any(
        x in lowered for x in ("$add", "$sub", "$mul", "arithmetic")
    ):
        return "compute"
    if lowered in {"bank", "memory", "fifo", "register_file", "buffer"} or any(
        x in lowered for x in ("memory", "fifo", "register_file")
    ):
        return "storage"
    if lowered in {"interface", "port", "module_port"}:
        return "interface"
    if lowered in {"mux", "pmux", "interconnect", "route", "wire"} or "mux" in lowered:
        return "interconnect"
    if lowered in {"control", "fsm", "decoder", "decode", "state_machine"}:
        return "control"
    if native_role in {"compute", "storage", "interface", "interconnect", "control", "sequential"}:
        return native_role
    if semantic == "sequential":
        return "sequential"
    if semantic in {"arithmetic", "compute"}:
        return "compute"
    if semantic in {"storage", "memory"}:
        return "storage"
    if semantic in {"control", "verification_or_metadata"}:
        return "control"
    return "logic"


def _feature_map(raw: dict[str, Any]) -> dict[str, float | None]:
    ports = raw.get("ports") or {}
    widths = [
        _number(p.get("width")) for p in ports.values() if isinstance(p, dict)
    ]
    widths = [value for value in widths if value is not None]
    parameters = raw.get("parameters") or {}
    signed = raw.get("signed")
    if signed is None:
        signed_bits = [_number(v) for k, v in parameters.items() if k.endswith("_SIGNED")]
        signed = any(value == 1 for value in signed_bits if value is not None) if signed_bits else None
    width = raw.get("width", raw.get("output_width"))
    if width is None and widths:
        width = max(widths)
    return {
        "width": _number(width),
        "input_width": _number(raw.get("input_width")),
        "output_width": _number(raw.get("output_width")),
        "depth": _number(raw.get("depth")),
        "read_ports": _number(raw.get("read_ports")),
        "write_ports": _number(raw.get("write_ports")),
        "latency": _number(raw.get("latency")),
        "signed": _number(signed),
        "sequential": _number(raw.get("sequential")),
        "memory": _number(raw.get("memory", raw.get("memory_bits"))),
    }


def _edge_relation(raw: dict[str, Any], schema: str) -> str:
    if schema == REAL_VIEW_SCHEMA:
        parts = ["rtl", str(raw.get("kind", "unknown")),
                 str(raw.get("src_port", "?")), str(raw.get("dst_port", "?"))]
    else:
        parts = ["arch", str(raw.get("port", raw.get("kind", "transfer")))]
    return ":".join(parts)


def normalize_record(raw: dict[str, Any], source_path: str, line_number: int | None = None, *,
                    allow_derived: bool = False, split_override: str | None = None,
                    admitted_source_families: frozenset[str] | None = None) -> dict[str, Any]:
    schema = raw.get("schema_version")
    if schema not in {REAL_VIEW_SCHEMA, ARCH_SCHEMA}:
        raise ValueError(f"Unsupported authentic graph schema: {schema!r}")
    provenance = raw.get("provenance") or {}
    authentic_source = provenance.get("authentic_source") is True
    derived_inference = (allow_derived and provenance.get("provenance_kind") == "eda_derived_combinational_region"
                         and provenance.get("training_eligible") is False
                         and isinstance(provenance.get("authentic_parent_netlist_sha256"), str))
    if not authentic_source and not derived_inference:
        raise ValueError("Only authentic source graphs or explicitly linked derived inference targets are accepted")
    if raw.get("labels") not in ({}, None):
        # Labels need a separately audited, stage-specific measurement record.
        raise ValueError("Unexpected labels in source-only graph; audit them before admission")

    family = provenance.get("family") or provenance.get("source_id")
    parent_design = provenance.get("parent_design") or provenance.get("source_id") or family
    split = split_override or raw.get("split")
    frozen_v1_families = frozenset({"ibex", "picorv32", "serv", "aes", "nvdla_cmac",
                                   "voldemoriarty_matmul", "alexforencich_dsp"})
    if admitted_source_families is not None and (not isinstance(admitted_source_families, frozenset) or
            not admitted_source_families or any(not isinstance(item, str) or not item for item in admitted_source_families)):
        raise ValueError("An explicit source-family admission must be a nonempty frozenset of names")
    allowed_families = frozen_v1_families if admitted_source_families is None else admitted_source_families
    if family not in allowed_families:
        raise ValueError(f"Family is not admitted by the selected split policy: {family!r}")
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Invalid family split: {split!r}")

    raw_nodes = raw.get("nodes") or []
    raw_edges = raw.get("edges") or []
    raw_groups = raw.get("hierarchy") or []
    if not raw_nodes:
        raise ValueError("An architecture graph must contain at least one authentic node")
    node_ids = [str(node.get("id")) for node in raw_nodes]
    if any(value == "None" for value in node_ids) or len(set(node_ids)) != len(node_ids):
        raise ValueError("Source graph node IDs must be present and unique")
    position = {node_id: index for index, node_id in enumerate(node_ids)}

    groups: list[dict[str, Any]] = []
    group_ids: set[str] = set()
    if schema == REAL_VIEW_SCHEMA:
        root_id = f"module:{raw.get('source_module') or raw.get('view_id')}"
        groups.append({"id": root_id, "kind": "rtl_module_view", "parent": None,
                       "native_kind": "module_view", "group_origin": "module_scope",
                       "native_attributes": {"source_module": raw.get("source_module"),
                                             "view_scope": raw.get("view_scope")}})
        group_ids.add(root_id)
    else:
        for item in raw_groups:
            group_id = str(item.get("id"))
            if group_id == "None" or group_id in group_ids:
                raise ValueError("Hierarchy group IDs must be present and unique")
            groups.append({"id": group_id, "kind": f"arch:{item.get('kind', 'unknown')}",
                           "native_kind": str(item.get("kind", "unknown")),
                           "parent": str(item["parent"]) if item.get("parent") is not None else None,
                           "group_origin": "source_hierarchy",
                           "native_attributes": {key: value for key, value in item.items()
                                                 if key not in {"id", "parent", "kind"}}})
            group_ids.add(group_id)
        if not groups:
            root_id = f"module:{raw.get('source_top') or raw.get('view_id')}"
            groups.append({"id": root_id, "kind": "arch:unreported_hierarchy", "native_kind": "unreported_hierarchy",
                           "parent": None, "group_origin": "source_record", "native_attributes": {}})
            group_ids.add(root_id)

    nodes: list[dict[str, Any]] = []
    for index, node in enumerate(raw_nodes):
        native_kind = str(node.get("cell_type", node.get("kind", "unknown")))
        sequential = bool(node.get("sequential", False))
        native_role = str(node.get("role")) if node.get("role") is not None else None
        semantic = node.get("semantic_class")
        parent = node.get("parent")
        if schema == REAL_VIEW_SCHEMA:
            parent = groups[0]["id"]
            native_kind = f"rtl:{native_kind}"
        elif parent is not None:
            parent = str(parent)
            if parent not in group_ids:
                raise ValueError(f"Node references absent hierarchy group {parent!r}")
            native_kind = f"arch:{native_kind}"
        else:
            parent = groups[0]["id"]
            native_kind = f"arch:{native_kind}"
        attrs = _feature_map(node)
        nodes.append({
            "id": node_ids[index], "kind": native_kind,
            "role": _role(native_kind, native_role, sequential=sequential, semantic=semantic),
            "parent": parent, "features": attrs,
            "source_reference": {
                "source_cell": node.get("source_cell"),
                "source_module": raw.get("source_module", raw.get("source_top")),
                "source_node_id": node.get("source_node_id"),
                "source_locations": (node.get("attributes") or {}).get("src"),
            },
            "native_attributes": {key: value for key, value in node.items()
                                  if key not in {"id", "parent", "source_reference", "attributes"}},
        })

    edges = []
    for edge in raw_edges:
        source, target = str(edge.get("src")), str(edge.get("dst"))
        if source not in position or target not in position:
            raise ValueError("An authentic graph edge references a missing node")
        width = _number(edge.get("width"))
        edges.append({"src": source, "dst": target, "relation": _edge_relation(edge, schema),
                      "width": width, "native_attributes": {
                          key: edge[key] for key in ("kind", "port", "src_port", "dst_port", "source_port",
                                                     "target_port", "bit_pairs", "connections")
                          if key in edge
                      }})

    group_parent_edges = []
    for group in groups:
        if group["parent"] is not None:
            if group["parent"] not in group_ids:
                raise ValueError("Hierarchy parent points to an unknown group")
            group_parent_edges.append([group["parent"], group["id"]])

    source_identity = {
        key: provenance.get(key) for key in (
            "repository", "repository_url", "repo_url", "commit", "license",
            "license_spdx", "design_id", "source_id", "family", "parent_design",
            "split_group", "configuration_origin", "top", "parameters", "defines",
        ) if provenance.get(key) is not None
    }
    source_identity.update({"family": family, "parent_design": parent_design,
                            "split_group": provenance.get("split_group", parent_design),
                            "license": provenance.get("license_spdx", provenance.get("license"))})
    source_ref = {"path": source_path, "line": line_number,
                  "record_sha256": _digest(raw),
                  "source_netlist_sha256": raw.get("parent_netlist_sha256", raw.get("source_netlist_sha256")),
                  "view_id": raw.get("view_id")}
    admission = {"authentic_source": authentic_source,
                 "training_eligible": authentic_source and not derived_inference,
                 "quality_tier": "source_structure_no_eda_label" if authentic_source else "derived_inference_target"}
    if derived_inference:
        admission["inference_only"] = True
    return {
        "schema_version": SCHEMA_VERSION,
        "record_id": str(raw.get("view_id") or _digest([source_path, line_number, _digest(raw)])),
        "source_schema_version": schema,
        "split": split,
        "provenance": source_identity,
        "source_reference": source_ref,
        "nodes": nodes,
        "edges": edges,
        "groups": groups,
        "hierarchy_edges": group_parent_edges,
        "condition": {"values": {}, "source": "no source hardware constraints supplied"},
        "measurement_labels": {},
        "admission": admission,
    }


def build_corpus(repo_root: Path, output_dir: Path) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    output_dir = output_dir.resolve()
    real_root = repo_root / "runs/monolith-real-1"
    arch_root = repo_root / "runs/monolith-v0.3"
    real_path = real_root / "extraction/views.jsonl"
    real_summary = json.loads((real_root / "extraction/summary.json").read_text())
    if _sha(real_path) != real_summary["views_sha256"]:
        raise ValueError("The Real-1 graph view corpus changed after its extraction receipt")
    arch_path = arch_root / "corpus/architectures.jsonl"
    real_manifest = real_root / "sources/manifest.json"
    arch_manifest = arch_root / "sources/manifest.json"
    rows: list[dict[str, Any]] = []
    excluded = defaultdict(int)
    source_counts = defaultdict(int)

    with real_path.open() as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            if raw.get("trainable") is not True or raw.get("sample_kind") != "authentic_rtl_view":
                excluded["real1_not_trainable_authentic_view"] += 1
                continue
            rows.append(normalize_record(raw, str(real_path.relative_to(repo_root)), line_no))
            source_counts["real1_rtl_views"] += 1

    with arch_path.open() as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            if raw.get("training_eligible") is not True or raw.get("sample_kind") != "authentic_architecture_view":
                excluded["v03_not_admitted_authentic_observation"] += 1
                continue
            rows.append(normalize_record(raw, str(arch_path.relative_to(repo_root)), line_no))
            source_counts["v03_architecture_views"] += 1

    if len({row["record_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate record IDs are not admitted to the v1 corpus")
    family_splits: dict[str, set[str]] = defaultdict(set)
    parent_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        family_splits[row["provenance"]["family"]].add(row["split"])
        parent_splits[row["provenance"]["parent_design"]].add(row["split"])
    leakage = {"families": {key: sorted(value) for key, value in family_splits.items() if len(value) != 1},
               "parent_designs": {key: sorted(value) for key, value in parent_splits.items() if len(value) != 1}}
    if leakage["families"] or leakage["parent_designs"]:
        raise ValueError(f"Family or parent-design split leakage: {leakage}")

    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = output_dir / "universal-graphs.jsonl"
    lines = [json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) for row in rows]
    payload = "\n".join(lines) + "\n"
    digest = hashlib.sha256(payload.encode()).hexdigest()
    if corpus_path.exists() and _sha(corpus_path) != digest:
        raise FileExistsError(f"Refusing to overwrite a different v1 corpus: {corpus_path}")
    if not corpus_path.exists():
        corpus_path.write_text(payload)

    splits = defaultdict(int)
    families_by_split = defaultdict(set)
    for row in rows:
        splits[row["split"]] += 1
        families_by_split[row["split"]].add(row["provenance"]["family"])
    manifest = {
        "schema_version": "monolith-v1-source-corpus-v1",
        "generated_by": "runs/monolith-architecture-intelligence-v1/training/graph_ir.py",
        "corpus_path": str(corpus_path.relative_to(repo_root)),
        "corpus_sha256": digest,
        "record_count": len(rows),
        "record_counts_by_source_schema": dict(source_counts),
        "record_counts_by_split": dict(sorted(splits.items())),
        "independent_families_by_split": {key: sorted(value) for key, value in sorted(families_by_split.items())},
        "source_artifacts": [
            {"path": str(real_path.relative_to(repo_root)), "sha256": _sha(real_path),
             "source_manifest": str(real_manifest.relative_to(repo_root)), "source_manifest_sha256": _sha(real_manifest)},
            {"path": str(arch_path.relative_to(repo_root)), "sha256": _sha(arch_path),
             "source_manifest": str(arch_manifest.relative_to(repo_root)), "source_manifest_sha256": _sha(arch_manifest)},
        ],
        "excluded_records": dict(excluded),
        "measurement_labels": 0,
        "split_policy": "Inherit the immutable parent-family split from Real-1 and v0.3. Modules and graph views never cross source-family boundaries.",
        "provenance_policy": "Raw RTL and authentic observed architecture graphs are normalized into one model IR. External EDA-labeled datasets remain separately catalogued and are not silently merged.",
        "integrity": {"family_split_leakage": leakage, "verified": True},
    }
    manifest_path = output_dir / "manifest.json"
    manifest_payload = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise FileExistsError(f"Refusing to overwrite a different v1 corpus manifest: {manifest_path}")
    if not manifest_path.exists():
        manifest_path.write_text(manifest_payload)
    return manifest


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "dataset")
    args = parser.parse_args()
    print(json.dumps(build_corpus(args.repo_root, args.output_dir), indent=2, sort_keys=True))
