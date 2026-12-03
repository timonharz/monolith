"""Reuse authentic structural views, preserving actual primitive ports for the source adapter."""
import argparse
import copy
from collections import Counter, defaultdict
from pathlib import Path
import networkx as nx
from common import RUN, TRAIN, HERE, checked, read, ref, save, canonical, digest
from circuit_semantics_v4 import extract, SCHEMA, SEMANTIC_FEATURES
from wire_graph_transformer import previous_kind


def legacy(record):
    r = copy.deepcopy(record)
    for n in r["nodes"]:
        n["kind"] = previous_kind(n["kind"])
        if n["kind"] not in {"arch:add", "arch:subtract", "arch:mul", "arch:bank", "arch:interface", "arch:routing"}:
            n["kind"] = "arch:routing"
        n["role"] = "storage" if n["kind"] == "arch:bank" else "interface" if n["kind"] == "arch:interface" else "logic" if n["kind"] == "arch:routing" else "compute"
    for g in r["groups"]:
        if g["kind"] not in {"arch:dot_product", "arch:mac_region", "arch:module", "arch:processing_array"}:
            g["kind"] = "arch:module"
    for e in r["edges"]:
        native = e.get("native_attributes", {})
        role = native.get("kind", "data")
        port = native.get("dst_port", "")
        e["relation"] = "arch:" + ("control" if role == "control" else "write" if role == "write" else port.lower() if port in {"A", "B"} else "data")
    r["measurement_labels"] = {}
    r["condition"] = {"values": {}}
    return r


def source_view(record):
    if record["source_schema_version"] == "monolith-rtl-view-v1":
        cells = {}
        for n in record["nodes"]:
            native = n["native_attributes"]
            # A view may contain an opaque hierarchical instance. Its arbitrary
            # source module name is evidence only, never a vocabulary shortcut.
            typ = native["cell_type"]
            if not typ.startswith("$"):
                typ = "$opaque_module"
            cells["cell_" + n["id"]] = {"type": typ, "parameters": native.get("parameters", {}),
                "connections": {p: d["bits"] for p, d in native["ports"].items()},
                "port_directions": {p: d["direction"] for p, d in native["ports"].items()}}
        raw = {"modules": {"authentic_view": {"ports": {}, "cells": cells, "netnames": {}}}}
        memory_witness = None
        if any("MEMID" in c["parameters"] for c in cells.values()):
            import json
            index_path = RUN / "dataset/source-architecture/source-index.jsonl"
            entries = [json.loads(line) for line in index_path.read_text().splitlines()]
            entry = next(v for v in entries if v["design_id"] == record["provenance"]["design_id"])
            if entry["source_commit"] != record["provenance"]["commit"]:
                raise ValueError("Memory declaration provenance differs")
            witness = {"path": entry["hierarchical_netlist"], "sha256": entry["hierarchical_netlist_sha256"]}
            original = read(checked(witness))
            source_modules = {n["source_reference"]["source_module"] for n in record["nodes"]}
            if len(source_modules) != 1: raise ValueError("Memory view spans modules")
            module = original["modules"][next(iter(source_modules))]
            needed = {c["parameters"]["MEMID"].lstrip("\\") for c in cells.values() if "MEMID" in c["parameters"]}
            raw["modules"]["authentic_view"]["memories"] = {key: module["memories"][key] for key in needed}
            memory_witness = {"index": ref(index_path), "hierarchy": witness, "declarations": sorted(needed)}
        r = extract(raw, "authentic_view", record["record_id"], record["provenance"])
        if memory_witness: r["memory_declaration_witness"] = memory_witness
        r["campaign_scope"] = "Exact cells/ports of the authentic view; out-of-view drivers are explicit symbolic boundary nodes. No invented full-chip connectivity."
        return r
    # Six existing authentic high-level observations have no primitive witness.
    # Their known architecture fields remain usable; no bit-level detail is invented.
    if record["source_schema_version"] != "monolith-architecture-v03":
        raise ValueError("Unknown authentic source schema")
    r = copy.deepcopy(record)
    r["source_schema_version"] = SCHEMA
    r["semantic_feature_names"] = list(SEMANTIC_FEATURES)
    for n in r["nodes"]:
        n["semantic_features"] = [0.] * len(SEMANTIC_FEATURES)
        n["source_reference"] = {"scope": "authentic architecture abstraction; primitive details unavailable"}
    for e in r["edges"]:
        e["connections"] = []
    r["campaign_scope"] = "Authentic architecture-level context only; absent primitive semantics masked."
    return r


def semantic_graph(r):
    g = nx.DiGraph()
    for n in r["nodes"]:
        parameters = n.get("source_reference", {}).get("parameters", {})
        literals = {k: v for k, v in parameters.items() if isinstance(v, str) and v and set(v.lower()) <= set("01xz")}
        attr = [n["kind"], n["role"], n["features"], n.get("semantic_features", []), literals]
        g.add_node(n["id"], label=digest(attr))
    for e in r["edges"]:
        wires = []
        for w in e.get("connections", []):
            wires.append([w.get(k) for k in ("source_port", "source_index", "source_width", "target_port", "target_index", "target_width", "connection_kind")])
        key = (e["src"], e["dst"])
        value = canonical([e["relation"], e.get("width"), sorted(wires, key=canonical)])
        previous = g.edges[key]["parts"] if g.has_edge(*key) else []
        parts = sorted([*previous, value])
        g.add_edge(*key, label=canonical(parts), parts=parts)
    # Membership and hierarchy are semantic. Group names themselves are not.
    for group in r["groups"]:
        key = "group::" + group["id"]
        g.add_node(key, label=digest(["module", group["kind"]]))
        for n in r["nodes"]:
            if n["parent"] == group["id"]:
                g.add_edge(n["id"], key, label="member", parts=["member"])
        if group.get("parent"):
            g.add_edge(key, "group::" + group["parent"], label="hierarchy", parts=["hierarchy"])
    return g


def incidence(g):
    # VF2++ supports node attributes. Subdividing each directed edge gives an
    # exact, edge-attribute-preserving reduction, avoiding the pathological
    # symmetric search of the legacy VF2 matcher on repeated RTL primitives.
    h = nx.DiGraph()
    for k, v in g.nodes(data=True):
        h.add_node(("v", k), label="v:" + v["label"])
    for i, (a, b, v) in enumerate(g.edges(data=True)):
        h.add_node(("e", i), label="e:" + v["label"])
        h.add_edge(("v", a), ("e", i)); h.add_edge(("e", i), ("v", b))
    return h


def main(out):
    manifest_path = RUN / "dataset/manifest.json"
    manifest = read(manifest_path)
    corpus = Path(manifest["corpus_path"])
    if ref(corpus)["sha256"] != manifest["corpus_sha256"] or not manifest["integrity"]["verified"]:
        raise ValueError("Structural provenance gate changed")
    for item in manifest["source_artifacts"]:
        checked(item)
        checked({"path": item["source_manifest"], "sha256": item["source_manifest_sha256"]})
    records = [__import__("json").loads(line) for line in corpus.read_text().splitlines()]
    out.mkdir(parents=True, exist_ok=False)
    (out / "graphs").mkdir()
    rows = []
    buckets = defaultdict(list)
    duplicates = []
    for number, record in enumerate(records):
        if not record["admission"]["authentic_source"] or not record["admission"]["training_eligible"] or record["measurement_labels"]:
            raise ValueError("Only authentic unlabeled structural examples are admitted")
        family = record["provenance"]["family"]
        if not record["provenance"].get("license_spdx"):
            raise ValueError("Missing source license")
        source = source_view(record)
        graph = semantic_graph(source)
        fingerprint = nx.weisfeiler_lehman_graph_hash(graph, node_attr="label", edge_attr="label", iterations=4)
        ig = incidence(graph)
        matched = next((idx for idx, other in buckets[fingerprint] if nx.vf2pp_is_isomorphic(ig, other, node_label="label")), None)
        split = "validation" if family == "nvdla_cmac" else "train"
        if matched is not None:
            rows[matched]["aliases"].append({"record_id": record["record_id"], "family": family})
            if split == "validation": rows[matched]["split"] = "validation"
            duplicates.append({"record_id": record["record_id"], "representative": rows[matched]["id"], "same_exact_attributed_graph": True})
            continue
        key = f"struct-{number:03d}"
        paths = {"old": out / "graphs" / (key + "-old.json"), "source": out / "graphs" / (key + "-source.json")}
        save(paths["old"], legacy(record)); save(paths["source"], source)
        rows.append({"id": key, "family": family, "split": split, "provenance": record["provenance"],
            "source_record": record["source_reference"], "old": ref(paths["old"]), "source": ref(paths["source"]),
            "nodes_old": len(record["nodes"]), "nodes_source": len(source["nodes"]), "semantic_fingerprint": fingerprint,
            "aliases": [{"record_id": record["record_id"], "family": family}], "performance_labels": None})
        buckets[fingerprint].append((len(rows)-1, ig))
        if number % 50 == 0: print("Prepared structural views", number, flush=True)
    save(out / "manifest.json", {"status": "qualified_structure_only", "driver": ref(Path(__file__)),
        "protocol": ref(HERE / "protocol.md"), "input_manifest": ref(manifest_path), "input_corpus": ref(corpus),
        "input_records": len(records), "unique_records": len(rows), "duplicates": duplicates, "records": rows,
        "by_split": dict(Counter(r["split"] for r in rows)), "by_family": dict(Counter(r["family"] for r in rows)),
        "split_policy": "NVDLA structural validation; related aliases follow validation. SHA3 absent; no UART source in this corpus.",
        "performance_labels": 0, "new_data_downloads": 0})
    print("Prepared", len(rows), "unique authentic structural examples", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); main(a.out.resolve())
