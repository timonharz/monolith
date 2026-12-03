"""Source-backed architectural abstraction, without invented execution targets.

Arithmetic and register boundaries remain explicit. Source-defined FIFOs are
contracted to storage blocks, named MAC regions retain their original nesting,
and combinational glue is represented by routing blocks with exact boundary
bit witnesses. Original netlists remain the authority for block internals.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
import re

from .architecture_graph import SCHEMA_VERSION, architecture_fingerprint, architectures_isomorphic, require_valid_architecture
from .rtl_graph import cell_semantics, parameter_integer


EXTRACTION_VERSION = "monolith-observed-architecture-v03-1"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _mac_owners(module):
    """Recover only original named macs_i_j regions, not arbitrary new motifs."""
    owner_bits = defaultdict(set)
    for name, net in module.get("netnames", {}).items():
        match = re.search(r"(?:^|[.$])macs_(\d+)_(\d+)_", name)
        if match:
            owner = "macs_" + "_".join(match.groups())
            for bit in net.get("bits", []):
                if isinstance(bit, int):
                    owner_bits[bit].add(owner)
    owners = {}
    # Output aliases are primary evidence. Propagation through arithmetic and
    # registers requires all nonconstant named data to belong to one region.
    for _ in range(len(module.get("cells", {}))+1):
        changed = False
        for name, cell in module.get("cells", {}).items():
            if name in owners or not cell["type"].startswith("$"):
                continue
            directions = cell.get("port_directions", {})
            output_bits = [bit for port, bits in cell.get("connections", {}).items()
                           if directions.get(port) == "output" for bit in bits if isinstance(bit, int)]
            candidates = set().union(*(owner_bits[bit] for bit in output_bits)) if output_bits else set()
            if not candidates and cell["type"] in {"$mul", "$add", "$dff", "$aldff", "$adff", "$sdff"}:
                inputs = [bit for port, bits in cell.get("connections", {}).items()
                          if directions.get(port) == "input" and port.upper() not in {"CLK", "ARST", "ALOAD", "SRST", "EN"}
                          for bit in bits if isinstance(bit, int)]
                candidates = set().union(*(owner_bits[bit] for bit in inputs)) if inputs else set()
            if len(candidates) == 1:
                owners[name] = next(iter(candidates))
                for bit in output_bits:
                    owner_bits[bit].update(candidates)
                changed = True
        if not changed:
            break
    return owners


def extract_observed_architecture(design, elaboration=None, *, source_preparation=None):
    if design.get("authentic_source") is not True or design.get("augmentation") is not False:
        raise ValueError("Architecture extraction requires original, provenance-bearing source bytes")
    for record in design.get("source_files", []):
        if _sha(record["path"]) != record["sha256"]:
            raise ValueError("Authentic source bytes changed before architecture extraction")
    return _extract_hierarchy(design, elaboration, source_preparation, source_design=True)


def extract_search_candidate(design, elaboration):
    """Read the hardware structure of an emitted design as an inference-only graph."""
    spec = elaboration["specification"]
    path = Path(elaboration["hierarchical_json"])
    if (elaboration["status"] != "complete" or spec["kind"] != "elaboration"
            or spec["top"] != design["top"] or _sha(path) != elaboration["output_sha256"]["hierarchy.json"]):
        raise ValueError("Generated design and elaborated hierarchy disagree")
    dependencies = spec["source"]["dependency_sha256"]
    if not dependencies or any(_sha(name) != sha for name, sha in dependencies.items()):
        raise ValueError("Generated design source dependencies changed")
    sources = [{"path": str(name), "sha256": sha} for name, sha in sorted(dependencies.items())]
    description = {**design, "hierarchical_json": str(path), "source_files": sources,
                   "authentic_source": False, "augmentation": True, "ai_generated_by_monolith": True,
                   "training_eligible": False, "training_admitted": False}
    return _extract_hierarchy(description, elaboration, None, source_design=False)


def _extract_hierarchy(design, elaboration, source_preparation, *, source_design):
    path = Path((elaboration or {}).get("hierarchical_json", design["hierarchical_json"]))
    raw = json.loads(path.read_text())
    modules = raw["modules"]
    top = design["top"]
    if top not in modules:
        raise ValueError("Source top is missing from its elaborated hierarchy")
    nodes, hierarchy, connections = [], [], []
    visited_stack = []
    netlist_sha = _sha(path)
    def reference(module, instance, cells=()):
        return {"module": module, "instance_path": instance, "source_cells": list(cells),
                "source_netlist": str(path), "source_netlist_sha256": netlist_sha,
                "source_locations": sorted({modules[module].get("attributes", {}).get("src", "")} |
                                           {modules[module]["cells"][cell].get("attributes", {}).get("src", "") for cell in cells})}
    def fifo_geometry(module):
        ports = module.get("ports", {})
        storage = {name: value for name, value in module.get("netnames", {}).items() if re.fullmatch(r"mem_\d+", name)}
        widths = {len(value["bits"]) for value in storage.values()}
        if not storage or len(widths) != 1 or "io_push_data" not in ports or "io_pop_data" not in ports:
            return None
        width = next(iter(widths))
        if len(ports["io_push_data"]["bits"]) != width or len(ports["io_pop_data"]["bits"]) != width:
            return None
        return width, len(storage)
    def instantiate(module_name, scope, parent=None):
        if module_name in visited_stack:
            raise ValueError("Recursive RTL hierarchy cannot define a finite observed architecture")
        visited_stack.append(module_name)
        module = modules[module_name]
        geometry = fifo_geometry(module) if module_name.split("$")[0] == "Fifo" else None
        if geometry:
            width, depth = geometry
            node = {"id": scope, "kind": "bank", "parent": parent, "role": "fifo",
                    "width": width, "depth": depth, "read_ports": 1, "write_ports": 1,
                    "tensor": None, "latency": None, "source_reference": reference(module_name, scope, module.get("cells", {})),
                    "abstraction": f"One original FIFO module; {depth} named storage words, including original full/empty control.",
                    "ports": {name: {"direction": port["direction"], "width": len(port["bits"])}
                              for name, port in module.get("ports", {}).items()}}
            nodes.append(node)
            visited_stack.pop()
            return {name: scope for name in module.get("ports", {})}
        kind = "module"
        if module_name.split("$")[0] in {"Pe", "systolicArray"}:
            kind = "processing_array"
        elif module_name.split("$")[0] == "pe":
            kind = "processing_element"
        elif module_name == "NV_NVDLA_CMAC_CORE_mac":
            kind = "dot_product"
        elif module_name.startswith("dsp_"):
            kind = "pipeline_multiplier"
        hierarchy.append({"id": scope, "kind": kind, "parent": parent,
                          "source_reference": reference(module_name, scope)})
        owners = _mac_owners(module)
        for owner in sorted(set(owners.values())):
            members = [name for name in owners if owners[name] == owner]
            hierarchy.append({"id": scope + "/" + owner, "kind": "mac_region", "parent": scope,
                              "source_reference": reference(module_name, scope, members),
                              "interpretation": "Original macs_i_j signal region, not a newly generated computational subgraph."})
        port_nodes = {}
        for name, port in sorted(module.get("ports", {}).items()):
            identifier = scope + "/port/" + name
            nodes.append({"id": identifier, "kind": "interface", "parent": scope, "role": port["direction"],
                          "width": len(port["bits"]), "signed": bool(port.get("signed", 0)),
                          "source_reference": {**reference(module_name, scope), "port": name}})
            port_nodes[name] = identifier
        cell_nodes, routes, child_ports = {}, defaultdict(list), {}
        for name, cell in sorted(module.get("cells", {}).items()):
            if cell["type"] in modules:
                child_ports[name] = instantiate(cell["type"], scope + "/instance/" + name, scope)
                continue
            if cell["type"] in {"$scopeinfo", "$assert", "$assume", "$cover", "$check", "$print"}:
                continue
            semantics = cell_semantics(cell["type"])
            region = scope + "/" + owners[name] if name in owners else scope
            arithmetic = {"$mul": "mul", "$add": "add", "$sub": "subtract"}.get(cell["type"])
            if arithmetic or semantics["sequential"]:
                identifier = scope + "/cell/" + name
                ports = {port: {"width": len(bits), "direction": cell.get("port_directions", {}).get(port, "unknown")}
                         for port, bits in cell.get("connections", {}).items()}
                outputs = [value["width"] for value in ports.values() if value["direction"] == "output"]
                parameters = cell.get("parameters", {})
                data_widths = [len(cell["connections"][port]) for port in ("A", "B") if port in cell.get("connections", {})]
                payload_widths = [len({bit for bit in cell["connections"][port] if isinstance(bit, int)})
                                  for port in ("A", "B") if port in cell.get("connections", {})]
                node = {"id": identifier, "kind": arithmetic or "bank", "parent": region,
                        "width": max(outputs, default=1), "output_bits": max(outputs, default=1),
                        "input_bits": max(data_widths, default=0), "payload_bits": max(payload_widths, default=0),
                        "signed": bool(parameter_integer(parameters.get("A_SIGNED", 0))) if arithmetic else None,
                        "latency": 0 if arithmetic else 1, "ports": ports,
                        "source_cell_type": cell["type"], "source_parameters": copy.deepcopy(parameters),
                        "source_reference": reference(module_name, scope, [name])}
                if not arithmetic:
                    node.update(role="pipeline_register" if node["width"] > 1 else "control_register",
                                depth=1, read_ports=1, write_ports=1, tensor=None)
                nodes.append(node)
                cell_nodes[name] = identifier
            else:
                routes[region].append(name)
        for region, members in routes.items():
            identifier = region + "/routing"
            nodes.append({"id": identifier, "kind": "routing", "parent": region, "role": "combinational_glue",
                          "width": max((len(bits) for name in members for bits in module["cells"][name].get("connections", {}).values()), default=1),
                          "source_reference": reference(module_name, scope, members),
                          "source_cell_count": len(members),
                          "interpretation": "Contracted original combinational logic; exact port/bit witnesses preserve its boundary, original netlist preserves internal logic."})
            cell_nodes.update({name: identifier for name in members})
        drivers, loads = defaultdict(list), defaultdict(list)
        for name, port in module.get("ports", {}).items():
            destination = drivers if port["direction"] == "input" else loads
            for index, bit in enumerate(port["bits"]):
                if isinstance(bit, int):
                    destination[bit].append((port_nodes[name], name, index, None))
        for name, cell in module.get("cells", {}).items():
            if name not in cell_nodes and name not in child_ports:
                continue
            directions = cell.get("port_directions", {})
            if name in child_ports:
                directions = {port: value["direction"] for port, value in modules[cell["type"]].get("ports", {}).items()}
            for port, bits in cell.get("connections", {}).items():
                if directions.get(port) not in {"input", "output"}:
                    raise ValueError("Architecture abstraction does not infer unknown or bidirectional cell-port semantics")
                identifier = child_ports[name][port] if name in child_ports else cell_nodes[name]
                destination = drivers if directions.get(port) == "output" else loads
                for index, bit in enumerate(bits):
                    if isinstance(bit, int):
                        destination[bit].append((identifier, port, index, name))
        for bit in sorted(set(drivers) & set(loads)):
            for source in drivers[bit]:
                for target in loads[bit]:
                    if source[0] == target[0]:
                        continue
                    connections.append({"src": source[0], "dst": target[0], "source_port": source[1],
                                        "target_port": target[1], "source_index": source[2], "target_index": target[2],
                                        "source_cell": source[3], "target_cell": target[3], "net_bit": bit,
                                        "module": module_name, "instance_path": scope})
        visited_stack.pop()
        return port_nodes
    instantiate(top, "source/" + top)
    lookup = {node["id"]: node for node in nodes}
    grouped = defaultdict(list)
    for witness in connections:
        target, port = lookup[witness["dst"]], witness["target_port"]
        if port.upper() in {"CLK", "C", "ARST", "SRST", "ALOAD", "EN", "RESET", "RST", "NVDLA_CORE_CLK"} or any(token in port.lower() for token in ("valid", "ready", "_en", "reset", "_clk")):
            role = "control"
        elif target["kind"] in {"mul", "add", "subtract"} and port in {"A", "B"}:
            role = port.lower()
        elif target["kind"] == "bank":
            role = "write" if port in {"D", "AD", "io_push_data"} else "control"
        else:
            role = "data"
        grouped[witness["src"], witness["dst"], role].append(witness)
    edges = [{"src": source, "dst": target, "port": role,
              "width": len({(row["instance_path"], row["net_bit"]) for row in witnesses}),
              "connections": witnesses, "source_reference": {"source_netlist": str(path), "source_netlist_sha256": netlist_sha}}
             for (source, target, role), witnesses in grouped.items()]
    provenance = {key: copy.deepcopy(value) for key, value in design.items() if key in {
        "design_id", "source_id", "family", "parent_design", "split_group", "source_repository", "source_commit",
        "license_spdx", "source_files", "configuration_origin", "authentic_source", "augmentation", "quality_tier",
        "training_eligible", "training_admitted", "admission_reason", "ai_generated_by_monolith"}}
    provenance.update(extraction_method=EXTRACTION_VERSION, source_netlist=str(path), source_netlist_sha256=netlist_sha,
                      hierarchical_json=str(path), hierarchical_json_sha256=netlist_sha)
    if source_preparation is not None:
        preparation_path = Path(source_preparation).resolve()
        preparation = json.loads(preparation_path.read_text())
        manifest_path = Path(preparation["manifest_path"]).resolve()
        provenance.update(source_preparation_path=str(preparation_path), source_preparation_sha256=_sha(preparation_path),
                          source_manifest_path=str(manifest_path), source_manifest_sha256=_sha(manifest_path))
    result = {"schema_version": SCHEMA_VERSION, "mode": "observed", "nodes": nodes, "edges": edges,
              "hierarchy": hierarchy, "provenance": provenance, "labels": {}, "source_top": top,
              "independent_architecture": source_design,
              "sample_kind": "authentic_architecture" if source_design else "generated_search_candidate",
              "training_eligible": design.get("training_eligible") is True,
              "training_admitted": design.get("training_admitted") is True,
              "extraction_method": EXTRACTION_VERSION,
              "limitations": ["No executable matrix workload, schedule, or normalized arithmetic precision has been inferred.",
                  "Combinational blocks retain real boundary connectivity; their contracted node does not assert all input-output pairs are functionally dependent.",
                  "Register and FIFO capacities are observed; transaction contribution and arithmetic correctness require separate verification."]}
    require_valid_architecture(result)
    return result


def architecture_source_views(graph):
    """Whole source and source-defined hierarchy regions; no random graph crops."""
    groups = {group["id"]: group for group in graph["hierarchy"]}
    views = []
    for root in groups:
        descendants = {root}
        while True:
            added = {name for name, group in groups.items() if group.get("parent") in descendants} - descendants
            if not added:
                break
            descendants.update(added)
        selected = [node for node in graph["nodes"] if node.get("parent") in descendants]
        if not any(node["kind"] in {"mul", "add", "subtract"} for node in selected):
            continue
        identifiers = {node["id"] for node in selected}
        hierarchy = copy.deepcopy([group for name, group in groups.items() if name in descendants])
        next(group for group in hierarchy if group["id"] == root)["parent"] = None
        view = {**copy.deepcopy(graph), "nodes": copy.deepcopy(selected), "hierarchy": hierarchy,
                "edges": [copy.deepcopy(edge) for edge in graph["edges"] if edge["src"] in identifiers and edge["dst"] in identifiers],
                "boundary": [copy.deepcopy(edge) for edge in graph["edges"] if (edge["src"] in identifiers) != (edge["dst"] in identifiers)],
                "view_id": _digest([graph["provenance"]["design_id"], root, graph["provenance"]["source_netlist_sha256"]]),
                "source_group": root, "sample_kind": "authentic_architecture_view", "independent_architecture": False,
                "complete_parent_design": len(selected) == len(graph["nodes"])}
        view["topology_fingerprint"] = architecture_fingerprint(view)
        views.append(view)
    return views


def extract_architecture_corpus(preparation_or_path, run_dir):
    preparation = json.loads(Path(preparation_or_path).read_text()) if isinstance(preparation_or_path, (str, Path)) else preparation_or_path
    # Preparation returns a fresh invocation-cost receipt; source lineage and
    # corpus identity bind the immutable persisted scientific artifact.
    if preparation.get("preparation_path"):
        preparation = json.loads(Path(preparation["preparation_path"]).read_text())
    root = Path(run_dir).resolve() / "corpus"
    specification = {"preparation_sha256": _digest(preparation), "extractor_sha256": _sha(__file__),
                     "schema_version": SCHEMA_VERSION, "split": preparation["fixed_research_split"]}
    summary_path = root / "summary.json"
    if summary_path.exists():
        previous = json.loads(summary_path.read_text())
        if previous["specification"] != specification:
            raise ValueError("Architecture corpus configuration changed; preserve the existing corpus")
        if _sha(previous["records_path"]) != previous["records_sha256"]:
            raise ValueError("Architecture corpus checksum changed")
        for record in previous["graphs"]:
            if _sha(record["path"]) != record["sha256"]:
                raise ValueError("Observed architecture graph checksum changed")
        return previous
    family_splits = {}
    for split, families in preparation["fixed_research_split"].items():
        for family in families:
            if family in family_splits:
                raise ValueError("Source family crosses architecture splits")
            family_splits[family] = split
    graphs, views, external = [], [], []
    for design in preparation["designs"]:
        if not design.get("elaborated"):
            continue
        graph = extract_observed_architecture(design, source_preparation=preparation.get("preparation_path"))
        path = root / "graphs" / (design["design_id"] + ".json")
        _write(path, graph)
        entry = {"design_id": design["design_id"], "family": design["family"], "path": str(path), "sha256": _sha(path),
                 "nodes": len(graph["nodes"]), "edges": len(graph["edges"]), "hierarchy_groups": len(graph["hierarchy"]),
                 "training_admitted": design.get("training_admitted") is True}
        graphs.append(entry)
        if not entry["training_admitted"]:
            external.append(entry)
            continue
        if design["family"] not in family_splits:
            raise ValueError("Admitted source family lacks an explicit research split")
        for view in architecture_source_views(graph):
            view["split"] = family_splits[design["family"]]
            views.append(view)
    buckets, unique, duplicates = defaultdict(list), [], []
    for view in views:
        key = view["provenance"]["family"], view["topology_fingerprint"]
        existing = next((other for other in buckets[key] if architectures_isomorphic(view, other)), None)
        if existing is not None:
            origin = {"design_id": view["provenance"]["design_id"], "source_group": view["source_group"], "view_id": view["view_id"]}
            existing.setdefault("duplicate_origins", []).append(origin)
            duplicates.append(origin)
        else:
            buckets[key].append(view)
            unique.append(view)
    seen_parents, seen_files = defaultdict(set), defaultdict(set)
    for view in unique:
        seen_parents[view["provenance"]["parent_design"]].add(view["split"])
        for record in view["provenance"]["source_files"]:
            if Path(record["path"]).suffix in {".v", ".sv", ".vh", ".svh"}:
                seen_files[record["sha256"]].add(view["split"])
    leakage = {"parent_designs": {key: sorted(value) for key, value in seen_parents.items() if len(value) > 1},
               "rtl_source_files": {key: sorted(value) for key, value in seen_files.items() if len(value) > 1}}
    if any(leakage.values()):
        raise ValueError("Authentic architecture source leakage: " + json.dumps(leakage))
    train = defaultdict(list)
    for view in unique:
        if view["split"] == "train":
            train[view["topology_fingerprint"]].append(view)
    for view in unique:
        view["overlap_to_train"] = None if view["split"] == "train" else any(
            architectures_isomorphic(view, other) for other in train[view["topology_fingerprint"]])
    records_path = root / "architectures.jsonl"
    records_path.write_text("".join(json.dumps(view, sort_keys=True, allow_nan=False) + "\n" for view in unique))
    summary = {"status": "complete", "specification": specification, "graphs": graphs,
               "records_path": str(records_path), "records_sha256": _sha(records_path),
               "raw_correlated_views": len(views), "unique_correlated_views": len(unique), "deduplicated_views": len(duplicates),
               "views_by_split": dict(Counter(view["split"] for view in unique)),
               "views_by_family": dict(Counter(view["provenance"]["family"] for view in unique)),
               "independent_training_families": sorted({view["provenance"]["family"] for view in unique if view["split"] == "train"}),
               "independent_heldout_families": sorted({view["provenance"]["family"] for view in unique if view["split"] == "test"}),
               "external_reference_graphs": external, "split_leakage_audit": {"passed": True, **leakage},
               "training_policy": "Authentic source observations only. Correlated module/region views are not independent architectures. No generated candidates or synthetic schedules are training records.",
               "limitations": ["Only two independent training families and one held-out family; this cannot establish broad foundation-model generalization.",
                    "Observed widths and signedness are retained, including unsigned16 FIFO MACs, signed8/19-bit NVDLA reduction and signed16 DSP multiplication.",
                    "No workload latency or performance labels are fabricated; static source motifs do not establish an executable matrix schedule."]}
    _write(root / "deduplicated_origins.json", duplicates)
    _write(summary_path, summary)
    return summary
