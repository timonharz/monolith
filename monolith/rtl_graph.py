"""Lossless Yosys netlist retention and bounded, authentic RTL learning views.

The representation is deliberately separate from the v0 resource DAG. RTL has
cycles, clock/reset pins, shared bit nets, memories and hierarchical instances;
none of these is converted into invented bandwidth or performance labels.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping
import warnings

import networkx as nx


RTL_SCHEMA_VERSION = "monolith-rtl-graph-v1"
VIEW_SCHEMA_VERSION = "monolith-rtl-view-v1"
DIRECTIONS = {"input", "output", "inout"}
CONTROL_ROLES = {"clock", "reset", "enable", "select"}


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _read(value: Mapping | str | Path) -> dict:
    return copy.deepcopy(dict(value)) if isinstance(value, Mapping) else json.loads(Path(value).read_text())


def parameter_integer(value: Any) -> int | None:
    """Interpret a fully specified Yosys bit-vector parameter, never x/z."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value and set(value) <= {"0", "1"}:
        return int(value, 2)
    return None


def _net_id(bit: int | str) -> str:
    if isinstance(bit, bool) or not (isinstance(bit, int) or bit in ("0", "1", "x", "z")):
        raise ValueError(f"Invalid Yosys signal bit: {bit!r}")
    return f"wire:{bit}" if isinstance(bit, int) else f"constant:{bit}"


def cell_semantics(cell_type: str, module_names: Iterable[str] = ()) -> dict:
    if cell_type in module_names:
        return {"semantic_class": "module_instance", "sequential": None, "semantic_scope": "child definition retained"}
    kind = cell_type.lower()
    sequential = (kind.startswith(("$dff", "$adff", "$sdff", "$aldff", "$dlatch", "$adlatch", "$sr", "$_dff", "$_sdff", "$_dffe", "$_dlatch", "$_sr")) or kind == "$ff")
    if sequential:
        category = "sequential"
    elif kind.startswith("$mem"):
        category = "memory"
    elif kind in {"$add", "$sub", "$mul", "$div", "$mod", "$divfloor", "$modfloor", "$pow", "$alu", "$macc", "$macc_v2", "$fa", "$lcu", "$neg"}:
        category = "arithmetic"
    elif kind in {"$mux", "$pmux", "$bmux", "$demux", "$_mux_", "$_nmux_"}:
        category = "multiplexer"
    elif kind.startswith(("$reduce", "$logic")) or kind in {"$not", "$and", "$or", "$xor", "$xnor", "$lut"}:
        category = "logic"
    elif kind in {"$lt", "$le", "$gt", "$ge", "$eq", "$ne", "$eqx", "$nex"}:
        category = "comparison"
    elif kind in {"$shl", "$shr", "$sshl", "$sshr", "$shift", "$shiftx"}:
        category = "shift"
    elif kind in {"$slice", "$concat", "$tribuf", "$_tribuf_", "$pos"}:
        category = "routing"
    elif kind.startswith("$_"):
        category = "technology_gate"
    elif kind in {"$assert", "$assume", "$cover", "$check", "$scopeinfo", "$print"}:
        category = "verification_or_metadata"
    else:
        category = "opaque"
    return {"semantic_class": category, "sequential": sequential if category != "memory" else None,
            "semantic_scope": "Yosys cell type and parameters; no inferred processor role"}


def _pin_role(cell_type: str, port: str, semantics: dict) -> str:
    port = port.upper()
    if semantics["semantic_class"] == "sequential":
        if port in {"CLK", "C"}:
            return "clock"
        if port in {"ARST", "SRST", "CLR", "SET", "R", "RST", "RESET", "ALOAD"}:
            return "reset"
        if port in {"EN", "E", "CE"}:
            return "enable"
    if semantics["semantic_class"] == "memory" and "CLK" in port:
        return "clock"
    if semantics["semantic_class"] == "multiplexer" and port == "S":
        return "select"
    return "data" if cell_type.startswith("$") else "unknown"


def _module_graph(name: str, raw: dict, modules: dict) -> dict:
    """Build word-level cell vertices while preserving exact bit incidences."""
    nodes, nets, diagnostics = [], {}, []

    def net(bit):
        identifier = _net_id(bit)
        if identifier not in nets:
            nets[identifier] = {"id": identifier, "bit": bit, "constant": bit if isinstance(bit, str) else None,
                                "drivers": [], "loads": [], "unknown": [], "aliases": [], "initial_values": []}
        return nets[identifier]

    for alias, details in sorted(raw.get("netnames", {}).items()):
        initial = details.get("attributes", {}).get("init")
        for index, bit in enumerate(details.get("bits", [])):
            entry = net(bit)
            entry["aliases"].append({"name": alias, "bit_index": index,
                                      "offset": details.get("offset", 0), "upto": details.get("upto", 0)})
            if isinstance(initial, str) and index < len(initial) and set(initial) <= set("01xz"):
                entry["initial_values"].append(initial[-1-index])
    for port_name, details in sorted(raw.get("ports", {}).items()):
        direction = details.get("direction")
        if direction not in DIRECTIONS:
            raise ValueError(f"{name}.{port_name}: invalid module port direction {direction!r}")
        for index, bit in enumerate(details.get("bits", [])):
            endpoint = {"node": None, "cell": None, "port": port_name, "index": index,
                        "kind": "module_port", "direction": direction, "role": "unknown"}
            if direction in {"input", "inout"}:
                net(bit)["drivers"].append(endpoint)
            if direction in {"output", "inout"}:
                net(bit)["loads"].append(endpoint)
    for identifier, (cell_name, cell) in enumerate(sorted(raw.get("cells", {}).items())):
        cell_type = cell.get("type", "")
        semantics = cell_semantics(cell_type, modules)
        directions = cell.get("port_directions", {})
        child_ports = modules.get(cell_type, {}).get("ports", {})
        ports = {}
        for port_name, bits in sorted(cell.get("connections", {}).items()):
            direction = directions.get(port_name, child_ports.get(port_name, {}).get("direction", "unknown"))
            if direction not in DIRECTIONS:
                direction = "unknown"
                diagnostics.append({"kind": "unknown_port_direction", "cell": cell_name, "port": port_name})
            role = _pin_role(cell_type, port_name, semantics)
            ports[port_name] = {"direction": direction, "width": len(bits), "bits": copy.deepcopy(bits), "role": role}
            for index, bit in enumerate(bits):
                endpoint = {"node": identifier, "cell": cell_name, "port": port_name, "index": index,
                            "kind": "cell_port", "direction": direction, "role": role}
                if direction in {"output", "inout"}:
                    net(bit)["drivers"].append(endpoint)
                if direction in {"input", "inout"}:
                    net(bit)["loads"].append(endpoint)
                if direction == "unknown":
                    net(bit)["unknown"].append(endpoint)
        node = {"id": identifier, "source_cell": cell_name, "cell_type": cell_type, **semantics,
                "parameters": copy.deepcopy(cell.get("parameters", {})), "attributes": copy.deepcopy(cell.get("attributes", {})),
                "ports": ports, "module_reference": cell_type if cell_type in modules else None,
                "input_width": sum(p["width"] for p in ports.values() if p["direction"] in {"input", "inout"}),
                "output_width": sum(p["width"] for p in ports.values() if p["direction"] in {"output", "inout"})}
        nodes.append(node)
        if semantics["semantic_class"] == "opaque":
            diagnostics.append({"kind": "opaque_cell", "cell": cell_name, "cell_type": cell_type})
    groups = defaultdict(list)
    for entry in nets.values():
        for source in entry["drivers"]:
            for target in entry["loads"]:
                if source["node"] is None or target["node"] is None:
                    continue
                kind = "control" if target["role"] in CONTROL_ROLES else "data" if target["role"] == "data" else "unknown"
                key = source["node"], target["node"], source["port"], target["port"], kind
                groups[key].append({"net": entry["id"], "src_index": source["index"], "dst_index": target["index"]})
        # Multi-driver and undriven signals remain visible, rather than silently
        # creating one arbitrary source or repairing an unconnected input.
        if len(entry["drivers"]) > 1:
            diagnostics.append({"kind": "multiple_drivers", "net": entry["id"], "count": len(entry["drivers"])})
        if entry["loads"] and not entry["drivers"] and entry["constant"] is None:
            diagnostics.append({"kind": "undriven_net", "net": entry["id"]})
    edges = [{"src": a, "dst": b, "src_port": sp, "dst_port": dp, "kind": kind,
              "width": len(bits), "bit_pairs": bits} for (a, b, sp, dp, kind), bits in sorted(groups.items())]
    return {"nodes": nodes, "edges": edges, "nets": list(nets.values()), "diagnostics": diagnostics,
            "cell_type_counts": dict(Counter(node["cell_type"] for node in nodes)),
            "cell_count": len(nodes), "bit_net_count": len(nets)}


def extract_yosys_graph(yosys_json: Mapping | str | Path, provenance: dict, top: str | None = None) -> dict:
    """Retain all Yosys module data, adding hierarchy and inspectable graphs.

    Provenance is supplied by the independently checksummed source importer.
    The extractor does not upgrade unverified or augmented input to authentic.
    """
    raw = _read(yosys_json)
    if not isinstance(raw.get("modules"), dict) or not raw["modules"]:
        raise ValueError("Yosys JSON must contain nonempty module definitions")
    for required in ("family", "design_id", "source_id"):
        if not provenance.get(required):
            raise ValueError(f"RTL provenance requires {required}")
    modules = raw["modules"]
    if top is not None and top not in modules:
        raise ValueError(f"Requested top module {top!r} is absent")
    references = []
    referenced = set()
    enriched = {}
    for name, definition in sorted(modules.items()):
        enriched[name] = {"yosys_module": copy.deepcopy(definition), "graph": _module_graph(name, definition, modules)}
        for instance, cell in sorted(definition.get("cells", {}).items()):
            if cell.get("type") in modules:
                referenced.add(cell["type"])
                references.append({"parent_module": name, "instance": instance, "child_module": cell["type"],
                                   "parameters": copy.deepcopy(cell.get("parameters", {})),
                                   "connections": copy.deepcopy(cell.get("connections", {})),
                                   "attributes": copy.deepcopy(cell.get("attributes", {}))})
    marked = [name for name, definition in modules.items()
              if parameter_integer(definition.get("attributes", {}).get("top")) == 1]
    tops = [top] if top else sorted(marked or (set(modules)-referenced))
    hierarchy = nx.DiGraph()
    hierarchy.add_nodes_from(modules)
    hierarchy.add_edges_from((row["parent_module"], row["child_module"]) for row in references)
    authentic = provenance.get("authentic_source") is True and provenance.get("augmentation") is False
    result = {"schema_version": RTL_SCHEMA_VERSION, "source_netlist_sha256": _digest(raw),
              "provenance": copy.deepcopy(provenance), "authentic_source": authentic,
              "source_kind": "authentic_rtl" if authentic else "rtl_unverified_or_augmented",
              "yosys_metadata": {key: copy.deepcopy(value) for key, value in raw.items() if key != "modules"},
              "top_modules": tops, "modules": enriched, "hierarchy": references,
              "hierarchy_acyclic": nx.is_directed_acyclic_graph(hierarchy),
              "labels": {}, "measurement_note": "No area, delay, power or workload performance inferred from graph extraction."}
    result["counts"] = {"module_definitions": len(modules), "hierarchical_instances": len(references),
                        "cells_in_definitions": sum(m["graph"]["cell_count"] for m in enriched.values()),
                        "verification_or_metadata_cells": sum(n["semantic_class"] == "verification_or_metadata" for m in enriched.values() for n in m["graph"]["nodes"]),
                        "distinct_cell_types": len({n["cell_type"] for m in enriched.values() for n in m["graph"]["nodes"]})}
    attributed_cache, topology_cache = {}, {}
    for name, module in enriched.items():
        module["attributed_fingerprint"] = _module_fingerprint(result, name, True, attributed_cache, ())
        module["topology_fingerprint"] = _module_fingerprint(result, name, False, topology_cache, ())
    for module in enriched.values():
        for node in module["graph"]["nodes"]:
            if node["module_reference"]:
                child = enriched[node["module_reference"]]
                node["hierarchical_definition_fingerprints"] = {
                    "attributed": child["attributed_fingerprint"], "topology": child["topology_fingerprint"]}
    return result


def restore_yosys_json(graph: dict) -> dict:
    """Recover the exact parsed JSON object, including unknown future fields."""
    if graph.get("schema_version") != RTL_SCHEMA_VERSION:
        raise ValueError("Not a Monolith RTL graph")
    return {**copy.deepcopy(graph["yosys_metadata"]),
            "modules": {name: copy.deepcopy(module["yosys_module"]) for name, module in graph["modules"].items()}}


def _incidence_graph(nodes: list[dict], nets: list[dict], *, attributed: bool, external_ports: dict | None = None) -> nx.DiGraph:
    result = nx.DiGraph()
    included = {node["id"] for node in nodes}
    for node in nodes:
        cell = ("cell", node["id"])
        parameters = node.get("parameters", {}) if attributed else {}
        cell_type = node["cell_type"]
        if node.get("hierarchical_definition_fingerprints"):
            cell_type = "hierarchy:" + node["hierarchical_definition_fingerprints"]["attributed" if attributed else "topology"]
        result.add_node(cell, label=json.dumps(["cell", cell_type, parameters], sort_keys=True),
                        module_reference=node.get("module_reference"))
        for name, port in sorted(node["ports"].items()):
            pin = ("pin", node["id"], name)
            result.add_node(pin, label=json.dumps(["pin", name, port["direction"], port["width"]]))
            result.add_edge(cell, pin, label="owns")
    if external_ports is not None:
        for name, port in sorted(external_ports.items()):
            result.add_node(("module_port", name), label=json.dumps(
                ["module_port", port["direction"], len(port.get("bits", [])), port.get("signed", 0)]))
    for entry in nets:
        relevant = [ep for category in ("drivers", "loads", "unknown") for ep in entry[category]
                    if ep["node"] in included or (ep["node"] is None and external_ports is not None)]
        if not relevant:
            continue
        wire = ("net", entry["id"])
        result.add_node(wire, label=json.dumps(["net", entry["constant"],
                                               sorted(set(entry.get("initial_values", []))) if attributed else []]))
        incidences = defaultdict(list)
        for category in ("drivers", "loads", "unknown"):
            for ep in entry[category]:
                if ep["node"] in included:
                    pin = ("pin", ep["node"], ep["port"])
                elif ep["node"] is None and external_ports is not None:
                    pin = ("module_port", ep["port"])
                else:
                    continue
                incidences[(pin, category)].append(ep["index"])
        for (pin, category), indices in incidences.items():
            label = json.dumps([category, sorted(indices)])
            if category == "drivers":
                result.add_edge(pin, wire, label=label)
            else:
                result.add_edge(wire, pin, label=label)
                if category == "unknown":
                    result.add_edge(pin, wire, label=label)
    return result


def _fingerprint(graph: nx.DiGraph) -> str:
    # WL is a shortlist key, never proof of isomorphism. Pin-labelled incidence
    # retains vector order, constants and parallel/repeated bit connections.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        wl = nx.weisfeiler_lehman_graph_hash(graph, node_attr="label", edge_attr="label", iterations=4)
    return _digest([graph.number_of_nodes(), graph.number_of_edges(), wl])


def _refine_isomorphism_nodes(graph: nx.DiGraph) -> None:
    """Add necessary matching colors; labels and VF2 still decide equality.

    Wire nodes share a basic label even when their vector-bit incidences differ.
    Matching those unrefined nodes makes VF2 try factorially many wire mappings.
    Directed, edge-labelled local colors expose pin positions before that search.
    A hash collision can only weaken pruning: original node/edge labels are
    independently checked by the final exact graph matcher.
    """
    colors = {node: data["label"] for node, data in graph.nodes(data=True)}
    previous_count = len(set(colors.values()))
    # Fixed four-round colors miss dependencies several cells away because
    # each cell-to-cell path spans cell, pin, wire and pin vertices. Refine to
    # an equitable partition; class count cannot increase after stabilizing.
    for _ in range(max(1, len(graph))):
        refined = {}
        for node in graph:
            incoming = sorted((graph[neighbor][node]["label"], colors[neighbor])
                              for neighbor in graph.predecessors(node))
            outgoing = sorted((graph[node][neighbor]["label"], colors[neighbor])
                              for neighbor in graph.successors(node))
            refined[node] = _digest([colors[node], incoming, outgoing])
        count = len(set(refined.values()))
        colors = refined
        if count == previous_count:
            break
        previous_count = count
    nx.set_node_attributes(graph, colors, "_iso_colors")


def _prepare_isomorphism(left: nx.DiGraph, right: nx.DiGraph) -> bool:
    if (left.number_of_nodes(), left.number_of_edges()) != (right.number_of_nodes(), right.number_of_edges()):
        return False
    _refine_isomorphism_nodes(left)
    _refine_isomorphism_nodes(right)
    return Counter(data["_iso_colors"] for _, data in left.nodes(data=True)) == Counter(
        data["_iso_colors"] for _, data in right.nodes(data=True))


def _verify_bijection(left: nx.DiGraph, right: nx.DiGraph, mapping: dict, node_match) -> bool:
    """Verify a proposed total bijection against every real node and edge."""
    if (left.number_of_nodes(), left.number_of_edges()) != (right.number_of_nodes(), right.number_of_edges()):
        return False
    if set(mapping) != set(left) or set(mapping.values()) != set(right):
        return False
    if any(not node_match(data, right.nodes[mapping[node]]) for node, data in left.nodes(data=True)):
        return False
    return all(right.has_edge(mapping[source], mapping[target]) and
               data["label"] == right[mapping[source]][mapping[target]]["label"]
               for source, target, data in left.edges(data=True))


def _fixed_cell_mapping(left: nx.DiGraph, right: nx.DiGraph, anchors: dict | None = None) -> dict | None:
    """Propose a cell/pin-identity mapping while permitting arbitrary net IDs.

    Each wire's exact label and complete directed, bit-labelled pin incidence
    form its signature. Matching signature multisets gives a net bijection;
    repeated signatures represent interchangeable wires with identical edges.
    The caller still verifies the entire proposed mapping against the graphs.
    """
    anchors_left = {node for node in left if node[0] != "net"}
    anchors_right = {node for node in right if node[0] != "net"}
    anchors = {node: node for node in anchors_left} if anchors is None else anchors
    if set(anchors) != anchors_left or set(anchors.values()) != anchors_right:
        return None
    if any(left.nodes[node]["label"] != right.nodes[anchors[node]]["label"] for node in anchors_left):
        return None
    def buckets(graph, rename):
        result = defaultdict(list)
        for node, data in graph.nodes(data=True):
            if node[0] != "net":
                continue
            neighbors = set(graph.predecessors(node)) | set(graph.successors(node))
            if any(neighbor not in rename for neighbor in neighbors):
                return None
            incoming = tuple(sorted((rename[neighbor], graph[neighbor][node]["label"]) for neighbor in graph.predecessors(node)))
            outgoing = tuple(sorted((rename[neighbor], graph[node][neighbor]["label"]) for neighbor in graph.successors(node)))
            result[(data["label"], incoming, outgoing)].append(node)
        return result
    a, b = buckets(left, anchors), buckets(right, {node: node for node in anchors_right})
    if a is None or b is None or a.keys() != b.keys() or any(len(a[key]) != len(b[key]) for key in a):
        return None
    mapping = dict(anchors)
    for key in a:
        mapping.update(zip(a[key], b[key]))
    return mapping


def _color_mapping(left: nx.DiGraph, right: nx.DiGraph) -> dict:
    """Propose a color-class bijection; this alone never establishes equality.

    Singleton classes force a unique correspondence. Other classes are paired
    deterministically as a cheap candidate for symmetric circuits, then the
    complete labels and connectivity must pass `_verify_bijection`.
    """
    a, b = defaultdict(list), defaultdict(list)
    for node, data in left.nodes(data=True):
        a[data["_iso_colors"]].append(node)
    for node, data in right.nodes(data=True):
        b[data["_iso_colors"]].append(node)
    return {source: target for key in a
            for source, target in zip(sorted(a[key], key=repr), sorted(b[key], key=repr))}


def _color_cell_mapping(left: nx.DiGraph, right: nx.DiGraph) -> dict | None:
    proposal = _color_mapping(left, right)
    anchors = {node: proposal[node] for node in left if node[0] in {"cell", "module_port"}}
    for node in left:
        if node[0] == "pin":
            owner = anchors[("cell", node[1])]
            anchors[node] = ("pin", owner[1], node[2])
    return _fixed_cell_mapping(left, right, anchors)


def _module_networkx(graph: dict, module: str, attributed: bool, cache: dict, stack: tuple) -> nx.DiGraph:
    value = graph["modules"][module]
    nodes = copy.deepcopy(value["graph"]["nodes"])
    for node in nodes:
        reference = node.get("module_reference")
        if reference:
            fingerprint = (_digest(["recursive_hierarchy", reference]) if reference in stack else
                           _module_fingerprint(graph, reference, attributed, cache, stack+(module,)))
            node["hierarchical_definition_fingerprints"] = {"attributed": fingerprint, "topology": fingerprint}
    return _incidence_graph(nodes, value["graph"]["nets"], attributed=attributed,
                            external_ports=value["yosys_module"].get("ports", {}))


def _module_fingerprint(graph: dict, module: str, attributed: bool, cache: dict, stack: tuple) -> str:
    if module not in cache:
        cache[module] = _fingerprint(_module_networkx(graph, module, attributed, cache, stack))
    return cache[module]


def module_fingerprint(graph: dict, module: str, *, attributed: bool = True) -> str:
    return _module_fingerprint(graph, module, attributed, {}, ())


def modules_isomorphic(left: dict, left_module: str, right: dict, right_module: str,
                       *, attributed: bool = True, _memo: dict | None = None) -> bool:
    """Exact module incidence matching, with child structural digest labels.

    This compares attributed netlist structure, not functional equivalence.
    Formal equivalence and opaque/black-box semantics remain EDA responsibilities.
    """
    memo = {} if _memo is None else _memo
    key = (left["source_netlist_sha256"], left_module, right["source_netlist_sha256"], right_module, attributed)
    if key in memo:
        return memo[key]
    # Recursive RTL hierarchy is not a verified finite circuit definition.
    if not left.get("hierarchy_acyclic", True) or not right.get("hierarchy_acyclic", True):
        return False
    a = _module_networkx(left, left_module, attributed, {}, ())
    b = _module_networkx(right, right_module, attributed, {}, ())
    def match_nodes(first, second):
        if first.get("label") != second.get("label") or first.get("_iso_colors") != second.get("_iso_colors"):
            return False
        ar, br = first.get("module_reference"), second.get("module_reference")
        if bool(ar) != bool(br):
            return False
        return not ar or modules_isomorphic(left, ar, right, br, attributed=attributed, _memo=memo)
    fixed = _fixed_cell_mapping(a, b)
    if fixed is not None and _verify_bijection(a, b, fixed, match_nodes):
        memo[key] = True
        return True
    if not _prepare_isomorphism(a, b):
        memo[key] = False
        return False
    if _verify_bijection(a, b, _color_mapping(a, b), match_nodes):
        memo[key] = True
        return True
    colored = _color_cell_mapping(a, b)
    if colored is not None and _verify_bijection(a, b, colored, match_nodes):
        memo[key] = True
        return True
    memo[key] = nx.is_isomorphic(a, b, node_match=match_nodes,
                                edge_match=nx.algorithms.isomorphism.categorical_edge_match("label", None))
    return memo[key]


def view_networkx(view: dict, *, attributed: bool = True) -> nx.DiGraph:
    return _incidence_graph(view["nodes"], view["nets"], attributed=attributed)


def views_isomorphic(left: dict, right: dict, *, attributed: bool = True) -> bool:
    a, b = view_networkx(left, attributed=attributed), view_networkx(right, attributed=attributed)
    # The identity bijection is an exact proof when every node, labelled edge
    # and attribute agrees. Repeated elaborations often retain these local IDs.
    # This is full graph equality, never a digest comparison.
    if nx.utils.graphs_equal(a, b):
        return True
    match_nodes = nx.algorithms.isomorphism.categorical_node_match(["label", "_iso_colors"], [None, None])
    fixed = _fixed_cell_mapping(a, b)
    if fixed is not None and _verify_bijection(a, b, fixed, match_nodes):
        return True
    if not _prepare_isomorphism(a, b):
        return False
    if _verify_bijection(a, b, _color_mapping(a, b), match_nodes):
        return True
    colored = _color_cell_mapping(a, b)
    if colored is not None and _verify_bijection(a, b, colored, match_nodes):
        return True
    return nx.is_isomorphic(a, b, node_match=match_nodes,
                            edge_match=nx.algorithms.isomorphism.categorical_edge_match("label", None))


def _view(graph: dict, module_name: str, selected: set[int]) -> dict:
    module = graph["modules"][module_name]
    full = module["graph"]
    mapping = {old: index for index, old in enumerate(sorted(selected))}
    nodes = []
    for original in full["nodes"]:
        if original["id"] in selected:
            node = copy.deepcopy(original)
            node["source_node_id"] = node["id"]
            node["id"] = mapping[node["id"]]
            nodes.append(node)
    nets = []
    boundary = {"inputs": [], "outputs": [], "constants": [], "unknown": []}
    for original in full["nets"]:
        if not any(ep["node"] in selected for category in ("drivers", "loads", "unknown") for ep in original[category]):
            continue
        entry = copy.deepcopy(original)
        for category in ("drivers", "loads", "unknown"):
            for ep in entry[category]:
                ep["source_node_id"] = ep["node"]
                ep["node"] = mapping.get(ep["node"])
                ep["inside_view"] = ep["source_node_id"] in selected
        nets.append(entry)
        if entry["constant"] is not None:
            boundary["constants"].append({"net": entry["id"], "value": entry["constant"]})
        internal_loads = [ep for ep in entry["loads"] if ep["inside_view"]]
        internal_drivers = [ep for ep in entry["drivers"] if ep["inside_view"]]
        if internal_loads and not internal_drivers and entry["constant"] is None:
            boundary["inputs"].append({"net": entry["id"], "bit": entry["bit"], "loads": internal_loads,
                                        "source_endpoints": [ep for ep in entry["drivers"] if not ep["inside_view"]]})
        if internal_drivers and (any(not ep["inside_view"] for ep in entry["loads"]) or not entry["loads"]):
            boundary["outputs"].append({"net": entry["id"], "bit": entry["bit"], "drivers": internal_drivers,
                                         "unused": not bool(entry["loads"])})
        boundary["unknown"].extend(ep for ep in entry["unknown"] if ep["inside_view"])
    edges = []
    for edge in full["edges"]:
        if edge["src"] in selected and edge["dst"] in selected:
            edges.append({**copy.deepcopy(edge), "src": mapping[edge["src"]], "dst": mapping[edge["dst"]]})
    trainable = bool(nodes) and not boundary["unknown"] and not any(
        p["direction"] == "inout" for node in nodes for p in node["ports"].values())
    view = {"schema_version": VIEW_SCHEMA_VERSION, "sample_kind": "authentic_rtl_view" if graph["authentic_source"] else "rtl_view_unverified_or_augmented",
            "independent_architecture": False, "provenance": copy.deepcopy(graph["provenance"]),
            "parent_netlist_sha256": graph["source_netlist_sha256"], "source_module": module_name,
            "parent_module_fingerprint": module["attributed_fingerprint"],
            "source_module_cell_count": len(full["nodes"]), "complete_module": len(selected) == len(full["nodes"]),
            "source_module_hardware_cell_count": sum(n["semantic_class"] != "verification_or_metadata" for n in full["nodes"]),
            "complete_hardware_module": len(selected) == sum(n["semantic_class"] != "verification_or_metadata" for n in full["nodes"]),
            "source_cells": [node["source_cell"] for node in nodes], "nodes": nodes, "edges": edges,
            "nets": nets, "boundary": boundary, "labels": {}, "trainable": trainable,
            "excluded_training_reason": None if trainable else "unknown or bidirectional cell-port direction",
            "view_scope": "Connected induced cell region from authentic elaborated RTL; boundary nets retained; not an independent chip or new source design."}
    view["topology_fingerprint"] = _fingerprint(view_networkx(view, attributed=False))
    view["attributed_fingerprint"] = _fingerprint(view_networkx(view, attributed=True))
    view["view_id"] = _digest([view["parent_netlist_sha256"], module_name, view["source_cells"]])
    return view


def extract_training_views(graph: dict, max_cells: int = 32, min_cells: int = 1,
                           max_views_per_module: int = 128) -> list[dict]:
    """Deterministic connected regions, with all selected-cell interconnects.

    BFS chooses existing cells, not new edges. Every view inherits its source
    design/family split; overlapping windows are never independent examples.
    """
    if min_cells < 1 or max_cells < min_cells or max_views_per_module < 1:
        raise ValueError("Require 1 <= min_cells <= max_cells and a positive view cap")
    views = []
    for name, module in sorted(graph["modules"].items()):
        adjacent = nx.Graph()
        eligible = {node["id"] for node in module["graph"]["nodes"] if node["semantic_class"] != "verification_or_metadata"}
        adjacent.add_nodes_from(eligible)
        adjacent.add_edges_from((edge["src"], edge["dst"]) for edge in module["graph"]["edges"]
                               if edge["src"] in eligible and edge["dst"] in eligible)
        # Unknown-direction connections are retained for auditing, and are
        # also enough to identify an undirected region (never training arrows).
        for net in module["graph"]["nets"]:
            if not net["unknown"] or net["constant"] is not None:
                continue
            members = sorted({ep["node"] for key in ("drivers", "loads", "unknown") for ep in net[key] if ep["node"] in eligible})
            adjacent.add_edges_from(zip(members, members[1:]))
        emitted = 0
        for component in sorted(nx.connected_components(adjacent), key=lambda c: min(c)):
            covered = set()
            while component-covered and emitted < max_views_per_module:
                seed = min(component-covered)
                queue, selected = deque([seed]), set()
                while queue and len(selected) < max_cells:
                    node = queue.popleft()
                    if node in selected:
                        continue
                    selected.add(node)
                    queue.extend(n for n in sorted(adjacent[node]) if n not in selected)
                covered.update(selected)
                complete_single_cell = len(eligible) == len(selected) == 1
                if len(selected) >= min_cells or complete_single_cell:
                    view = _view(graph, name, selected)
                    view["below_min_cells_complete_module"] = complete_single_cell and min_cells > 1
                    views.append(view)
                    emitted += 1
            if emitted >= max_views_per_module:
                break
    return views


def assign_family_splits(views: Iterable[dict], *, train_families: Iterable[str],
                         validation_families: Iterable[str], test_families: Iterable[str]) -> list[dict]:
    mapping = {}
    for split, families in (("train", train_families), ("validation", validation_families), ("test", test_families)):
        for family in families:
            if family in mapping:
                raise ValueError(f"Family {family!r} assigned to more than one split")
            mapping[family] = split
    result = []
    for view in views:
        family = view["provenance"]["family"]
        if family not in mapping:
            raise ValueError(f"No explicit split for family {family!r}")
        row = copy.deepcopy(view)
        row["split"] = mapping[family]
        result.append(row)
    return label_training_overlap(result)


def label_training_overlap(views: Iterable[dict]) -> list[dict]:
    """Retain shared motifs; mark seen versus unseen held-out structures."""
    rows = list(views)
    buckets = defaultdict(list)
    for row in rows:
        if row.get("split") == "train":
            buckets[row["attributed_fingerprint"]].append(row)
    result = []
    for row in rows:
        saved = copy.deepcopy(row)
        if row.get("split") == "train":
            saved["overlap_to_train"] = None
        else:
            saved["overlap_to_train"] = any(views_isomorphic(row, other) for other in buckets[row["attributed_fingerprint"]])
        result.append(saved)
    return result


def audit_split_leakage(views: Iterable[dict], *, strict: bool = True,
                        parent_graphs: Iterable[dict] | None = None) -> dict:
    """Check parent/source isolation; common local motifs are reported, not banned."""
    rows = list(views)
    group_splits = defaultdict(set)
    file_splits = defaultdict(set)
    module_splits = defaultdict(set)
    module_references = defaultdict(set)
    for row in rows:
        provenance = row["provenance"]
        split = row.get("split")
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Invalid or missing split on view {row.get('view_id')}")
        for key in ("family", "design_id", "source_id", "split_group"):
            if provenance.get(key):
                group_splits[(key, provenance[key])].add(split)
        for source in provenance.get("source_files", []):
            if source.get("sha256"):
                file_splits[source["sha256"]].add(split)
        module_splits[row["parent_module_fingerprint"]].add(split)
        module_references[row["parent_module_fingerprint"]].add(
            (split, row["parent_netlist_sha256"], row["source_module"], provenance["design_id"]))
    violations = [{"kind": key[0], "identity": key[1], "splits": sorted(splits)}
                  for key, splits in group_splits.items() if len(splits) > 1]
    violations.extend({"kind": "source_file_hash", "identity": key, "splits": sorted(splits)}
                      for key, splits in file_splits.items() if len(splits) > 1)
    # Module hashes are collision-resistant shortlist keys; report possible
    # duplicates separately until exact full-module isomorphism is checked.
    module_overlap = [{"fingerprint": key, "splits": sorted(splits)} for key, splits in module_splits.items() if len(splits) > 1]
    graph_index = {graph["source_netlist_sha256"]: graph for graph in parent_graphs or []}
    exact_modules, unresolved_modules = [], []
    for bucket in module_overlap:
        references = sorted(module_references[bucket["fingerprint"]])
        for i, left in enumerate(references):
            for right in references[i+1:]:
                if left[0] == right[0]:
                    continue
                pair = {"left": {"split": left[0], "design_id": left[3], "module": left[2]},
                        "right": {"split": right[0], "design_id": right[3], "module": right[2]},
                        "fingerprint": bucket["fingerprint"]}
                if left[1] not in graph_index or right[1] not in graph_index:
                    unresolved_modules.append(pair)
                elif modules_isomorphic(graph_index[left[1]], left[2], graph_index[right[1]], right[2]):
                    exact_modules.append(pair)
    result = {"passed": not violations, "violations": violations,
              "possible_duplicate_parent_modules": module_overlap,
              "exact_attributed_module_overlap": exact_modules,
              "unresolved_parent_module_overlap": unresolved_modules,
              "parent_module_overlap_requires_exact_verification": bool(unresolved_modules),
              "module_overlap_interpretation": "Shared attributed modules are structurally seen, not independent architecture discoveries; this is reported separately from source identity leakage. Not a formal-equivalence result.",
              "views_by_split": dict(Counter(row["split"] for row in rows)),
              "families_by_split": {split: sorted({row["provenance"]["family"] for row in rows if row["split"] == split})
                                    for split in ("train", "validation", "test")},
              "heldout_views_seen_in_training": sum(row.get("overlap_to_train") is True for row in rows),
              "heldout_views_unseen_in_training": sum(row.get("overlap_to_train") is False for row in rows),
              "scope": "Whole source families and parent designs are split together. Shared local motifs are stratified, not counted as novel held-out structures. Views are not independent architectures."}
    if strict and violations:
        raise ValueError("RTL split leakage: " + json.dumps(violations, sort_keys=True))
    return result
