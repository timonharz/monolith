"""Execution identity for the corpus-scaling experiment.

This is an identity of contributing, explicitly scheduled operations, not of
source names, descriptive hierarchy, or allocated but unused hardware. Legacy
graphs validate mathematically; scheduled-v1 graphs validate structurally. RTL
simulation is required before counting either identity as a correct design.

Bank and unit sharing, live storage-address aliasing, tensor bindings, operand
ports, integer widths, and absolute compute cycles are preserved. Physical
address *numbers* may be renamed consistently within a bank. Spare bank depth,
unused ports, and dead operations do not create active diversity; their area
and output-controller delay remain separate engineering measurements.
"""
from __future__ import annotations

import hashlib
import json
import warnings

import networkx as nx

from .architecture_graph import require_valid_architecture


IDENTITY_VERSION = "monolith-corpus-scaling-active-execution-v2"


def _label(**values):
    return json.dumps(values, sort_keys=True, separators=(",", ":"))


def active_execution_graph(graph: dict) -> nx.DiGraph:
    """Build a name-independent incidence graph of live operation events.

    A storage-slot node is shared by all reads and writes of the same physical
    bank/address. Separate event nodes retain cycles and physical-unit sharing.
    Read-port incidence nodes avoid collapsing cases where two operands read
    the same slot. Exact graph isomorphism, not a digest match, decides identity.
    """
    if graph.get("schema") == "corpus-scaling-scheduled-v1":
        return _scheduled_execution_graph(graph)
    report = require_valid_architecture(graph)
    if not report["executable"]:
        raise ValueError("Active execution identity requires an executable graph; observed RTL needs execution evidence")
    by_id = {node["id"]: node for node in graph["nodes"]}
    result = nx.DiGraph()
    result.add_node(("contract",), label=_label(kind="contract", version=IDENTITY_VERSION,
                                               workload=graph["workload"]))
    # These keys never become labels: isomorphism may freely rename them.
    def resource(name):
        key = ("resource", name)
        if key not in result:
            node = by_id[name]
            attributes = ({"width": node["width"], "signed": True}
                          if node["kind"] == "bank" else
                          {"latency": node["latency"], "input_bits": 32 if node["kind"] == "add" else 8,
                           "accumulator_bits": 32, "signed": True})
            result.add_node(key, label=_label(kind=node["kind"], **attributes))
            result.add_edge(("contract",), key, label="resource")
        return key

    def slot(reference):
        name, address = reference["bank"], reference["addr"]
        key = ("slot", name, address)
        if key not in result:
            bank = by_id[name]
            binding = bank.get("tensor_indices", {}).get(str(address))
            attributes = ({"tensor": bank["tensor"], "index": binding} if binding is not None else {})
            result.add_node(key, label=_label(kind="storage_slot", width=bank["width"], **attributes))
            result.add_edge(resource(name), key, label="contains_slot")
        return key

    for index in report["contributing_operations"]:
        operation = graph["program"][index]
        event = ("event", index)
        result.add_node(event, label=_label(kind="event", op=operation["op"], cycle=operation["cycle"]))
        result.add_edge(resource(operation["unit"]), event, label="executes")
        for port in (("a", "b", "c") if operation["op"] == "mac" else ("a", "b")):
            reference = operation.get(port, {"const": 0})
            width = 32 if port == "c" or operation["op"] == "add" else 8
            access = ("read", index, port)
            result.add_node(access, label=_label(kind="operand_read", port=port, width=width))
            result.add_edge(access, event, label="operand")
            if "bank" in reference:
                source = slot(reference)
            else:
                source = ("zero", width)
                result.add_node(source, label=_label(kind="constant", value=0, width=width))
            result.add_edge(source, access, label="read_value")
        result.add_edge(event, slot(operation["dst"]), label="write_result")
    return result


def _scheduled_execution_graph(graph):
    """Slice final outputs through combinational DAGs and clocked slot versions.

    Constant propagation removes padded zero lanes, constant-only operations,
    add-zero units and wire-only sign extension. This is not a full algebraic
    equivalence engine: nonconstant cancellation may conservatively remain.
    The fixed output-publication cycle is included in the identity.
    """
    from .corpus_scaling_backend import validate_graph

    report = validate_graph(graph)
    if not report["valid"]:
        raise ValueError("Invalid scheduled architecture: " + "; ".join(report["errors"]))
    banks = {bank["id"]: bank for bank in graph["banks"]}
    units = {unit["id"]: unit for unit in graph["units"]}
    dependencies, locations, state = nx.DiGraph(), {}, {}

    def constant(value, width):
        value = (value + (1 << (width-1))) % (1 << width) - (1 << (width-1))
        key = ("constant", value, width)
        dependencies.add_node(key, label=_label(kind="constant", value=value, width=width))
        return key, width, value

    for name, bank in banks.items():
        for address in range(bank["depth"]):
            if bank.get("tensor"):
                key = ("initial", name, address)
                dependencies.add_node(key, label=_label(kind="input_value", tensor=bank["tensor"],
                                                       index=bank["tensor_indices"][str(address)], width=bank["width"]))
                locations[key] = ("slot", name, address, "initializes")
                state[name, address] = key, bank["width"], None
            elif "init" in bank:
                state[name, address] = constant(bank["init"], bank["width"])

    def read(ref, consumer, port, cycle, values):
        if "const" in ref:
            return constant(ref["const"], ref["width"])
        if "unit" in ref:
            return values[ref["unit"]]
        source, width, known = state[ref["bank"], ref["addr"]]
        if known is not None:
            return constant(known, width)
        key = ("read", consumer, port)
        dependencies.add_node(key, label=_label(kind="operand_read", cycle=cycle, width=width))
        dependencies.add_edge(source, key, label="previous_edge_value")
        locations[key] = ("slot", ref["bank"], ref["addr"], "reads_slot")
        return key, width, None

    for cycle, step in enumerate(graph["cycles"]):
        values = {}
        for name in report["unit_orders"][cycle]:
            unit, event = units[name], ("event", cycle, name)
            operands = {port: read(ref, event, port, cycle, values)
                        for port, ref in step["bindings"][name].items()}
            a = operands["a"]
            b = operands.get("b")
            width, kind = unit["width"], unit["kind"]
            if kind == "sext":
                values[name] = (a[0], width, a[2])
            elif all(value[2] is not None for value in operands.values()):
                values[name] = constant(a[2]*b[2] if kind == "mul" else a[2]+b[2], width)
            elif kind == "mul" and (a[2] == 0 or b[2] == 0):
                values[name] = constant(0, width)
            elif kind == "add" and (a[2] == 0 or b[2] == 0):
                other = b if a[2] == 0 else a
                values[name] = (other[0], width, other[2])
            else:
                dependencies.add_node(event, label=_label(kind="event", op=kind, cycle=cycle,
                                                         width=width, input_widths=unit["input_widths"], signed=True))
                locations[event] = ("unit", name, None, "executes")
                for port, value in operands.items():
                    # An incidence node preserves two operands using one producer.
                    operand = ("operand", event, port)
                    dependencies.add_node(operand, label=_label(kind="operand", port=port,
                                                               width=unit["input_widths"][port]))
                    dependencies.add_edge(value[0], operand, label="value")
                    dependencies.add_edge(operand, event, label="operand")
                values[name] = event, width, None
        updates = {}
        for write in step.get("writes", []):
            name, address = write["bank"], write["addr"]
            event = ("write", cycle, name, address)
            value = read(write["value"], event, "write", cycle, values)
            width = banks[name]["width"]
            if value[2] is not None:
                updates[name, address] = constant(value[2], width)
            else:
                dependencies.add_node(event, label=_label(kind="register_write", cycle=cycle, width=width))
                dependencies.add_edge(value[0], event, label="write_value")
                locations[event] = ("slot", name, address, "writes_slot")
                updates[name, address] = event, width, None
        state.update(updates)

    sinks = []
    for index, ref in enumerate(graph["outputs"]):
        sink = ("output", index)
        value = read(ref, sink, "output", len(graph["cycles"]), {})
        dependencies.add_node(sink, label=_label(kind="output", index=index, width=32,
                                               publication_cycle=len(graph["cycles"])))
        dependencies.add_edge(value[0], sink, label="output_value")
        sinks.append(sink)
    keep = set(sinks)
    for sink in sinks:
        keep.update(nx.ancestors(dependencies, sink))
    result = dependencies.subgraph(keep).copy()
    result.add_node(("contract",), label=_label(kind="contract", version=IDENTITY_VERSION,
                                               schema=graph["schema"], size=graph["size"],
                                               input_bits=8, output_bits=32, signed=True))

    def resource(name, is_bank):
        key = ("resource", name)
        if key not in result:
            source = banks[name] if is_bank else units[name]
            attributes = ({"width": source["width"], "signed": True} if is_bank else
                          {"width": source["width"], "input_widths": source["input_widths"], "signed": True})
            result.add_node(key, label=_label(kind="bank" if is_bank else source["kind"], **attributes))
            result.add_edge(("contract",), key, label="resource")
        return key

    for node in keep:
        if node not in locations:
            continue
        kind, name, address, relation = locations[node]
        if kind == "unit":
            result.add_edge(resource(name, False), node, label=relation)
        else:
            slot = ("slot", name, address)
            result.add_node(slot, label=_label(kind="storage_slot", width=banks[name]["width"]))
            result.add_edge(resource(name, True), slot, label="contains_slot")
            if relation in {"writes_slot", "initializes"}:
                result.add_edge(node, slot, label=relation)
            else:
                result.add_edge(slot, node, label=relation)
    return result


def active_fingerprint(graph: dict) -> str:
    """Return a shortlist key; equality must be confirmed with active_isomorphic."""
    active = active_execution_graph(graph)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        digest = nx.weisfeiler_lehman_graph_hash(active, node_attr="label", edge_attr="label", iterations=4)
    payload = [IDENTITY_VERSION, active.number_of_nodes(), active.number_of_edges(), digest]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def active_isomorphic(left: dict, right: dict) -> bool:
    """Decide exact event/resource/slot identity, excluding purely cosmetic IDs."""
    return nx.is_isomorphic(active_execution_graph(left), active_execution_graph(right),
                            node_match=nx.algorithms.isomorphism.categorical_node_match("label", None),
                            edge_match=nx.algorithms.isomorphism.categorical_edge_match("label", None))


def active_summary(graph: dict) -> dict:
    """Inspect identity accounting without implying hardware verification."""
    active = active_execution_graph(graph)
    labels = [json.loads(attributes["label"]) for _, attributes in active.nodes(data=True)]
    events = [row for row in labels if row["kind"] == "event"]
    return {"version": IDENTITY_VERSION, "fingerprint": active_fingerprint(graph),
            "contributing_operations": len(events),
            "active_units": sum(row["kind"] in {"mul", "mac", "add"} for row in labels),
            "active_banks": sum(row["kind"] == "bank" for row in labels),
            "active_storage_slots": sum(row["kind"] == "storage_slot" for row in labels),
            "active_storage_bits": sum(row["width"] for row in labels if row["kind"] == "storage_slot"),
            "active_register_writes": sum(row["kind"] == "register_write" for row in labels),
            "first_active_cycle": min((row["cycle"] for row in events), default=None),
            "last_active_cycle": max((row["cycle"] for row in events), default=None),
            "rtl_verified": False,
            "scope": "Scheduled dataflow identity; scheduled-v1 is structurally validated only; not an RTL simulation or formal proof"}
