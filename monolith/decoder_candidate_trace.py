"""Select C00 probes symbolically, then report values measured from running RTL.

``prepare_observation(graph)`` returns ``(graph_copy, audit)``. Only observation
metadata is added. Pass the copy to the unchanged compiler and ``run_witness``;
then ``summarize_witness(graph_copy, compiled, witness)`` reads the saved CSV.
No arithmetic interpreter supplies the numeric values in the summary.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import csv
import hashlib
import json
from pathlib import Path
import re

from .corpus_scaling_backend import validate_graph


VERSION = "decoder-c00-observed-trace-v1"


def _body_digest(graph):
    body = {key: graph[key] for key in ("schema", "size", "banks", "units", "cycles", "outputs")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prepare_observation(graph):
    """Backward-slice final C00, retaining prior writes and same-cycle unit DAGs.

    Returns a graph copy and a JSON-serializable audit. Event IDs distinguish
    reuse of one unit or register at different cycles. A bank read sees only
    writes at strictly earlier cycles, including when that edge overwrites it.
    This integration probe contract supports mul/add, not sext units.
    """
    report = validate_graph(graph)
    if not report["valid"]:
        raise ValueError("Cannot trace invalid scheduled graph: " + "; ".join(report["errors"]))
    if graph["size"] != 4:
        raise ValueError("This witness is scoped to the 4x4 C00 output")
    banks = {item["id"]: item for item in graph["banks"]}
    units = {item["id"]: item for item in graph["units"]}
    writes = defaultdict(list)
    for cycle, step in enumerate(graph["cycles"]):
        for index, write in enumerate(step.get("writes", [])):
            writes[write["bank"], write["addr"]].append((cycle, index, write))
    events, slots, event_order = {}, set(), []

    def resolve(ref, cycle):
        if "const" in ref:
            return {"kind": "constant", "declared_value": ref["const"], "width": ref["width"],
                    "product_events": []}
        if "bank" in ref:
            slot = ref["bank"], ref["addr"]
            slots.add(slot)
            previous = next((item for item in reversed(writes[slot]) if item[0] < cycle), None)
            if previous is not None:
                write_cycle, write_index, write = previous
                identifier = f"write:{write_cycle}:{write_index}"
                if identifier not in events:
                    source = resolve(write["value"], write_cycle)
                    events[identifier] = {"id": identifier, "kind": "store", "cycle": write_cycle,
                        "write_index": write_index, "destination": {"bank": slot[0], "addr": slot[1]},
                        "value_reference": copy.deepcopy(write["value"]), "source": source,
                        "product_events": source["product_events"]}
                    event_order.append(identifier)
                event = events[identifier]
                result = {"kind": "event", "event": identifier,
                          "product_events": event["product_events"]}
                if "tensor_source" in event["source"]:
                    result["tensor_source"] = event["source"]["tensor_source"]
                return result
            bank = banks[slot[0]]
            if bank.get("tensor"):
                return {"kind": "input", "reference": copy.deepcopy(ref), "product_events": [],
                    "tensor_source": {"tensor": bank["tensor"],
                                      "index": bank["tensor_indices"][str(slot[1])]}}
            return {"kind": "initial_register", "reference": copy.deepcopy(ref),
                    "declared_value": bank["init"], "product_events": []}
        name = ref["unit"]
        identifier = f"unit:{cycle}:{name}"
        if identifier not in events:
            primitive = units[name]
            if primitive["kind"] not in {"mul", "add"}:
                raise ValueError("C00 witness only supports mul/add probes; sext is not silently interpreted")
            if primitive["width"] > 32 or any(width > 32 for width in primitive["input_widths"].values()):
                raise ValueError("Witness integer probes support at most32-bit arithmetic")
            operands = graph["cycles"][cycle]["bindings"][name]
            sources = {port: resolve(value, cycle) for port, value in sorted(operands.items())}
            event = {"id": identifier, "kind": primitive["kind"], "cycle": cycle, "unit": name,
                     "width": primitive["width"], "operands": copy.deepcopy(operands), "sources": sources}
            if primitive["kind"] == "mul":
                tensors = [source.get("tensor_source") for source in sources.values()]
                if any(value is None for value in tensors) or {value["tensor"] for value in tensors} != {"A", "B"}:
                    raise ValueError("Contributing multiplier does not consume one traceable A and B element")
                indices = {value["tensor"]: value["index"] for value in tensors}
                i, k_a = divmod(indices["A"], 4)
                k_b, j = divmod(indices["B"], 4)
                if i != 0 or j != 0 or k_a != k_b:
                    raise ValueError("Contributing multiplier is not an A[0,k] * B[k,0] product")
                event.update(k=k_a, tensor_indices=indices, product_events=[identifier])
            else:
                event["product_events"] = [item for source in sources.values() for item in source["product_events"]]
            events[identifier] = event
            event_order.append(identifier)
        return {"kind": "event", "event": identifier, "product_events": events[identifier]["product_events"]}

    root = resolve(graph["outputs"][0], len(graph["cycles"]))
    products = root["product_events"]
    if len(products) != 4 or sorted(events[item]["k"] for item in products) != list(range(4)):
        raise ValueError("C00 backward slice must contain exactly one use of each of its four products")
    ordered = sorted((events[identifier] for identifier in event_order),
                     key=lambda event: (event["cycle"], event_order.index(event["id"])))
    observed_units = sorted({event["unit"] for event in ordered if "unit" in event})
    labels = {name: f"probe_unit_{index}" for index, name in enumerate(observed_units)}
    register_labels = {slot: f"probe_register_{index}" for index, slot in enumerate(sorted(slots))}
    observation = {"output_index": 0,
        "products": {labels[name]: name for name in observed_units if units[name]["kind"] == "mul"},
        "combinations": {labels[name]: name for name in observed_units if units[name]["kind"] == "add"},
        "registers": {label: {"bank": slot[0], "addr": slot[1]} for slot, label in register_labels.items()}}
    for event in ordered:
        if "unit" in event:
            event["probe_label"] = labels[event["unit"]]
        else:
            destination = event["destination"]
            event["probe_label"] = register_labels[destination["bank"], destination["addr"]]
    audit = {"version": VERSION, "graph_body_sha256": _body_digest(graph), "output_index": 0,
        "output_reference": copy.deepcopy(graph["outputs"][0]), "root": root, "events": ordered,
        "contributing_cycles": sorted({event["cycle"] for event in ordered}),
        "product_events": products, "observation": observation,
        "scope": "Symbolic provenance selects probes and event cycles only; numeric values must come from RTL witness CSV.",
        "read_semantics": "Bank read uses latest write strictly before its cycle; all writes at one cycle occur simultaneously."}
    result = copy.deepcopy(graph)
    result["observation"] = observation
    result["decoder_trace_audit"] = audit
    return result, copy.deepcopy(audit)


def _observed_rows(witness):
    path = Path(witness["csv"])
    with path.open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    rows = [{key: int(value) if re.fullmatch(r"-?\d+", value or "") else value
             for key, value in row.items()} for row in raw]
    if "rows" in witness and witness["rows"] != rows:
        raise ValueError("Witness CSV differs from the supplied observed rows")
    return path, rows


def summarize_witness(graph, compiled, witness):
    """Return contributing C00 events with actual CSV values and RTL locations.

    This does not fill missing measurements, reconstruct optimized-away wires,
    or substitute software arithmetic. Missing/unknown observations fail closed.
    ``status`` concerns trace completeness; numerical pass/fail remains the
    unchanged independent witness testbench's ``witness_status``.
    """
    _, audit = prepare_observation(graph)
    if graph.get("decoder_trace_audit") != audit or graph.get("observation") != audit["observation"]:
        raise ValueError("Prepared probe audit changed or does not match the graph")
    if witness.get("observation") != audit["observation"] or witness.get("registers_only"):
        raise ValueError("Witness did not observe the required complete probe set")
    path, rows = _observed_rows(witness)
    by_cycle = defaultdict(list)
    for row in rows:
        if row.get("busy_before") == 1:
            by_cycle[row.get("pc_before")].append(row)
    def number(row, key):
        value = row.get(key)
        if type(value) is not int:
            raise ValueError(f"Missing/unknown RTL observation: {key}")
        return value
    def rtl_ref(reference):
        return {**reference, "rtl_bank": compiled["source_to_rtl_banks"][reference["bank"]],
                "rtl_register": f"{compiled['source_to_rtl_banks'][reference['bank']]}[{reference['addr']}]"}
    slot_labels = {(ref["bank"], ref["addr"]): label for label, ref in audit["observation"]["registers"].items()}
    events = []
    for symbolic in audit["events"]:
        matches = by_cycle[symbolic["cycle"]]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one active witness row for contributing cycle{symbolic['cycle']}")
        row = matches[0]
        event = copy.deepcopy(symbolic)
        event["edge"] = number(row, "edge")
        label = event["probe_label"]
        if "unit" in event:
            event["rtl_unit"] = compiled["source_to_rtl_units"][event["unit"]]
            event["observed_operands"] = {port: number(row, f"{label}_{port}_before") for port in ("a", "b")}
            event["observed_result"] = number(row, f"{label}_y_before")
            event["operand_storage"] = {port: {**rtl_ref(ref), "observed_before": number(row,
                slot_labels[ref["bank"], ref["addr"]]+"_before")} for port, ref in event["operands"].items() if "bank" in ref}
        else:
            event["destination"] = rtl_ref(event["destination"])
            event["observed_before"] = number(row, label+"_before")
            event["observed_after"] = number(row, label+"_after")
        event["numeric_evidence"] = {"csv": str(path.resolve()), "edge": event["edge"], "probe_label": label}
        events.append(event)
    published = [row for row in rows if row.get("out_valid_after") == 1]
    if len(published) != 1:
        raise ValueError("Expected exactly one observed publication of C00")
    return {"version": VERSION, "status": "complete", "witness_status": witness.get("status"),
        "graph_body_sha256": audit["graph_body_sha256"], "csv": str(path.resolve()),
        "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "events": events,
        "products": [event for event in events if event["kind"] == "mul"],
        "combinations": [event for event in events if event["kind"] == "add"],
        "stores": [event for event in events if event["kind"] == "store"],
        "output": {**rtl_ref(audit["output_reference"]), "edge": number(published[0], "edge"),
                   "observed_value": number(published[0], "c00_after")},
        "numeric_source": "Saved RTL simulation CSV only; symbolic traversal does not calculate numeric results.",
        "scope": "One C00 witness trace; functional acceptance belongs to the independent complete-matrix verification.",
        "sampling": witness.get("sampling")}
