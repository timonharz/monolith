"""Auditable stateful reorganization of a scheduled running-sum datapath.

The rewrite consumes an existing architecture record. It recognizes each
output's actual accumulator feedback, multiplication inputs and K indices,
then redirects those existing events to two registers and appends a merge.
It does not emit RTL, invoke a compiler, or substitute a complete datapath.
Generated records and negative controls are explicitly excluded from training.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path

from .corpus_scaling_backend import validate_graph


REWRITE_VERSION = "monolith-even-odd-accumulator-rewrite-v1"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _load(graph):
    value = json.loads(Path(graph).read_text()) if isinstance(graph, (str, Path)) else copy.deepcopy(graph)
    if not isinstance(value, dict):
        raise ValueError("The rewrite requires an architecture JSON object")
    report = validate_graph(value)
    if not report["valid"]:
        raise ValueError("Invalid input architecture: " + "; ".join(report["errors"]))
    return value


def multiplication_events(graph):
    """Exact arithmetic event inventory; metadata and unused units do not enter it."""
    units = {unit["id"]: unit for unit in graph["units"]}
    return [{"cycle": cycle, "unit": name, "primitive": units[name], "operands": operands}
            for cycle, step in enumerate(graph["cycles"])
            for name, operands in sorted(step.get("bindings", {}).items())
            if units[name]["kind"] == "mul"]


def _recognize(graph):
    """Fail closed unless every output is precisely one local K recurrence."""
    n = graph["size"]
    if n != 4:
        raise ValueError("This audited rewrite is scoped to 4x4 matmul")
    banks = {bank["id"]: bank for bank in graph["banks"]}
    units = {unit["id"]: unit for unit in graph["units"]}
    by_slot = defaultdict(list)
    for cycle, step in enumerate(graph["cycles"]):
        for write_index, write in enumerate(step.get("writes", [])):
            by_slot[write["bank"], write["addr"]].append((cycle, write_index, write))
    outputs = graph["outputs"]
    slots = [(ref["bank"], ref["addr"]) for ref in outputs]
    if len(set(slots)) != n*n:
        raise ValueError("Each output must have its own accumulator storage slot")
    if set(by_slot) != set(slots):
        raise ValueError("Unexpected non-accumulator writes; no partial rewrite is permitted")
    records, used_adders, recognized_bindings = [], set(), defaultdict(set)
    for output_index, accumulator in enumerate(outputs):
        slot = accumulator["bank"], accumulator["addr"]
        bank = banks[slot[0]]
        if bank["width"] != 32 or bank.get("init") != 0:
            raise ValueError("Running accumulators require explicit zero initialization and width32")
        writes = by_slot[slot]
        if len(writes) != n:
            raise ValueError("Each output must consume exactly four products")
        events, adders, ks = [], set(), []
        i, j = divmod(output_index, n)
        for cycle, write_index, write in writes:
            bindings = graph["cycles"][cycle]["bindings"]
            if set(write["value"]) != {"unit"}:
                raise ValueError("Running-sum write must come from an explicit add primitive")
            adder = write["value"]["unit"]
            primitive = units[adder]
            if primitive["kind"] != "add" or primitive["width"] != 32:
                raise ValueError("Running-sum write must use a32-bit add primitive")
            if primitive["input_widths"] != {"a": 32, "b": 32}:
                raise ValueError("Running-sum operands must be32-bit signed values")
            ports = bindings[adder]
            feedback = [port for port, ref in ports.items() if ref == accumulator]
            if len(feedback) != 1:
                raise ValueError("Expected exactly one read of the same local accumulator")
            feedback_port = feedback[0]
            product_port = "b" if feedback_port == "a" else "a"
            product_ref = ports[product_port]
            if set(product_ref) != {"unit"} or units[product_ref["unit"]]["kind"] != "mul":
                raise ValueError("The other recurrence operand must be one multiplication result")
            multiplier = product_ref["unit"]
            if units[multiplier]["width"] < 16:
                raise ValueError("Signed INT8 products need at least16 output bits; truncated products are unsupported")
            product_inputs = bindings[multiplier]
            tensor_indices = {}
            for ref in product_inputs.values():
                if set(ref) != {"bank", "addr"}:
                    raise ValueError("Multiply inputs must route directly from the original A/B tensors")
                source_bank = banks[ref["bank"]]
                tensor = source_bank.get("tensor")
                if tensor not in {"A", "B"} or tensor in tensor_indices:
                    raise ValueError("Each product needs one A and one B operand")
                tensor_indices[tensor] = source_bank["tensor_indices"][str(ref["addr"])]
            a_row, a_k = divmod(tensor_indices["A"], n)
            b_k, b_col = divmod(tensor_indices["B"], n)
            if a_row != i or b_col != j or a_k != b_k:
                raise ValueError("Product routes do not implement this output's A[i,k]B[k,j] term")
            events.append({"cycle": cycle, "write_index": write_index, "k": a_k,
                "adder": adder, "multiplier": multiplier, "feedback_port": feedback_port,
                "product_port": product_port, "original_write": copy.deepcopy(write)})
            recognized_bindings[cycle].update((adder, multiplier))
            adders.add(adder)
            ks.append(a_k)
        if sorted(ks) != list(range(n)):
            raise ValueError("An output repeats or omits a K product")
        if len(adders) != 1 or adders & used_adders:
            raise ValueError("This rewrite requires one dedicated physical adder per output recurrence")
        used_adders.update(adders)
        records.append({"output_index": output_index, "original_accumulator": accumulator,
                        "adder": next(iter(adders)), "events": events})
    for cycle, step in enumerate(graph["cycles"]):
        if set(step.get("bindings", {})) != recognized_bindings[cycle]:
            raise ValueError("Unexpected active operation outside the recognized recurrences")
    if len(multiplication_events(graph)) != n*n*n:
        raise ValueError("Exactly64 distinct physical multiplication events are required")
    return records


def rewrite_split_sums(graph):
    """Replace each recognized local recurrence with even/odd state and a merge.

    Reads a dict or JSON file and returns a detached architecture object. The
    original multiply events, operand bindings, units and cycle positions are
    retained byte-for-byte in their canonical JSON inventory. Only accumulator
    feedback, write destinations, extra state, and a final merge step change.
    """
    original = _load(graph)
    records = _recognize(original)
    changed = copy.deepcopy(original)
    before = multiplication_events(original)
    occupied = {item["id"] for item in changed["banks"] + changed["units"]}
    merge_bindings, merge_writes = {}, []
    def fresh(base):
        name, suffix = base, 1
        while name in occupied:
            name = f"{base}_{suffix}"
            suffix += 1
        occupied.add(name)
        return name
    for record in records:
        output = record["output_index"]
        partials = {}
        for parity in ("even", "odd"):
            name = fresh(f"split_{parity}_{output}")
            changed["banks"].append({"id": name, "width": 32, "depth": 1,
                                    "read_ports": 1, "write_ports": 1, "init": 0})
            partials[parity] = {"bank": name, "addr": 0}
        for event in record["events"]:
            parity = "even" if event["k"] % 2 == 0 else "odd"
            step = changed["cycles"][event["cycle"]]
            step["bindings"][event["adder"]][event["feedback_port"]] = copy.deepcopy(partials[parity])
            write = step["writes"][event["write_index"]]
            write["bank"], write["addr"] = partials[parity]["bank"], 0
            event["partial_register"] = copy.deepcopy(partials[parity])
            event["parity"] = parity
        # Reuse the already present adder; no extra arithmetic hardware is added.
        merge_bindings[record["adder"]] = {"a": copy.deepcopy(partials["even"]),
                                           "b": copy.deepcopy(partials["odd"])}
        merge_writes.append({**copy.deepcopy(record["original_accumulator"]),
                             "value": {"unit": record["adder"]}})
        record["partials"] = partials
    merge_cycle = len(changed["cycles"])
    changed["cycles"].append({"bindings": merge_bindings, "writes": merge_writes})
    after = multiplication_events(changed)
    if before != after:
        raise AssertionError("Rewrite changed multiplication events")
    report = validate_graph(changed)
    if not report["valid"]:
        raise ValueError("Rewrite produced an unsupported schedule: " + "; ".join(report["errors"]))
    changed["provenance"] = {**changed.get("provenance", {}),
        "record_class": "generated_experimental_candidate", "authentic_source": False,
        "training_eligible": False, "excluded_training": True, "neural_discovery": False,
        "parent_architecture_sha256": _digest(original),
        "construction": "Programmatic even/odd accumulator split and explicit final merge"}
    changed["rewrite_audit"] = {"version": REWRITE_VERSION,
        "input_architecture_sha256": _digest(original), "input_program_cycles": len(original["cycles"]),
        "output_program_cycles": len(changed["cycles"]), "merge_cycle": merge_cycle,
        "multiplication_events_preserved": True, "multiplication_event_count": len(before),
        "multiplication_events_sha256": _digest(before), "new_partial_registers": 2*len(records),
        "new_arithmetic_units": 0, "output_recurrences": records,
        "proof_scope": "Structural recognition and exact unchanged multiply-event inventory; mathematical/RTL correctness must be checked independently"}
    observed_output = original.get("observation", {}).get("output_index", 0)
    observation_record = records[observed_output]
    product_names = sorted({event["multiplier"] for event in observation_record["events"]})
    changed["observation"] = {
        "output_index": observed_output,
        "registers": {**copy.deepcopy(observation_record["partials"]),
                      "merged": copy.deepcopy(observation_record["original_accumulator"])},
        "products": copy.deepcopy(original.get("observation", {}).get("products",
            {f"product{index}": name for index, name in enumerate(product_names)})),
        "combinations": {"accumulate_or_merge": observation_record["adder"]},
        "scope": "Signal selection only; trace values must come from running RTL"}
    return changed


def bypass_partial_sum(graph, parity="odd"):
    """Make a compile-valid negative control that omits one useful partial sum."""
    if parity not in {"even", "odd"}:
        raise ValueError("parity must be even or odd")
    candidate = _load(graph)
    audit = candidate.get("rewrite_audit", {})
    if audit.get("version") != REWRITE_VERSION:
        raise ValueError("Negative control requires a recorded split-sum rewrite")
    step = candidate["cycles"][audit["merge_cycle"]]
    port = "a" if parity == "even" else "b"
    for record in audit["output_recurrences"]:
        operands = step["bindings"][record["adder"]]
        if operands[port] != record["partials"][parity]:
            raise ValueError("Recorded partial sum is no longer the actual merge operand")
        operands[port] = {"const": 0, "width": 32}
    candidate["provenance"].update(record_class="verification_only_negative_control",
        training_eligible=False, excluded_training=True, neural_discovery=False)
    candidate["negative_control"] = {"kind": "bypass_partial_sum", "bypassed_parity": parity,
        "merge_cycle": audit["merge_cycle"], "affected_outputs": len(audit["output_recurrences"]),
        "expected_witness_C00": 26 if parity == "odd" else 44,
        "correct_witness_C00": 70}
    report = validate_graph(candidate)
    if not report["valid"]:
        raise ValueError("Negative control is structurally invalid: " + "; ".join(report["errors"]))
    return candidate


def rename_graph(graph):
    """Cosmetic negative control: consistently rename physical resource IDs."""
    changed = _load(graph)
    mapping = {item["id"]: f"renamed_resource_{index}"
               for index, item in enumerate(changed["banks"]+changed["units"])}
    def references(value):
        if isinstance(value, dict):
            return {key: mapping.get(item, item)
                    if key in {"bank", "unit", "adder", "multiplier"} and isinstance(item, str)
                    else references(item) for key, item in value.items()}
        if isinstance(value, list):
            return [references(item) for item in value]
        return value
    changed = references(changed)
    for item in changed["banks"]+changed["units"]:
        item["id"] = mapping[item["id"]]
    for step in changed["cycles"]:
        step["bindings"] = {mapping[name]: operands for name, operands in step.get("bindings", {}).items()}
    if "observation" in changed:
        for category in ("products", "combinations"):
            changed["observation"][category] = {label: mapping[name]
                for label, name in changed["observation"].get(category, {}).items()}
    changed["cosmetic_control"] = {"kind": "rename_only", "resource_count": len(mapping),
                                   "expected_new_active_architecture": False}
    return changed


def add_unused_unit(graph):
    """Cosmetic negative control: add a unit with no scheduled work or output path."""
    changed = _load(graph)
    occupied = {item["id"] for item in changed["banks"]+changed["units"]}
    name = "unused_multiplier"
    while name in occupied:
        name += "_extra"
    changed["units"].append({"id": name, "kind": "mul", "width": 16,
                             "input_widths": {"a": 8, "b": 8}})
    changed["cosmetic_control"] = {"kind": "unused_unit", "unit": name,
                                   "expected_new_active_architecture": False}
    return changed
