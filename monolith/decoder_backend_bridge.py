"""Lossless scheduled-compute lowering from decoder v0.3 IR to the gated backend.

This is a representation adapter, not a proposer, scheduler, or repair pass.  A
legacy MAC is decomposed into a same-cycle multiply/add pair, with its original
destination register as the only state.  Output capture uses the accepted
backend's fixed transaction boundary; the older compiler's drain controller is
not reproduced.  Observed source records have no executable semantics here.
"""
from __future__ import annotations

import copy
import hashlib
import json

from .architecture_graph import require_valid_architecture
from .corpus_scaling_backend import SCHEMA, validate_graph


VERSION = "decoder-scheduled-backend-bridge-v1"
_LIMITS = {"max_units": "unit_count", "max_compute_units": "unit_count",
           "max_banks": "bank_count", "max_storage_bits": "storage_bits",
           "max_register_bits": "storage_bits", "max_cycles": "cycles"}


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _reference(value, width):
    if "const" in value:
        return {"const": 0, "width": width}
    return copy.deepcopy(value)


def adapt_legacy_graph(graph):
    """Return a scheduled graph plus ``bridge_audit``; never mutate or repair input.

    Structural/data-hazard validation is mandatory.  Mathematical correctness is
    deliberately left to the caller's independent RTL verifier, so an incorrect
    decoder proposal cannot be silently corrected by this bridge.  Unsupported
    representations raise ``ValueError`` and do not produce a fallback graph.
    """
    if not isinstance(graph, dict):
        raise ValueError("Decoder bridge requires a JSON object")
    if graph.get("mode") != "executable":
        raise ValueError("Decoder bridge requires executable IR; observed source graphs are not programs")
    source = copy.deepcopy(graph)
    source_hash = _digest(source)
    analysis = require_valid_architecture(source, check_function=False)
    constraints = source.get("constraints", {})
    if not isinstance(constraints, dict):
        raise ValueError("Legacy constraints must be an object")
    for key, limit in constraints.items():
        if key not in _LIMITS or type(limit) is not int or limit < 1:
            raise ValueError(f"Unsupported legacy constraint {key!r}")
        if analysis[_LIMITS[key]] > limit:
            raise ValueError(f"Legacy graph exceeds {key}; the bridge cannot repair it")

    source_banks = [node for node in source["nodes"] if node["kind"] == "bank"]
    source_units = [node for node in source["nodes"] if node["kind"] != "bank"]
    reserved = {node["id"] for node in source["nodes"] + source.get("hierarchy", [])}
    banks, bank_audit, units, unit_audit, expansion = [], [], [], [], {}
    for node in source_banks:
        bank = {key: node[key] for key in ("id", "width", "depth", "read_ports", "write_ports")}
        tensor, mapping = node.get("tensor"), node.get("tensor_indices", {})
        if tensor in ("A", "B") and mapping:
            if len(mapping) != node["depth"]:
                raise ValueError(f"Partially mapped input bank {node['id']} cannot be lowered without changing storage")
            bank.update(tensor=tensor, tensor_indices=copy.deepcopy(mapping))
            initialization = "exact signed8 tensor bindings"
        else:
            # The legacy RTL compiler zero-loads all slots without A/B bindings
            # at transaction acceptance, including completely unused input banks.
            bank["init"] = 0
            initialization = "zero at transaction acceptance, matching legacy compiler"
        banks.append(bank)
        bank_audit.append({"source_id": node["id"], "compiled_id": bank["id"],
                           "width": bank["width"], "depth": bank["depth"],
                           "read_ports": bank["read_ports"], "write_ports": bank["write_ports"],
                           "transaction_initialization": initialization,
                           "source_node": copy.deepcopy(node)})

    for node in source_units:
        name, kind = node["id"], node["kind"]
        if kind == "mac":
            stem, suffix = f"{name}__mul8", 0
            product = stem
            while product in reserved:
                suffix += 1
                product = f"{stem}_{suffix}"
            reserved.add(product)
            expansion[name] = [product, name]
            lowered = [{"id": product, "kind": "mul", "width": 32,
                        "input_widths": {"a": 8, "b": 8}},
                       {"id": name, "kind": "add", "width": 32,
                        "input_widths": {"a": 32, "b": 32}}]
            rule = "signed8 product sign-extended to32, then add32 in the same cycle"
        else:
            expansion[name] = [name]
            operand_width = 8 if kind == "mul" else 32
            lowered = [{"id": name, "kind": kind, "width": 32,
                        "input_widths": {"a": operand_width, "b": operand_width}}]
            rule = "direct primitive lowering"
        units.extend(lowered)
        unit_audit.append({"source_node": copy.deepcopy(node), "generic_units": copy.deepcopy(lowered),
                           "rule": rule, "added_state_bits": 0})

    cycles = [{"bindings": {}, "writes": []} for _ in range(analysis["cycles"])]
    operation_audit = []
    for index, operation in enumerate(source["program"]):
        name, kind, cycle = operation["unit"], operation["op"], operation["cycle"]
        if kind == "mac":
            product, accumulator = expansion[name]
            bindings = {product: {port: _reference(operation[port], 8) for port in ("a", "b")},
                        accumulator: {"a": {"unit": product},
                                      "b": _reference(operation.get("c", {"const": 0}), 32)}}
        else:
            width = 8 if kind == "mul" else 32
            bindings = {name: {port: _reference(operation[port], width) for port in ("a", "b")}}
        write = {**copy.deepcopy(operation["dst"]), "value": {"unit": name}}
        cycles[cycle]["bindings"].update(bindings)
        cycles[cycle]["writes"].append(write)
        operation_audit.append({"source_operation_index": index, "source_operation": copy.deepcopy(operation),
                                "source_cycle": cycle, "compiled_cycle": cycle,
                                "generic_units": list(expansion[name]),
                                "bindings": copy.deepcopy(bindings), "write": copy.deepcopy(write),
                                "implicit_c_zero": kind == "mac" and "c" not in operation,
                                "added_state_bits": 0})

    used_edges = {tuple(edge) for edge in analysis["used_edges"]}
    routes = []
    unit_kinds = {node["id"]: node["kind"] for node in source_units}
    for edge in source.get("edges", []):
        lowered = copy.deepcopy(edge)
        if unit_kinds.get(edge["dst"]) == "mac":
            if edge["port"] in ("a", "b"):
                lowered["dst"] = expansion[edge["dst"]][0]
            else:  # Legacy MAC c becomes the generic adder's b port.
                lowered["port"] = "b"
        routes.append({"source_route": copy.deepcopy(edge), "compiled_route": lowered,
                       "used_by_program": (edge["src"], edge["dst"], edge["port"]) in used_edges})
    internal_routes = [{"src": mapped[0], "dst": mapped[1], "port": "a", "width": 32,
                        "reason": "same-cycle MAC primitive decomposition; no register"}
                       for mapped in expansion.values() if len(mapped) == 2]

    n = source["workload"]["size"]
    outputs, output_audit = [], []
    for index in range(n*n):
        bank, address = analysis["tensor_slots"]["C"][index]
        reference = {"bank": bank, "addr": address}
        outputs.append(reference)
        output_audit.append({"output_index": index, "row": index // n, "column": index % n,
                             "source_bank": bank, "source_address": address,
                             "compiled_reference": copy.deepcopy(reference)})
    old_drain = max((len(node.get("tensor_indices", {})) + node["read_ports"]-1) // node["read_ports"]
                    for node in source_banks if node.get("tensor") == "C")
    result = {"schema": SCHEMA, "size": n, "banks": banks, "units": units,
              "cycles": cycles, "outputs": outputs,
              "provenance": {"kind": "generated_decoder_bridge_candidate", "authentic_source": False,
                             "training_eligible": False, "excluded_training": True,
                             "inference_only": True, "evidence_tier": "generated_candidate",
                             "bridge_version": VERSION, "source_graph_sha256": source_hash,
                             "origin_provenance": copy.deepcopy(source.get("provenance", {}))}}
    target_analysis = validate_graph(result)
    if not target_analysis["valid"]:
        raise ValueError("Scheduled backend rejected exact lowering: " + "; ".join(target_analysis["errors"]))
    result["bridge_audit"] = {
        "version": VERSION, "source_graph_sha256": source_hash,
        "source_schema": source["schema_version"], "target_schema": SCHEMA,
        "repairs": [], "architecture_fallback_used": False,
        "mathematical_correctness_checked": False,
        "program_cycles": analysis["cycles"], "program_cycles_preserved": True,
        "rescheduled_operations": 0, "added_bank_storage_bits": 0,
        "bank_storage_bits": target_analysis["bank_storage_bits"],
        "legacy_unit_count": len(source_units), "generic_unit_count": len(units),
        "added_generic_units_from_mac_decomposition": len(units)-len(source_units),
        "banks": bank_audit, "units": unit_audit, "operations": operation_audit,
        "routes": routes, "internal_combinational_routes": internal_routes,
        "inactive_route_policy": "Retained in this audit; only scheduled bindings become backend mux connections",
        "outputs": output_audit, "source_hierarchy": copy.deepcopy(source.get("hierarchy", [])),
        "source_constraints": copy.deepcopy(constraints),
        "constraint_scope": "Validated against original legacy resources; a MAC counts as one legacy unit",
        "source_transformations": copy.deepcopy(source.get("transformations", [])),
        "compiler_decisions": [
            "Preserve explicit bank resources, input/output addresses, operations and compute-cycle schedule",
            "Lower each MAC to same-cycle signed8 multiply and add32, with no added state",
            "Use explicit zero transaction initialization for non-input slots, as in the legacy compiler",
            "Flatten containment groups; preserve their original metadata in the audit",
            "Use the accepted backend's one-edge parallel output snapshot after the supplied program"],
        "transaction_boundary": {
            "program_read_write_ports_preserved": True,
            "accepted_backend_output_snapshot_cycles": 1,
            "legacy_compiler_output_drain_cycles": old_drain,
            "expected_backend_latency_cycles": target_analysis["expected_latency_cycles"],
            "boundary_is_model_decision": False,
            "scope": "Compute schedule preserved; legacy output drain controller is not reproduced"}}
    return result
