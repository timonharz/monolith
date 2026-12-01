"""Inspect register and combinational dependencies in optimized mapped hardware.

This module does not infer useful work from a register's hold-mux feedback.
Its cones establish structural reachability, to be combined with observed
pre/post-mapping RTL traces and a numerical branch-bypass negative control.
No keep/dont_touch attributes or extra synthesis transformations are applied.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re


VERSION = "monolith-datapath-mapped-dependencies-v1"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _groups(text, kind):
    """Read balanced Liberty groups without treating strings/comments as braces."""
    quoted = r'"(?:\\[\s\S]|[^"\\])*"'
    text = re.sub(quoted + r'|/\*.*?\*/|//[^\n]*',
                  lambda m: m.group() if m.group().startswith('"') else " ", text, flags=re.S)
    header = re.compile(r'\b' + re.escape(kind) + r'\s*\(\s*([^)]*)\)\s*\{')
    tokens = re.compile(quoted + r'|[{}]')
    cursor = 0
    while match := header.search(text, cursor):
        depth = 1
        for token in tokens.finditer(text, match.end()):
            if token.group() == "{":
                depth += 1
            elif token.group() == "}":
                depth -= 1
                if depth == 0:
                    yield match.group(1).strip().strip('"'), text[match.end():token.start()]
                    cursor = token.end()
                    break
        else:
            raise ValueError(f"Unbalanced Liberty {kind} group")


@lru_cache(maxsize=8)
def _library_cells(path, digest):
    del digest
    cells = {}
    for name, body in _groups(Path(path).read_text(), "cell"):
        pins = {}
        for pin, content in _groups(body, "pin"):
            direction = re.search(r'\bdirection\s*:\s*(input|output|inout)\s*;', content)
            if direction:
                pins[pin] = direction.group(1)
        ff = list(_groups(body, "ff"))
        latches = list(_groups(body, "latch"))
        other_state = list(_groups(body, "statetable")) or re.search(r'\b(?:ff_bank|latch_bank)\s*\(', body)
        data_pin = None
        if ff:
            if len(ff) != 1:
                raise ValueError(f"Multiple FF groups are unsupported: {name}")
            state = re.search(r'\bnext_state\s*:\s*"\s*([A-Za-z_][A-Za-z0-9_]*)\s*"', ff[0][1])
            if state:
                data_pin = state.group(1)
        cells[name] = {"kind": "ff" if ff else "latch" if latches else "unsupported_state" if other_state else "comb",
                       "pins": pins, "data_pin": data_pin}
    if not cells:
        raise ValueError("No cells parsed from Liberty")
    return cells


class _MappedGraph:
    def __init__(self, design, catalog):
        self.design, self.catalog = design, catalog
        self.drivers = {}
        self.q_owner = {}
        self.data_inputs = {}
        self.ff_cells = set()
        self.input_bits = {bit for port in design.get("ports", {}).values()
                           if port["direction"] == "input" for bit in port["bits"] if isinstance(bit, int)}
        self.errors = []
        for name, cell in design["cells"].items():
            definition = catalog.get(cell["type"])
            if definition is None:
                self.errors.append(f"Unresolved mapped cell type {cell['type']}")
                continue
            if definition["kind"] not in {"ff", "comb"}:
                self.errors.append(f"Unsupported sequential cell: {name}")
                continue
            connections, directions = cell["connections"], definition["pins"]
            if any(pin not in directions for pin in connections):
                self.errors.append(f"Unknown mapped pin on {name}")
                continue
            outputs = [bit for pin, bits in connections.items() if directions[pin] == "output"
                       for bit in bits if isinstance(bit, int)]
            inputs = [bit for pin, bits in connections.items() if directions[pin] == "input" for bit in bits]
            if definition["kind"] == "ff":
                data = definition["data_pin"]
                if data is None or data not in connections:
                    self.errors.append(f"Unsupported FF next_state expression: {name}")
                    continue
                self.ff_cells.add(name)
                self.data_inputs[name] = connections[data]
                for bit in outputs:
                    if bit in self.q_owner and self.q_owner[bit] != name:
                        self.errors.append(f"Multiple register drivers on net bit {bit}")
                    self.q_owner[bit] = name
            for bit in outputs:
                if bit in self.drivers:
                    self.errors.append(f"Multiple drivers on mapped bit {bit}")
                self.drivers[bit] = (name, definition["kind"], tuple(inputs))
        self._cone_cache = {}

    def direct_register(self, bit):
        """Resolve only FF outputs or unary combinational buffer/inverter paths."""
        seen = set()
        while isinstance(bit, int) and bit not in seen:
            if bit in self.q_owner:
                return self.q_owner[bit]
            seen.add(bit)
            driver = self.drivers.get(bit)
            if not driver or driver[1] != "comb" or len(driver[2]) != 1:
                return None
            bit = driver[2][0]
        return None

    def cone(self, bit, visiting=None):
        """Reach FF outputs, stopping at every sequential boundary."""
        if not isinstance(bit, int):
            return frozenset()
        if bit in self.q_owner:
            return frozenset([self.q_owner[bit]])
        if bit in self._cone_cache:
            return self._cone_cache[bit]
        if bit in self.input_bits:
            return frozenset()
        visiting = set() if visiting is None else visiting
        if bit in visiting:
            raise ValueError(f"Combinational cycle at mapped net bit {bit}")
        driver = self.drivers.get(bit)
        if not driver:
            raise ValueError(f"Undriven mapped net bit {bit}")
        if driver[1] != "comb":
            raise ValueError(f"Unrecognized sequential boundary at mapped bit {bit}")
        visiting.add(bit)
        result = frozenset().union(*(self.cone(source, visiting) for source in driver[2]))
        visiting.remove(bit)
        self._cone_cache[bit] = result
        return result

    def net(self, name):
        return self.design.get("netnames", {}).get(name, {}).get("bits")


def inspect_mapped_dependencies(graph, compiled, mapped_json, *, liberty=None,
                                requirements=None, output_path=None):
    """Inspect final mapped cells using explicit graph/compiler resource bindings.

    Requirement IDs may be a bank ID or an exact ``bank[address]`` slot ID.
    Supported checks: feedback:[ID], distinct:[[ID,ID]], dependencies:[{from,to}],
    only_sources:[{to,allowed:[ID]}], and no_extra_storage:bool. ``only_sources``
    also permits the target's hold feedback and named transaction controller.
    Missing/optimized-away names produce failed checks, not invented registers.
    """
    if liberty is None:
        from .real_timing import default_liberty
        liberty = default_liberty()
    if liberty is None:
        raise ValueError("Mapped dependency inspection requires the actual Liberty")
    mapped_json, liberty = Path(mapped_json).resolve(), Path(liberty).resolve()
    raw = json.loads(mapped_json.read_text())
    top = compiled["top"]
    if top not in raw["modules"]:
        raise ValueError(f"Mapped top not found: {top}")
    model = _MappedGraph(raw["modules"][top], _library_cells(str(liberty), _sha(liberty)))
    if model.errors:
        raise ValueError("; ".join(model.errors))
    slots, banks = {}, {}
    register_ids = {}
    for bank in graph["banks"]:
        name, prefix = bank["id"], compiled["source_to_rtl_banks"][bank["id"]]
        bank_registers = set()
        for address in range(bank["depth"]):
            slot_id = f"{name}[{address}]"
            netname = f"{prefix}[{address}]"
            bits = model.net(netname)
            if bits is None and bank["depth"] == 1:
                netname, bits = prefix, model.net(prefix)
            owners = [model.direct_register(bit) for bit in bits or []]
            registers = {owner for owner in owners if owner is not None}
            bank_registers.update(registers)
            slots[slot_id] = {"bank": name, "address": address, "mapped_netname": netname,
                "netname_survives": bits is not None, "logical_width": bank["width"],
                "mapped_signal_width": len(bits or []), "register_cells": sorted(registers),
                "physical_register_cells": len(registers),
                "constant_bits": sum(not isinstance(bit, int) for bit in bits or []),
                "unresolved_nonconstant_bits": sum(isinstance(bit, int) and owner is None
                    for bit, owner in zip(bits or [], owners)),
                "logical_bits_sharing_register_cells": max(0, sum(owner is not None for owner in owners)-len(registers))}
            register_ids[slot_id] = registers
        banks[name] = {"slots": [f"{name}[{i}]" for i in range(bank["depth"])],
                       "register_cells": sorted(bank_registers), "physical_register_cells": len(bank_registers)}
        register_ids[name] = bank_registers
    named_registers = {}
    for signal in ("busy", "pc", "out_valid", "c_flat"):
        named_registers[signal] = {owner for bit in model.net(signal) or []
                                  if (owner := model.direct_register(bit)) is not None}
    controller = set().union(*(named_registers[name] for name in ("busy", "pc", "out_valid")))
    upstream = {}
    for key, registers in register_ids.items():
        upstream[key] = set().union(*(model.cone(bit) for name in registers for bit in model.data_inputs[name]))
    for slot_id, row in slots.items():
        row["upstream_register_cells_at_D"] = sorted(upstream[slot_id])
        row["upstream_source_slots_at_D"] = [other for other in slots if register_ids[other] & upstream[slot_id]]
        row["controller_register_cells_at_D"] = sorted(controller & upstream[slot_id])
    dependencies = []
    for target in banks:
        for source in banks:
            common = register_ids[source] & upstream[target]
            if common:
                dependencies.append({"from": source, "to": target, "source_register_cells_in_D_cone": len(common)})
    units = {}
    for unit in graph["units"]:
        name = unit["id"]
        prefix = compiled["source_to_rtl_units"][name]
        signal = prefix+"_y"
        bits = model.net(signal)
        cone = set().union(*(model.cone(bit) for bit in bits or []))
        units[name] = {"kind": unit["kind"], "mapped_output_netname": signal,
                       "output_name_survives": bits is not None,
                       "upstream_source_slots": [slot for slot in slots if register_ids[slot] & cone],
                       "interpretation": "Missing arithmetic output names may be optimized/reassociated; this is not proof an operation vanished"}
    accounted = set().union(*(register_ids[name] for name in banks), *named_registers.values())
    unaccounted = sorted(model.ff_cells - accounted)
    requirements = requirements or {}
    checks = []
    def exists(key):
        return key in register_ids and bool(register_ids[key])
    for key in requirements.get("feedback", []):
        passed = exists(key) and bool(register_ids[key] & upstream[key])
        checks.append({"kind": "structural_feedback", "bank_or_slot": key, "pass": passed,
                       "limitation": "Hold muxes also create feedback; this alone does not prove useful accumulation"})
    for left, right in requirements.get("distinct", []):
        overlap = register_ids.get(left, set()) & register_ids.get(right, set())
        checks.append({"kind": "distinct_register_storage", "left": left, "right": right,
                       "shared_register_cells": sorted(overlap),
                       "pass": exists(left) and exists(right) and not overlap})
    for edge in requirements.get("dependencies", []):
        source, target = edge["from"], edge["to"]
        common = register_ids.get(source, set()) & upstream.get(target, set())
        checks.append({"kind": "combinational_register_dependency", "from": source, "to": target,
                       "source_register_cells_in_D_cone": sorted(common),
                       "pass": exists(source) and exists(target) and bool(common)})
    for item in requirements.get("only_sources", []):
        target, allowed_ids = item["to"], item["allowed"]
        allowed = set(controller) | register_ids.get(target, set())
        for key in allowed_ids:
            allowed.update(register_ids.get(key, set()))
        unexpected = upstream.get(target, set()) - allowed
        checks.append({"kind": "no_other_intermediate_register_dependency", "to": target,
                       "allowed_sources": allowed_ids, "unexpected_register_cells": sorted(unexpected),
                       "pass": exists(target) and all(exists(key) for key in allowed_ids) and not unexpected})
    if requirements.get("no_extra_storage"):
        checks.append({"kind": "all_state_accounted_by_graph_banks_and_boundary_controller",
                       "unaccounted_register_cells": unaccounted, "pass": not unaccounted})
    result = {"version": VERSION, "status": "pass" if all(c["pass"] for c in checks) else "fail",
        "mapped_json": str(mapped_json), "mapped_sha256": _sha(mapped_json),
        "liberty": str(liberty), "liberty_sha256": _sha(liberty),
        "top": top, "total_mapped_register_cells": len(model.ff_cells),
        "slots": slots, "banks": banks, "units": units,
        "bank_dependencies": dependencies, "unaccounted_register_cells": unaccounted,
        "boundary_controller_registers": {k: sorted(v) for k, v in named_registers.items()},
        "requirements": requirements, "checks": checks,
        "scope": "Structural mapped-cell connectivity with FF boundaries. Conservative combinational cones do not establish sensitized functional influence or exact arithmetic grouping; use RTL traces and branch-bypass numerical failure alongside this evidence.",
        "preservation_attributes_added": False, "compiler_or_synthesis_changes": False}
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    return result
