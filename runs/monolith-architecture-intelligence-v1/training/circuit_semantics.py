"""Semantic primitive inputs and source-resolved edit regions; never performance labels."""
import copy
import math
from collections import defaultdict

from circuit_graph import extract as primitive_extract, geometry

SCHEMA = "yosys-source-semantic-view-v2"
# Tool-defined primitive pin names, not user-defined RTL identifiers.
PINS = ("A", "B", "S", "Y", "D", "Q", "CLK", "EN", "ARST", "SRST", "AD", "ALOAD", "ADDR", "DATA")
FLAGS = ("A_SIGNED", "B_SIGNED", "CLK_POLARITY", "ALOAD_POLARITY", "CLK_ENABLE",
         "CE_OVER_SRST", "ARST_POLARITY", "SRST_POLARITY", "EN_POLARITY")
LITERALS = ("ARST_VALUE", "SRST_VALUE", "INIT_VALUE", "PRIORITY_MASK", "COLLISION_X_MASK", "TRANSPARENCY_MASK")
EDIT_KINDS = ("share_column_parity", "set_parameter", "split_byte_update", "set_xor_style",
              "share_arithmetic", "duplicate_arithmetic", "change_pipeline", "replace_logic")
SEMANTIC_FEATURES = tuple([f"pin_{p}_{v}" for p in PINS for v in ("log_width", "known")]
    + [f"flag_{p}_{v}" for p in FLAGS for v in ("value", "known")]
    + [f"literal_{p}_{v}" for p in LITERALS for v in ("log_width", "zero", "one", "x", "z", "one_position", "one_square", "known")])
EDIT_FEATURES = tuple(["op_" + k for k in EDIT_KINDS] + ["relative_width", "split_fraction", "style_loop", "style_reduction",
                     "location_center", "location_span", "operation_fraction", "has_edit"])


def binary(value):
    if not isinstance(value, str) or set(value) - set("01xz"):
        raise ValueError("A literal must use the exact Yosys bit alphabet")
    return value


def semantic_features(node):
    src = node["source_reference"]
    params, ports = src.get("parameters", {}), src.get("connections", {})
    result = []
    for p in PINS:
        result += [math.log1p(len(ports[p])) if p in ports else 0., float(p in ports)]
    for p in FLAGS:
        value = params.get(p)
        if value is not None and (not binary(value) or set(value)-set("01") or int(value, 2) not in (0, 1)):
            raise ValueError("Unsupported non-Boolean primitive flag")
        result += [float(int(value, 2)) if value is not None else 0., float(value is not None)]
    for p in LITERALS:
        value = params.get(p)
        bits = binary(value)[::-1] if value is not None else ""
        width = max(1, len(bits))
        result += [math.log1p(len(bits)), *[bits.count(c)/width for c in "01xz"],
                   sum((i+.5)/width for i,c in enumerate(bits) if c == "1")/width,
                   sum(((i+.5)/width)**2 for i,c in enumerate(bits) if c == "1")/width,
                   float(value is not None)]
    assert len(result) == len(SEMANTIC_FEATURES)
    return result


def enrich(view):
    result = copy.deepcopy(view)
    result["source_schema_version"] = SCHEMA
    result["semantic_feature_names"] = list(SEMANTIC_FEATURES)
    nodes = {n["id"]: n for n in result["nodes"]}
    for n in nodes.values():
        n["semantic_features"] = semantic_features(n)
    paired = defaultdict(list)
    for e in result["edges"]:
        for w in e["connections"]:
            # Interface signal names are not operation semantics. Primitive pins are.
            a = w["source_port"] if nodes[e["src"]]["source_reference"].get("cell_type") else "boundary"
            b = w["target_port"] if nodes[e["dst"]]["source_reference"].get("cell_type") else "boundary"
            rel = w["source_role"]+":"+a+"->"+w["target_role"]+":"+b
            paired[e["src"], e["dst"], rel].append(w)
    result["edges"] = [{"src": a, "dst": b, "relation": r, "width": len(ws),
                        "connections": ws, "wire_geometry": geometry(ws)} for (a,b,r),ws in sorted(paired.items())]
    return result


def extract(raw, top, identity, provenance):
    return enrich(primitive_extract(raw, top, identity, provenance))


def source_region(view, raw, selector):
    """Resolve a named evidence selector, then use only structural membership as input."""
    selected = set()
    scope = selector.get("scope")
    if selector["kind"] == "module":
        selected = {n["id"] for n in view["nodes"] if n["parent"] == scope or n["parent"].startswith(scope+"/")}
    elif selector["kind"] == "signal_cone":
        module = raw["modules"][selector["module"]]
        bits = module["netnames"][selector["signal"]]["bits"]
        start, stop = selector.get("slice", [0,len(bits)])
        if not 0 <= start < stop <= len(bits):
            raise ValueError("Edit selector is outside the actual signal")
        active = set(bits[start:stop])
        cells = [n for n in view["nodes"] if n["parent"] == scope and n["source_reference"].get("cell_type")]
        drivers = defaultdict(list)
        for n in cells:
            s = n["source_reference"]
            for pin, bus in s["connections"].items():
                if s["directions"][pin] == "output":
                    for bit in bus:
                        drivers[bit].append(n)
        pending = list(active)
        while pending:
            for n in drivers[pending.pop()]:
                if n["id"] in selected:
                    continue
                selected.add(n["id"])
                if n["role"] == "sequential":
                    continue
                s = n["source_reference"]
                for pin, bus in s["connections"].items():
                    if s["directions"][pin] == "input":
                        for bit in bus:
                            if bit not in active:
                                active.add(bit)
                                pending.append(bit)
    else:
        raise ValueError("Unknown edit-region selector")
    if not selected:
        raise ValueError("An edit region must resolve to real source nodes")
    return sorted(selected)


def condition_edit(view, raw, program, selectors, arguments=None, constraints=None):
    result = copy.deepcopy(view)
    ops = [p for p in program if p["op"].lower() != "stop"]
    values = [0.] * len(EDIT_FEATURES)
    for p in ops:
        if p["op"] not in EDIT_KINDS:
            raise ValueError("Unsupported typed edit operation")
        values[EDIT_KINDS.index(p["op"])] += 1/max(1,len(ops))
    for k,v in (arguments or {}).items():
        if k not in EDIT_FEATURES[len(EDIT_KINDS):-2] or not isinstance(v,(int,float)) or not math.isfinite(v):
            raise ValueError("Edit features must have declared semantic arguments")
        values[EDIT_FEATURES.index(k)] = float(v)
    values[-2:] = [len(ops)/4, float(bool(ops))]
    affected = sorted(set().union(*(set(source_region(view,raw,s)) for s in selectors))) if selectors else []
    if ops and not affected:
        raise ValueError("A nonempty edit requires an affected source region")
    result["edit_condition"] = {"program": copy.deepcopy(program), "selectors": copy.deepcopy(selectors),
                                "affected_nodes": affected, "feature_names": list(EDIT_FEATURES), "values": values}
    result["condition"] = {"values": copy.deepcopy(constraints or {})}
    return result
