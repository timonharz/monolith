"""Export an edge transition and its observable outputs from flattened Yosys JSON."""

import json
import re
from pathlib import Path


def register_pins(cell, clock):
    """Return Q, D and the optional asynchronous reset sampled at a rising edge."""
    kind, ports, params = cell["type"], cell["connections"], cell["parameters"]
    if kind in {"$dff", "$adff"}:
        assert int(params["CLK_POLARITY"], 2) == 1 and ports["CLK"] == clock
        reset = None
        if kind == "$adff":
            reset = (ports["ARST"], bool(int(params["ARST_POLARITY"], 2)),
                     list(reversed(params["ARST_VALUE"])))
    elif re.fullmatch(r"\$_DFF_P([NP][01])?_", kind):
        assert ports["C"] == clock and len(ports["Q"]) == 1
        reset = None if "R" not in ports else (ports["R"], kind[7] == "P", [kind[8]])
    else:
        raise ValueError(f"Unsupported clocked cell {kind}")
    assert len(ports["D"]) == len(ports["Q"])
    if reset:
        assert len(reset[0]) == 1 and len(reset[2]) == len(ports["Q"])
        assert set(reset[2]) <= {"0", "1"}
    return ports["Q"], ports["D"], reset


def logical_fields(module, qbits, arch):
    nets = module["netnames"]
    fields = {"state": nets["state"]["bits"], "result": module["ports"]["c_flat"]["bits"]}
    names = ("i_idx", "j_idx", "k_idx", "acc") if arch == "sequential" else ("cycle_cnt",)
    fields.update((name, nets[name]["bits"]) for name in names)
    for matrix in "ab":
        for row in range(4):
            bits = nets[f"{matrix}_reg[{row}]"]["bits"]
            assert len(bits) == 32
            fields[f"{matrix}{row}"] = bits
    if arch == "systolic":
        for i in range(4):
            for j in range(4):
                for port, used in (("a", j < 3), ("b", i < 3)):
                    if used:
                        net = f"u_array.g_row[{i}].g_col[{j}].u_pe.{port}_out"
                        fields[f"forward_{port}_{i}_{j}"] = nets[net]["bits"]
    bits = [bit for bus in fields.values() for bit in bus]
    if len(set(bits)) != len(bits) or set(bits) != qbits:
        raise ValueError("Selected fields must name every flip-flop bit exactly once")
    return fields


def export_transition(raw, top, arch, side, out):
    module = json.loads(raw.read_text())["modules"][top]
    ports, cells = module["ports"], module["cells"]
    assert set(ports) == {"clk", "rst_n", "start", "a_in", "b_in", "c_flat", "busy", "done"}
    assert len(ports["c_flat"]["bits"]) == 512
    # Allocate fresh RTLIL bit IDs above every bit in the flattened module.
    maxbit = max(b for n in module["netnames"].values() for b in n["bits"] if isinstance(b, int))
    for cell in cells.values():
        for bus in cell["connections"].values():
            maxbit = max([maxbit] + [b for b in bus if isinstance(b, int)])
    next_bit = {}
    for name, cell in list(cells.items()):
        if cell["type"] == "$scopeinfo":
            del cells[name]
            continue
        if "dff" not in cell["type"].lower():
            continue
        q, d, reset = register_pins(cell, ports["clk"]["bits"])
        del cells[name]
        if reset:
            select, active_high, value = reset
            a, b = (d, value) if active_high else (value, d)
            y = list(range(maxbit + 1, maxbit + 1 + len(q)))
            maxbit += len(q)
            cells[name] = {"hide_name": 1, "type": "$mux", "parameters": {"WIDTH": len(q)},
                           "attributes": {}, "port_directions": {"A": "input", "B": "input",
                           "S": "input", "Y": "output"}, "connections": {"A": a, "B": b, "S": select, "Y": y}}
            d = y
        for bit, value in zip(q, d, strict=True):
            if bit in next_bit:
                raise ValueError("Two state drivers")
            next_bit[bit] = value
    fields = logical_fields(module, set(next_bit), arch)
    for name, q in fields.items():
        for prefix, direction, bits in (("q", "input", q),
                                        ("d", "output", [next_bit[b] for b in q])):
            port = f"{prefix}_{name}"
            ports[port] = {"direction": direction, "bits": bits}
            module["netnames"][port] = {"hide_name": 0, "bits": bits, "attributes": {}}
    # The complete cone is combinational. Reject any unsupported storage or blackbox.
    allowed = {"$_AND_", "$_OR_", "$_NOT_", "$_XOR_", "$mux", "$pmux", "$mul", "$add", "$sub",
               "$eq", "$ne", "$logic_not", "$logic_and", "$logic_or", "$not", "$and", "$or", "$xor",
               "$shift", "$shiftx", "$shl", "$shr", "$sshl", "$sshr", "$lt", "$le", "$ge", "$gt",
               "$reduce_or", "$reduce_and", "$reduce_bool", "$reduce_xor", "$neg", "$bmux", "$bwmux", "$demux"}
    other = {cell["type"] for cell in cells.values()} - allowed
    if other:
        raise ValueError(f"Unsupported residual cell types: {other}")
    # Preserve undefined combinational inputs as independent universal choices, including
    # unreachable mux defaults. Never initialize uncovered storage to a chosen constant.
    nondet = []
    for cell in cells.values():
        for port, bus in cell["connections"].items():
            if cell["port_directions"][port] == "input":
                for index, bit in enumerate(bus):
                    if bit in ("x", "z"):
                        maxbit += 1
                        bus[index] = maxbit
                        nondet.append(maxbit)
    if nondet:
        ports["unknown"] = {"direction": "input", "bits": nondet}
        module["netnames"]["unknown"] = {"hide_name": 0, "bits": nondet, "attributes": {}}
    module["attributes"].pop("top", None)
    out.write_text(json.dumps({"modules": {side: module}}, separators=(",", ":")))
    return {name: len(bus) for name, bus in fields.items()}, len(nondet)
