"""Reset base and exhaustive per-state induction obligations for the two N=4 engines."""

import re


# Encodings from the two original synthesis logs. Closure of these encodings is
# an output obligation, including reset, for arbitrary inputs and data.
ENCODINGS = {"sequential": [1, 8, 4, 16, 2], "systolic": [1, 4, 2, 8]}


def operand(name):
    return re.fullmatch(r"[ab][0-3]", name) is not None


def make_case(arch, phase, shapes, unknown, mutant=False):
    """Construct a combinational miter over all states satisfying the relation.

    At reset the two power-up states are independent. In sequential COMPUTE
    and STORE only already-written result words must match. In DONE all 16
    words must match. The systolic array resets all its PEs. Both engines
    capture their unreset input buffers before consuming them.
    """
    enc = ENCODINGS[arch]
    reset = phase == "reset"
    seq = arch == "sequential"
    state = None if reset else int(phase)
    if not reset and state not in range(len(enc)):
        raise ValueError(f"Unknown state {phase}")
    inputs = ["input start", "input [127:0] a_in, b_in"]
    lines, tests = [], []
    assert shapes["gold"].keys() == shapes["gate"].keys()
    fields = shapes["gold"]
    sw = fields["state"]
    gw = shapes["gate"]["state"]
    assert gw == len(enc)

    def declare(name, width):
        inputs.append(f"input [{width-1}:0] {name}")
        return name

    def add_wire(name, width, expr=None):
        assignment = f" = {expr}" if expr is not None else ""
        lines.append(f"wire [{width-1}:0] {name}{assignment};")
        return name

    for side in ("gold", "gate"):
        pins = [".clk(1'b0)", ".rst_n(1'b0)" if reset else ".rst_n(1'b1)",
                ".start(start)", ".a_in(a_in)", ".b_in(b_in)"]
        if unknown[side]:
            pins.append(f".unknown({declare(side+'_unknown', unknown[side])})")
        curr = {}
        for name, width in shapes[side].items():
            if name == "state" and not reset:
                curr[name] = f"{width}'d{state if side == 'gold' else enc[state]}"
            elif side == "gold":
                curr[name] = declare("current_"+name, width)
            elif reset or (operand(name) and state not in ((2, 3) if seq else (2,))):
                curr[name] = declare("independent_"+name, width)
            elif name == "result" and seq and state != 4:
                raw = declare("independent_result", width)
                if state in (2, 3):
                    selections = []
                    for j in reversed(range(16)):
                        offset = f"[{32*j}+:32]"
                        selections.append(f"(({{current_i_idx,current_j_idx}} > 4'd{j}) ? "
                                          f"current_result{offset} : {raw}{offset})")
                    curr[name] = add_wire("masked_current_result", width, "{"+",".join(selections)+"}")
                else:
                    curr[name] = raw
            else:
                curr[name] = "current_"+name
            pins.append(f".q_{name}({curr[name]})")
            pins.append(f".d_{name}({add_wire(side+'_next_'+name, width)})")
        for port, width in (("busy", 1), ("done", 1), ("c_flat", 512)):
            pins.append(f".{port}({add_wire(side+'_obs_'+port, width)})")
        lines.append(f"{side} {side}_instance(\n    "+",\n    ".join(pins)+"\n);")
    next_src = "gold_next_state"
    state_ok = [f"(({next_src} == {sw}'d{i}) && (gate_next_state == {gw}'d{code}))"
                for i, code in enumerate(enc)]
    tests.append("!("+" || ".join(state_ok)+")")
    if reset:
        tests.append(f"{next_src} != {sw}'d0")
    for name in fields:
        if name == "state":
            continue
        if name == "result" and seq:
            for j in range(16):
                valid = (f"(({next_src} == 4) || ((({next_src} == 2) || ({next_src} == 3)) "
                         f"&& ({{gold_next_i_idx,gold_next_j_idx}} > 4'd{j})))")
                offset = f"[{32*j}+:32]"
                tests.append(f"({valid} && (gold_next_result{offset} != gate_next_result{offset}))")
        else:
            cond = ""
            if operand(name):
                cond = f"(({next_src} == 2)" + (f" || ({next_src} == 3)" if seq else "") + ") && "
            tests.append(f"({cond}(gold_next_{name} != gate_next_{name}))")
    if not reset:
        tests.extend(["gold_obs_busy != gate_obs_busy", "gold_obs_done != gate_obs_done",
                      f"gold_obs_done != 1'd{int(state == len(enc)-1)}",
                      f"gold_obs_busy != 1'd{int(0 < state < len(enc)-1)}"])
        gate_result = "(gate_obs_c_flat ^ 512'd1)" if mutant else "gate_obs_c_flat"
        tests.append(f"(gold_obs_done && (gold_obs_c_flat != {gate_result}))")
    # Each miter output is a violation. Separate bits help ABC prove local cones.
    lines.append("assign bad = {"+",\n    ".join(tests)+"};")
    return "module check_case("+",\n    ".join(inputs)+f",\n    output [{len(tests)-1}:0] bad);\n" + "\n".join(lines)+"\nendmodule\n"
