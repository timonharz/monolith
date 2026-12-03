"""Discover a UART invariant and independently prove it on the native clocked circuit."""
import argparse
import copy
import json
import random
from pathlib import Path

from inputs import CORES, EDA, FRAME, RECOVERY, checked, execute, ref, save

LANES = 256
ALL = (1 << LANES) - 1
ZERO, ONE, FREE = 0, 1, None


def observe_port(module, name, bits, direction):
    if name in module["ports"] or name in module["netnames"]:
        raise ValueError(f"Existing signal {name}")
    module["ports"][name] = {"direction": direction, "bits": bits}
    module["netnames"][name] = {"hide_name": 0, "attributes": {}, "bits": bits}


def instrument(original):
    """Make observations only and give every unspecified input bit independent freedom."""
    m = copy.deepcopy(original)
    m["attributes"].pop("top", None)
    for wire in m["netnames"].values():
        wire["attributes"].pop("init", None)
    cells = m["cells"]
    fresh = max(b for c in cells.values() for bus in c["connections"].values() for b in bus
                if isinstance(b, int)) + 1
    unknown = []
    for cell in cells.values():
        for port, bus in cell["connections"].items():
            if cell["port_directions"][port] != "input":
                continue
            for i, bit in enumerate(bus):
                if bit in ("x", "z"):
                    bus[i] = fresh
                    unknown.append(fresh)
                    fresh += 1
    if unknown:
        observe_port(m, "free_bits", unknown, "input")
    flops = [c["connections"] for _, c in sorted(cells.items()) if c["type"] == "$_DFF_P_"]
    if not flops or any(f["C"] != m["ports"]["clk"]["bits"] for f in flops):
        raise ValueError("Unexpected clock topology")
    observe_port(m, "q", [f["Q"][0] for f in flops], "output")
    return m, flops, unknown


class ParallelSimulator:
    """Sample possible invariants on 256 lanes. SAT alone decides qualification."""

    def __init__(self, module, flops):
        self.module = module
        self.flops = flops
        available = {"0", "1"} | set(module["ports"]["q"]["bits"])
        for port in module["ports"].values():
            if port["direction"] == "input":
                available.update(port["bits"])
        pending = [cell for cell in module["cells"].values()
                   if cell["type"] not in ("$_DFF_P_", "$scopeinfo")]
        self.order = []
        while pending:
            later = []
            for cell in pending:
                w = cell["connections"]
                if not all(b in available for n, bus in w.items()
                           if cell["port_directions"][n] == "input" for b in bus):
                    later.append(cell)
                    continue
                kind = cell["type"]
                if kind not in ("$_MUX_", "$_AND_", "$_OR_", "$_XOR_", "$_NOT_"):
                    raise ValueError(f"Unsupported primitive {kind}")
                output = w["Y"][0]
                self.order.append((kind, output, w["A"][0], w.get("B", ["0"])[0], w.get("S", ["0"])[0]))
                available.add(output)
            if len(later) == len(pending):
                raise ValueError("Cycle or missing input")
            pending = later

    def step(self, current, reset, write, data, rng):
        p = self.module["ports"]
        values = {"0": 0, "1": ALL, p["clk"]["bits"][0]: 0, p["rst"]["bits"][0]: ALL * reset,
                  p["wr"]["bits"][0]: write}
        values.update(zip(p["data"]["bits"], data, strict=True))
        values.update(zip(p["q"]["bits"], current, strict=True))
        for bit in p.get("free_bits", {}).get("bits", []):
            values[bit] = rng.getrandbits(LANES)
        for kind, y, a, b, select in self.order:
            if kind == "$_NOT_":
                values[y] = ALL ^ values[a]
            elif kind == "$_AND_":
                values[y] = values[a] & values[b]
            elif kind == "$_OR_":
                values[y] = values[a] | values[b]
            elif kind == "$_XOR_":
                values[y] = values[a] ^ values[b]
            else:
                values[y] = values[a] ^ ((values[a] ^ values[b]) & values[select])
        return [values[f["D"][0]] for f in self.flops]


def discover(simulator, recovery):
    rng = random.Random(631709)
    relation = {}
    def record(phase, values, byte=()):
        signatures = {0: ZERO, ALL: ONE}
        for k, bits in enumerate(byte):
            signatures[bits] = 2 + k
            signatures[ALL ^ bits] = 10 + k
        literals = [signatures.get(v) for v in values]
        if phase in relation:
            literals = [a if a == b else FREE for a, b in zip(relation[phase], literals, strict=True)]
        relation[phase] = literals

    def any_data():
        return [rng.getrandbits(LANES) for _ in range(8)]

    for _ in range(5):
        q = [rng.getrandbits(LANES) for _ in simulator.flops]
        q = simulator.step(q, 1, rng.getrandbits(LANES), any_data(), rng)
        for phase in range(recovery):
            record(phase, q)
            q = simulator.step(q, 0, rng.getrandbits(LANES), any_data(), rng)
        for _ in range(3):
            record(recovery, q)
            for _ in range(rng.randint(0, 5)):
                q = simulator.step(q, 0, 0, any_data(), rng)
                record(recovery, q)
            order = list(range(LANES))
            rng.shuffle(order)
            byte = [sum(((v >> k) & 1) << i for i, v in enumerate(order)) for k in range(8)]
            q = simulator.step(q, 0, ALL, byte, rng)
            for age in range(FRAME - 1):
                record(recovery + 1 + age, q, byte)
                q = simulator.step(q, 0, rng.getrandbits(LANES), any_data(), rng)
            record(recovery, q)
    return relation


def property_rtl(recovery, relation, undefined_width, mutate):
    count = len(relation[0])
    last = recovery + FRAME - 1
    width = last.bit_length()
    extra_port = f",input [{undefined_width-1}:0] free_bits" if undefined_width else ""
    extra_conn = ",.free_bits(free_bits)" if undefined_width else ""
    incoming = "(data ^ 8'h01)" if mutate else "data"
    lines = [f"module check(input clk,rst,wr,input [7:0] data{extra_port},output reg invariant);",
             f"reg [{width-1}:0] phase; reg [7:0] saved; wire tx,busy; wire [{count-1}:0] q;",
             f"physical dut(.clk(clk),.rst(rst),.wr(wr),.data({incoming}),.tx(tx),.busy(busy),.q(q){extra_conn});",
             "always @(posedge clk) begin",
             " if(rst) phase <= 0;",
             f" else if(phase < {recovery}) phase <= phase+1'b1;",
             f" else if(phase == {recovery}) begin if(wr) begin phase <= {recovery+1}; saved <= data; end end",
             f" else if(phase == {last}) phase <= {recovery};",
             " else phase <= phase+1'b1;", "end", "always @* case(phase)"]
    for phase in range(last + 1):
        age = phase - recovery - 1
        tx = "1'b1"
        if age >= 0:
            slot = age // 8
            tx = "1'b0" if slot == 0 else f"saved[{slot-1}]" if slot <= 8 else "1'b1"
        terms = [f"(tx == {tx})", f"(busy == 1'b{int(phase != recovery)})"]
        bits = relation[phase]
        fixed_mask = sum(1 << i for i, x in enumerate(bits) if x in (ZERO, ONE))
        fixed_ones = sum(1 << i for i, x in enumerate(bits) if x == ONE)
        if fixed_mask:
            terms.append(f"((q & {count}'h{fixed_mask:x}) == {count}'h{fixed_ones:x})")
        for i, literal in enumerate(bits):
            if literal is not None and literal >= 2:
                k = (literal - 2) % 8
                terms.append(f"(q[{i}] {'!=' if literal >= 10 else '=='} saved[{k}])")
        lines.append(f" {phase}: invariant = " + " && ".join(terms) + ";")
    lines.extend([" default: invariant=0;", "endcase", "endmodule"])
    return "\n".join(lines) + "\n"


def solve_case(folder, name, premise):
    script = folder / (name + ".ys")
    script.write_text("read_json physical.json\nread_verilog -sv check.sv\nprep -top check -flatten\n"
                      "memory_map\nopt_clean\ncheck -assert\n"
                      f"sat -seq 2 -set-def-inputs -set-init-def {premise} -prove-skip 1 "
                      f"-prove invariant 1 -dump_vcd {name}.vcd -verify\n")
    run = execute([EDA / "yosys", "-s", script.name], folder, name + ".log", 90)
    log = (folder / run["log"]).read_text()
    if run["status"] == "finished" and "no model found: SUCCESS!" in log:
        status = "proved"
    elif "model found: FAIL!" in log and (folder / (name + ".vcd")).exists():
        status = "counterexample"
    else:
        status = run["status"]
    case = {"status": status, "solver": run, "script": ref(script)}
    if status == "counterexample":
        case["witness"] = ref(folder / (name + ".vcd"))
    return case


def prove(folder, name, raw, mutate):
    folder.mkdir()
    module = json.loads(checked(raw).read_text())["modules"]["uart_" + name]
    circuit, flops, undefined = instrument(module)
    relation = discover(ParallelSimulator(circuit, flops), RECOVERY[name])
    save(folder / "relation.json", relation)
    (folder / "physical.json").write_text(json.dumps({"modules": {"physical": circuit}}, separators=(",", ":")))
    (folder / "check.sv").write_text(property_rtl(RECOVERY[name], relation, len(undefined), mutate))
    cases = {"step": solve_case(folder, "step", "-set-at 1 invariant 1")}
    if not mutate:
        cases["reset"] = solve_case(folder, "reset", "-set-at 1 rst 1")
    expected = "counterexample" if mutate else "proved"
    status = "passed" if all(c["status"] == expected for c in cases.values()) else "unresolved"
    result = {"status": status, "cases": cases, "input_model": raw, "physical": ref(folder / "physical.json"),
              "state_bits": len(flops), "unrestricted_undefined_inputs": len(undefined),
              "reference_phases": len(relation), "invariant": ref(folder / "relation.json"),
              "property": ref(folder / "check.sv"), "mutation": "invert data bit 0 at DUT input" if mutate else None}
    save(folder / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    models = json.loads((args.models / "result.json").read_text())
    report = {"driver": ref(Path(__file__)), "models": ref(args.models.resolve() / "result.json"), "cases": {}}
    for design in CORES:
        for side, mutant in (("source", False), ("mapped", False), ("mapped", True)):
            label = f"{design}_{side}" + ("_mutant" if mutant else "")
            entry = prove(out / label, design, models["designs"][design][side + "_model"], mutant)
            report["cases"][label] = {"status": entry["status"], "receipt": ref(out / label / "result.json")}
            save(out / "result.json", report)
            print(label, {k: v["status"] for k, v in entry["cases"].items()}, flush=True)
    if any(v["status"] != "passed" for v in report["cases"].values()):
        raise SystemExit(1)
