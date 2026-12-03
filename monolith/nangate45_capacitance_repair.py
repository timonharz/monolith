"""Explicit Nangate45 fanout buffering for OpenSTA-reported max-cap violations.

This is an opt-in post-map repair experiment. It never edits RTL, timing
constraints, or historical synthesis outputs. OpenSTA must recheck the repaired
netlist before any timing result is accepted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

CELL_RE = re.compile(
    r"(?m)^[ \t]*(?P<cell>[A-Za-z][A-Za-z0-9_$]*)[ \t]+"
    r"(?P<instance>_[A-Za-z0-9_$]+_)[ \t]*\((?P<body>.*?)\);",
    re.DOTALL,
)
PORT_RE = re.compile(r"\.(?P<pin>[A-Za-z0-9_$]+)\s*\(\s*(?P<net>[^()]+?)\s*\)")
VIOLATION_RE = re.compile(
    r"(?m)^\s*(?P<instance>_[A-Za-z0-9_$]+)/(?P<pin>[A-Za-z0-9_$]+)"
    r"\s+(?P<limit>[0-9.]+)\s+(?P<cap>[0-9.]+)\s+(?P<slack>-?[0-9.]+)\s+\(VIOLATED\)\s*$"
)
CHECK_SECTION_RE = re.compile(r"(?mi)^\s*(?P<name>max [^\n]+?)\s*$")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_cells(text: str) -> list[dict]:
    cells = []
    for match in CELL_RE.finditer(text):
        ports = {p.group("pin"): p.group("net").strip() for p in PORT_RE.finditer(match.group("body"))}
        cells.append({"cell": match.group("cell"), "instance": match.group("instance"),
                      "ports": ports, "match": match})
    return cells


def _verilog_net_reference(net: str) -> str:
    """Terminate escaped Verilog identifiers before a closing delimiter."""
    return f"{net} " if net.startswith("\\") else net


def _max_capacitance_violations(log_text: str) -> list[re.Match]:
    """Return one max-cap row per driver pin, excluding max-slew rows.

    OpenSTA may report the same output pin in both its max-slew and
    max-capacitance tables. Buffer insertion is driven by the capacitance
    table only, and repeated rows for one output must not split its loads a
    second time.
    """
    sections = list(CHECK_SECTION_RE.finditer(log_text))
    by_output: dict[tuple[str, str], re.Match] = {}
    for index, section in enumerate(sections):
        if section.group("name").strip().lower() != "max capacitance":
            continue
        end = sections[index + 1].start() if index + 1 < len(sections) else len(log_text)
        for violation in VIOLATION_RE.finditer(log_text, section.end(), end):
            key = violation.group("instance", "pin")
            current = by_output.get(key)
            if current is None or float(violation.group("cap")) > float(current.group("cap")):
                by_output[key] = violation
    return [by_output[key] for key in sorted(by_output)]


def repair_netlist(netlist: Path, violations_log: Path, output: Path, *, max_loads_per_buffer: int = 3,
                   declare_before_use: bool = False) -> dict:
    if not isinstance(max_loads_per_buffer, int) or max_loads_per_buffer < 1:
        raise ValueError("max_loads_per_buffer must be a positive integer")
    for path in (netlist, violations_log):
        if not path.is_file():
            raise FileNotFoundError(path)
    receipt_path = output.with_suffix(output.suffix + ".repair.json")
    if output.exists() or receipt_path.exists():
        raise FileExistsError(f"Refusing to overwrite repair output or receipt: {output}")
    text = netlist.read_text()
    cells = parse_cells(text)
    by_instance = {cell["instance"]: cell for cell in cells}
    violations = _max_capacitance_violations(violations_log.read_text(errors="replace"))
    if not violations:
        raise ValueError("No OpenSTA max-capacitance violation rows found in the max capacitance section")
    used_names = {token for token in re.findall(r"\b[A-Za-z_][A-Za-z0-9_$]*\b", text)}
    rewrites: dict[tuple[int, int], str] = {}
    buffer_instances: list[dict] = []
    next_id = 0

    for violation in violations:
        instance, output_pin = violation.group("instance", "pin")
        if instance not in by_instance:
            raise ValueError(f"OpenSTA violator {instance}/{output_pin} is absent from mapped netlist")
        driver = by_instance[instance]
        if output_pin not in driver["ports"]:
            raise ValueError(f"Reported output pin {instance}/{output_pin} is not connected in netlist")
        source_net = driver["ports"][output_pin]
        consumers = []
        for cell in cells:
            if cell["instance"] == instance:
                continue
            for pin, net in cell["ports"].items():
                if net == source_net:
                    consumers.append((cell, pin))
        if len(consumers) < 2:
            raise ValueError(f"Cannot split {source_net}: found only {len(consumers)} cell loads")
        groups = [consumers[i:i + max_loads_per_buffer]
                  for i in range(0, len(consumers), max_loads_per_buffer)]
        branch_nets = []
        for group in groups:
            while True:
                inst_name = f"_MONOLITH_CAPBUF_{next_id}_"
                net_name = f"_MONOLITH_CAPBUF_NET_{next_id}_"
                next_id += 1
                if inst_name not in used_names and net_name not in used_names:
                    used_names.update((inst_name, net_name))
                    break
            branch_nets.append(net_name)
            buffer_instances.append({
                "buffer_instance": inst_name, "buffer_cell": "BUF_X1",
                "input_net": source_net, "output_net": net_name,
                "load_count": len(group),
                "loads": [{"instance": cell["instance"], "pin": pin} for cell, pin in group],
            })
            for cell, pin in group:
                match = cell["match"]
                span = (match.start(), match.end())
                original = rewrites.get(span, text[match.start():match.end()])
                connection = re.compile(
                    r"\." + re.escape(pin) + r"\s*\(\s*" + re.escape(source_net) + r"\s*\)"
                )
                replaced, count = connection.subn(f".{pin}({net_name})", original, count=1)
                if count != 1:
                    raise ValueError(f"Could not rewire {cell['instance']}/{pin} from {source_net}")
                rewrites[span] = replaced
        cap_limit = float(violation.group("limit"))
        cap_before = float(violation.group("cap"))
        for item in buffer_instances[-len(groups):]:
            item["source_driver"] = instance
            item["source_pin"] = output_pin
            item["source_cap_limit_ff"] = cap_limit
            item["source_cap_before_ff"] = cap_before

    for (start, end), replacement in sorted(rewrites.items(), reverse=True):
        text = text[:start] + replacement + text[end:]
    # Older frozen experiments placed each wire beside its buffer at the end
    # of the module. Icarus requires explicit declarations before the first
    # rewritten load. Preserve the v1 serializer for byte-exact replay.
    early_wires = []
    trailing = []
    for item in buffer_instances:
        wire = f"  wire {item['output_net']};"
        if declare_before_use:
            early_wires.append(wire)
        else:
            trailing.append(wire)
        trailing.append(f"  BUF_X1 {item['buffer_instance']} "
                        f"(.A({_verilog_net_reference(item['input_net'])}), .Z({item['output_net']}));")
    if early_wires:
        first_load = min(start for start, _ in rewrites)
        text = text[:first_load] + "\n".join(early_wires) + "\n" + text[first_load:]
    module_end = text.rfind("endmodule")
    if module_end < 0:
        raise ValueError("Mapped Verilog has no endmodule")
    text = text[:module_end] + "\n" + "\n".join(trailing) + "\n" + text[module_end:]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    receipt = {
        "protocol": ("monolith-nangate45-max-cap-fanout-repair-v2" if declare_before_use
                     else "monolith-nangate45-max-cap-fanout-repair-v1"),
        "input_netlist": str(netlist.resolve()),
        "input_netlist_sha256": sha256(netlist),
        "violations_log": str(violations_log.resolve()),
        "violations_log_sha256": sha256(violations_log),
        "output_netlist": str(output.resolve()),
        "output_netlist_sha256": sha256(output),
        "max_loads_per_buffer": max_loads_per_buffer,
        "buffer_count": len(buffer_instances),
        "buffer_instances": buffer_instances,
        "timing_constraints_modified": False,
        "timing_claim": "None until the repaired mapped netlist passes the same OpenSTA checks and constraints.",
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--netlist", type=Path, required=True)
    parser.add_argument("--violations-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-loads-per-buffer", type=int, default=3)
    parser.add_argument("--declare-before-use", action="store_true",
                        help="Emit buffer wires before the first load for gate-level simulation.")
    args = parser.parse_args()
    print(json.dumps(repair_netlist(args.netlist, args.violations_log, args.output,
                                    max_loads_per_buffer=args.max_loads_per_buffer,
                                    declare_before_use=args.declare_before_use),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
