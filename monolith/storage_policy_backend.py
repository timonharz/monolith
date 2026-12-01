"""Generic scheduled storage lowering: banks or explicit scalar registers.

Arithmetic units form a combinational DAG within each explicit cycle; bank
writes happen together at its edge. This preserves both recurrent accumulators
and a combinational dot product followed by register-only pipeline stages.
The fixed parallel transaction boundary is accounted separately from bank ports.
Generated fixtures/proposals are never authentic training records by default.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import networkx as nx

SCHEMA = "corpus-scaling-scheduled-v1"
VERSION = "corpus-scaling-backend-v1"
STORAGE_POLICY_VERSION = "scheduled-storage-policy-v1"
TOP = "monolith_corpus_accelerator"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _maps(graph):
    banks, units = graph["banks"], graph["units"]
    ids = [item["id"] for item in banks + units]
    if any(not isinstance(item, str) or not item or any(ord(c) < 32 or ord(c) == 127 for c in item)
           for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("Physical resource IDs must be nonempty and globally unique")
    return {b["id"]: b for b in banks}, {u["id"]: u for u in units}


def _reference(ref, banks, units, bound):
    if not isinstance(ref, dict):
        raise ValueError("Operand reference must be an object")
    if set(ref) == {"bank", "addr"}:
        bank = banks.get(ref["bank"])
        if bank is None or not _integer(ref["addr"]) or ref["addr"] >= bank["depth"]:
            raise ValueError("Bank operand lies outside declared storage")
        return bank["width"]
    if set(ref) == {"unit"} and ref["unit"] in bound:
        return units[ref["unit"]]["width"]
    if set(ref) == {"const", "width"} and _integer(ref["width"], 1) and ref["width"] <= 64:
        if type(ref["const"]) is int and -(1 << (ref["width"]-1)) <= ref["const"] < (1 << (ref["width"]-1)):
            return ref["width"]
    raise ValueError("Unknown, unbound, or invalid-width operand reference")


def _validate(graph):
    if graph.get("schema") != SCHEMA or not _integer(graph.get("size"), 1):
        raise ValueError("Expected scheduled schema and a positive matrix size")
    n = graph["size"]
    banks, units = _maps(graph)
    initialized, inputs = set(), {"A": set(), "B": set()}
    for name, bank in banks.items():
        for field in ("width", "depth", "read_ports", "write_ports"):
            if not _integer(bank.get(field), 1):
                raise ValueError(f"Bank {name} needs positive {field}")
        if bank["width"] > 64:
            raise ValueError("Bank width above 64 is unsupported")
        storage = bank.get("storage_class", "bank")
        if storage not in ("bank", "local_register"):
            raise ValueError("Unsupported storage class")
        if storage == "local_register" and (bank["depth"] != 1 or bank.get("tensor")):
            raise ValueError("A local register must be one non-input word")
        tensor = bank.get("tensor")
        mapping = bank.get("tensor_indices", {})
        if tensor not in (None, "A", "B") or not isinstance(mapping, dict):
            raise ValueError("Banks bind only explicit A/B input elements")
        if tensor:
            if bank["width"] != 8 or len(mapping) != bank["depth"] or "init" in bank:
                raise ValueError("Every address in an input bank must bind exactly one signed8 tensor element")
            for address, index in mapping.items():
                if not isinstance(address, str) or not address.isdecimal() or str(int(address)) != address:
                    raise ValueError("Tensor mapping addresses must be canonical decimal strings")
                if int(address) >= bank["depth"] or not _integer(index) or index >= n*n or index in inputs[tensor]:
                    raise ValueError("Input tensor mapping is out of bounds or repeated")
                inputs[tensor].add(index)
                initialized.add((name, int(address)))
        elif mapping:
            raise ValueError("Only input tensor banks have tensor mappings")
        if "init" in bank:
            if type(bank["init"]) is not int or bank["init"] != 0:
                raise ValueError("The only supported explicit transaction initialization is zero")
            initialized.update((name, i) for i in range(bank["depth"]))
    if any(value != set(range(n*n)) for value in inputs.values()):
        raise ValueError("Each A/B element needs exactly one input bank address")
    for name, unit in units.items():
        ports = {"a"} if unit.get("kind") == "sext" else {"a", "b"}
        if unit.get("kind") not in {"mul", "add", "sext"}:
            raise ValueError("Unknown arithmetic unit kind")
        widths = unit.get("input_widths", {})
        if set(widths) != ports or any(not _integer(v, 1) or v > 64 for v in widths.values()):
            raise ValueError("Arithmetic input widths must match the exact ports")
        if not _integer(unit.get("width"), 1) or unit["width"] > 64 or unit["width"] < max(widths.values()):
            raise ValueError("Arithmetic output must be at least its input widths, at most64 bits")
    cycles = graph.get("cycles")
    if not isinstance(cycles, list) or not cycles:
        raise ValueError("A graph needs explicit nonempty cycles")
    orders, trace, physical_dag = [], [], nx.DiGraph()
    for cycle, step in enumerate(cycles):
        bindings, writes = step.get("bindings", {}), step.get("writes", [])
        if not isinstance(bindings, dict) or not isinstance(writes, list) or not set(bindings) <= set(units):
            raise ValueError("Invalid cycle bindings/writes")
        dag, reads = nx.DiGraph(), defaultdict(set)
        dag.add_nodes_from(bindings)
        def check_read(ref):
            width = _reference(ref, banks, units, bindings)
            if "bank" in ref:
                slot = ref["bank"], ref["addr"]
                if slot not in initialized:
                    raise ValueError(f"Read before previous-edge write/explicit init at cycle{cycle}: {slot}")
                reads[ref["bank"]].add(ref["addr"])
            return width
        for name, operands in bindings.items():
            if set(operands) != set(units[name]["input_widths"]):
                raise ValueError("Every active unit operand must be explicitly bound")
            for port, ref in operands.items():
                if check_read(ref) > units[name]["input_widths"][port]:
                    raise ValueError("Narrowing arithmetic operand requires an explicit supported operation")
                if "unit" in ref:
                    dag.add_edge(ref["unit"], name)
                    physical_dag.add_edge(ref["unit"], name)
        if not nx.is_directed_acyclic_graph(dag):
            raise ValueError("Combinational dependency cycle")
        destinations, counts = set(), Counter()
        for write in writes:
            slot = write.get("bank"), write.get("addr")
            width = _reference({"bank": slot[0], "addr": slot[1]}, banks, units, bindings)
            if banks[slot[0]].get("tensor") or slot in destinations:
                raise ValueError("Input overwrite or simultaneous writes to one address")
            if check_read(write.get("value")) > width:
                raise ValueError("Narrowing bank write is unsupported")
            destinations.add(slot)
            counts[slot[0]] += 1
        for name, addresses in reads.items():
            if len(addresses) > banks[name]["read_ports"]:
                raise ValueError(f"Declared read ports exceeded on {name}")
        if any(count > banks[name]["write_ports"] for name, count in counts.items()):
            raise ValueError("Declared write ports exceeded")
        initialized.update(destinations)
        orders.append(list(nx.lexicographical_topological_sort(dag)))
        trace.append({"cycle": cycle, "bindings": bindings, "writes": writes,
                      "read_addresses": {k: sorted(v) for k, v in reads.items()}})
    if not nx.is_directed_acyclic_graph(physical_dag):
        raise ValueError("Time-multiplexed bindings create a physical combinational cycle")
    outputs = graph.get("outputs", [])
    if len(outputs) != n*n:
        raise ValueError("Exactly N*N output bindings are required")
    for ref in outputs:
        if set(ref) != {"bank", "addr"} or _reference(ref, banks, units, {}) > 32:
            raise ValueError("Output must reference a bank of at most32 bits")
        if (ref["bank"], ref["addr"]) not in initialized:
            raise ValueError("Output is never initialized or written")
    return {"valid": True, "errors": [], "unit_orders": orders, "cycle_trace": trace,
            "program_cycles": len(cycles), "expected_latency_cycles": len(cycles)+1,
            "mathematical_correctness_proven": False,
            "bank_storage_bits": sum(b["width"]*b["depth"] for b in banks.values()),
            "physical_unit_count": len(units)}


def validate_graph(graph):
    """Validate explicit resources/scheduling, without a matmul correctness oracle."""
    try:
        return _validate(graph)
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        return {"valid": False, "errors": [str(error)]}


def _lower(graph, analysis):
    banks, units = _maps(graph)
    names = {name: f"bank_{index}" for index, name in enumerate(sorted(banks))}
    for index, name in enumerate(sorted(banks)):
        if banks[name].get("storage_class") == "local_register":
            names[name] = f"local_register_{index}"
    def slot_text(name, address):
        return names[name] if banks[name].get("storage_class") == "local_register" else f"{names[name]}[{address}]"
    unit_names = {name: f"unit_{index}" for index, name in enumerate(sorted(units))}
    n, cycles = graph["size"], len(graph["cycles"])
    pc_width = max(1, cycles.bit_length())
    lines = [f"// {VERSION}; signed arithmetic; source-scheduled graph, no fallback.",
             f"module {TOP}(input clk,rst,in_valid,output in_ready,",
             f"input [{n*n*8-1}:0] a_flat,b_flat, output reg out_valid,input out_ready,",
             f"output reg [{n*n*32-1}:0] c_flat);", "reg busy;",
             f"reg [{pc_width-1}:0] pc;", "assign in_ready = !rst && !busy && !out_valid;"]
    for name, bank in sorted(banks.items()):
        prefix, aw = names[name], max(1, (bank["depth"]-1).bit_length())
        if bank.get("storage_class") == "local_register":
            lines.append(f"reg signed [{bank['width']-1}:0] {prefix};")
            continue
        lines.append(f"reg signed [{bank['width']-1}:0] {prefix} [0:{bank['depth']-1}];")
        for port in range(bank["read_ports"]):
            lines += [f"reg [{aw-1}:0] {prefix}_read_address_{port};",
                      f"wire signed [{bank['width']-1}:0] {prefix}_read_data_{port} = {prefix}[{prefix}_read_address_{port}];"]
    for name, unit in sorted(units.items()):
        prefix = unit_names[name]
        for port, width in sorted(unit["input_widths"].items()):
            lines.append(f"reg signed [{width-1}:0] {prefix}_{port};")
        lines.append(f"wire signed [{unit['width']-1}:0] {prefix}_y;")
        expression = f"{prefix}_a" if unit["kind"] == "sext" else f"{prefix}_a {'*' if unit['kind']=='mul' else '+'} {prefix}_b"
        lines.append(f"assign {prefix}_y = {expression};")
    def ref_text(ref, cycle=None):
        if "bank" in ref:
            if banks[ref["bank"]].get("storage_class") == "local_register":
                return slot_text(ref["bank"], ref["addr"])
            if cycle is not None:
                port = analysis["cycle_trace"][cycle]["read_addresses"][ref["bank"]].index(ref["addr"])
                return f"{names[ref['bank']]}_read_data_{port}"
            return f"{names[ref['bank']]}[{ref['addr']}]"
        if "unit" in ref:
            return f"{unit_names[ref['unit']]}_y"
        width = ref["width"]
        return f"{width}'sh{ref['const'] & ((1 << width)-1):x}"
    # One shared read mux per declared program port. Multiple consumers of the
    # same bank address share that port's output; no hidden per-unit bank reads.
    for name, bank in sorted(banks.items()):
        if bank.get("storage_class") == "local_register":
            continue
        prefix, aw = names[name], max(1, (bank["depth"]-1).bit_length())
        lines.append("always @* begin")
        for port in range(bank["read_ports"]):
            lines.append(f"  {prefix}_read_address_{port} = 0;")
        lines.extend(["  if (busy) begin", "    case (pc)"])
        for cycle, trace in enumerate(analysis["cycle_trace"]):
            addresses = trace["read_addresses"].get(name, [])
            if not addresses:
                continue
            lines.append(f"      {pc_width}'d{cycle}: begin")
            for port, address in enumerate(addresses):
                lines.append(f"        {prefix}_read_address_{port} = {aw}'d{address};")
            lines.append("      end")
        lines.extend(["      default: begin end", "    endcase", "  end", "end"])
    # Separate mux blocks keep a unit's output out of its own sensitivity list.
    for name, unit in sorted(units.items()):
        lines.append("always @* begin")
        for port in sorted(unit["input_widths"]):
            lines.append(f"  {unit_names[name]}_{port} = 0;")
        lines.extend(["  if (busy) begin", "    case (pc)"])
        for cycle, step in enumerate(graph["cycles"]):
            if name not in step.get("bindings", {}):
                continue
            lines.append(f"      {pc_width}'d{cycle}: begin")
            for port, ref in sorted(step["bindings"][name].items()):
                lines.append(f"        // BIND cycle={cycle} unit={name} port={port}")
                lines.append(f"        {unit_names[name]}_{port} = {ref_text(ref, cycle)};")
            lines.append("      end")
        lines.extend(["      default: begin end", "    endcase", "  end", "end"])
    lines.extend(["always @(posedge clk) begin",
                  "  if (rst) begin busy<=0; pc<=0; out_valid<=0; c_flat<=0;"])
    for name, bank in sorted(banks.items()):
        for address in range(bank["depth"]):
            lines.append(f"    {slot_text(name, address)} <= 0;")
    lines.extend(["  end else begin", "    if (out_valid && out_ready) out_valid<=0;",
                  "    if (in_valid && in_ready) begin", "      busy<=1; pc<=0; out_valid<=0; c_flat<=0;"])
    for name, bank in sorted(banks.items()):
        if bank.get("tensor"):
            for address, index in sorted(bank["tensor_indices"].items(), key=lambda item: int(item[0])):
                lines.append(f"      {slot_text(name, address)} <= {bank['tensor'].lower()}_flat[{index*8} +: 8];")
        elif "init" in bank:
            for address in range(bank["depth"]):
                lines.append(f"      {slot_text(name, address)} <= 0;")
    lines.extend(["    end else if (busy) begin", "      case (pc)"])
    for cycle, step in enumerate(graph["cycles"]):
        lines.append(f"        {pc_width}'d{cycle}: begin")
        for write in step.get("writes", []):
            lines.append(f"          {slot_text(write['bank'], write['addr'])} <= {ref_text(write['value'], cycle)};")
        lines.extend(["          pc <= pc + 1'b1;", "        end"])
    lines.append(f"        {pc_width}'d{cycles}: begin")
    for index, ref in enumerate(graph["outputs"]):
        lines.append(f"          c_flat[{index*32} +: 32] <= {ref_text(ref)};")
    lines.extend(["          busy<=0; out_valid<=1;", "        end", "        default: begin busy<=0; end",
                  "      endcase", "    end", "  end", "end", "endmodule"])
    return "\n".join(lines)+"\n", names, unit_names, pc_width


def compile_graph(graph, run_dir, *, resume=True):
    """Compile a graph; changed inputs/code or damaged cached artifacts fail closed."""
    graph = json.loads(Path(graph).read_text()) if isinstance(graph, (str, Path)) else json.loads(_json(graph))
    if not isinstance(graph, dict):
        raise ValueError("A scheduled graph must be a JSON object")
    directory = Path(run_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    graph_text = _json(graph)
    identity = hashlib.sha256((graph_text+_sha(__file__)).encode()).hexdigest()
    result_path = directory / "compile.json"
    if result_path.exists():
        saved = json.loads(result_path.read_text())
        if not resume or saved["input_digest"] != identity:
            raise ValueError("Existing compiler inputs/code changed; use a separate directory")
        for path, digest in saved["artifact_hashes"].items():
            if not Path(path).is_file() or _sha(path) != digest:
                raise ValueError("Cached compiler artifact missing or changed")
        return {**saved, "reused": True}
    graph_path = directory / "graph.json"
    if graph_path.exists() and graph_path.read_text() != graph_text:
        raise ValueError("Existing graph differs; refusing replacement")
    graph_path.write_text(graph_text)
    analysis = validate_graph(graph)
    result = {"status": "complete" if analysis["valid"] else "rejected", "analysis": analysis,
              "input_digest": identity, "compiler_sha256": _sha(__file__), "protocol": VERSION,
              "graph_path": str(graph_path), "top": TOP, "size": graph.get("size"), "rtl_files": [],
              "reused": False, "repairs": [], "architecture_fallback_used": False,
              "artifact_hashes": {str(graph_path): _sha(graph_path)}}
    result["storage_policy_version"] = STORAGE_POLICY_VERSION
    if analysis["valid"]:
        rtl, banks, units, pc_width = _lower(graph, analysis)
        rtl_path, trace_path = directory / "architecture.sv", directory / "cycle-trace.json"
        rtl_path.write_text(rtl)
        trace_path.write_text(_json(analysis["cycle_trace"]))
        result.update(rtl_files=[str(rtl_path)], rtl_path=str(rtl_path), trace_path=str(trace_path),
                      source_to_rtl_banks=banks, source_to_rtl_units=units,
                      expected_latency_cycles=analysis["expected_latency_cycles"],
                      resource_accounting={"bank_storage_bits": analysis["bank_storage_bits"],
                          "output_holding_bits": graph["size"]**2*32, "controller_bits": pc_width+2,
                          "physical_unit_count": analysis["physical_unit_count"],
                          "declared_program_read_muxes": sum(b["read_ports"] for b in graph["banks"]),
                          "total_register_bits": analysis["bank_storage_bits"]+graph["size"]**2*32+pc_width+2,
                          "memory_implementation": "flip-flops; input/init parallel load; declared program ports; full parallel final output snapshot"})
        result["source_to_rtl_slots"] = {
            f"{bank['id']}:{address}": (banks[bank['id']] if bank.get("storage_class") == "local_register"
                else f"{banks[bank['id']]}[{address}]")
            for bank in graph["banks"] for address in range(bank["depth"])}
        result["storage_classes"] = {bank['id']: bank.get('storage_class', 'bank') for bank in graph['banks']}
        result['resource_accounting'].update(
            total_storage_bits=analysis['bank_storage_bits'],
            bank_storage_bits=sum(b['width']*b['depth'] for b in graph['banks'] if b.get('storage_class') != 'local_register'),
            local_register_bits=sum(b['width'] for b in graph['banks'] if b.get('storage_class') == 'local_register'))
        result["artifact_hashes"].update({str(p): _sha(p) for p in (rtl_path, trace_path)})
    result_path.write_text(_json(result))
    return result
