"""Faithful lowering of scheduled architecture graphs into structural RTL.

This compiler does not invent compute units, connectivity, or schedules. Its
fixed interface lowering loads a transaction into the declared register banks,
executes the supplied cycle program, and drains outputs through those banks'
declared read ports. No architecture or mathematical-reference fallback exists.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import re


COMPILER_VERSION = "monolith-architecture-compiler-v03-1"
V1_RANGE_COMPLETE_READ_MUX_VERSION = "monolith-architecture-compiler-v1-range-complete-read-mux-1"
COMPILER_VERSIONS = {
    "legacy": COMPILER_VERSION,
    "v1_range_complete_read_mux": V1_RANGE_COMPLETE_READ_MUX_VERSION,
}
TOP = "monolith_accelerator"
PRIMITIVE_TOPS = {"mac": "monolith_mac8x32", "mul": "monolith_mul8", "add": "monolith_add32", "bank": "monolith_register_bank"}
OPERANDS = {"mac": {"a": 8, "b": 8, "c": 32}, "mul": {"a": 8, "b": 8}, "add": {"a": 32, "b": 32}}


PRIMITIVES = r'''// Monolith v0.3 verified primitive vocabulary; synchronous bank writes.
module monolith_mul8(input signed [7:0] a, input signed [7:0] b, output signed [31:0] y);
  wire signed [15:0] product = a * b;
  assign y = {{16{product[15]}}, product};
endmodule

module monolith_mac8x32(input signed [7:0] a, input signed [7:0] b,
                       input signed [31:0] acc, output signed [31:0] y);
  wire signed [15:0] product = a * b;
  wire signed [31:0] extended_product = {{16{product[15]}}, product};
  assign y = extended_product + acc;
endmodule

module monolith_add32(input signed [31:0] a, input signed [31:0] b, output signed [31:0] y);
  assign y = a + b;
endmodule

// These are flip-flop/register arrays, not single-ported SRAM macros. `load`
// is the separately accounted parallel transaction initialization path.
module monolith_register_bank #(
  parameter WIDTH=32, DEPTH=1, READ_PORTS=1, WRITE_PORTS=1, ADDR_WIDTH=1
)(input clk, input rst, input load, input [DEPTH*WIDTH-1:0] initial_data,
  input [READ_PORTS*ADDR_WIDTH-1:0] read_address,
  output [READ_PORTS*WIDTH-1:0] read_data,
  input [WRITE_PORTS-1:0] write_enable,
  input [WRITE_PORTS*ADDR_WIDTH-1:0] write_address,
  input [WRITE_PORTS*WIDTH-1:0] write_data);
  reg [WIDTH-1:0] storage [0:DEPTH-1];
  integer index;
  integer write_port;
  always @(posedge clk) begin
    if (rst) begin
      for (index=0; index<DEPTH; index=index+1) storage[index] <= {WIDTH{1'b0}};
    end else if (load) begin
      for (index=0; index<DEPTH; index=index+1)
        storage[index] <= initial_data[index*WIDTH +: WIDTH];
    end else begin
      for (write_port=0; write_port<WRITE_PORTS; write_port=write_port+1)
        if (write_enable[write_port])
          storage[write_address[write_port*ADDR_WIDTH +: ADDR_WIDTH]] <= write_data[write_port*WIDTH +: WIDTH];
    end
  end
  genvar read_port;
  generate for (read_port=0; read_port<READ_PORTS; read_port=read_port+1) begin: read_ports
    assign read_data[read_port*WIDTH +: WIDTH] = storage[read_address[read_port*ADDR_WIDTH +: ADDR_WIDTH]];
  end endgenerate
endmodule
'''

_LEGACY_BANK_READ_MUX = '''  genvar read_port;
  generate for (read_port=0; read_port<READ_PORTS; read_port=read_port+1) begin: read_ports
    assign read_data[read_port*WIDTH +: WIDTH] = storage[read_address[read_port*ADDR_WIDTH +: ADDR_WIDTH]];
  end endgenerate'''

_V1_RANGE_COMPLETE_BANK_READ_MUX = '''  genvar read_port;
  generate for (read_port=0; read_port<READ_PORTS; read_port=read_port+1) begin: read_ports
    reg [WIDTH-1:0] selected_read;
    integer read_index;
    always @* begin
      selected_read = {WIDTH{1'b0}};
      for (read_index=0; read_index<DEPTH; read_index=read_index+1)
        if (read_address[read_port*ADDR_WIDTH +: ADDR_WIDTH] == read_index)
          selected_read = storage[read_index];
    end
    assign read_data[read_port*WIDTH +: WIDTH] = selected_read;
  end endgenerate'''


def _primitive_source(compiler_variant):
    if compiler_variant == "legacy":
        return PRIMITIVES
    if compiler_variant != "v1_range_complete_read_mux":
        raise ValueError(f"Unsupported compiler variant {compiler_variant!r}")
    if PRIMITIVES.count(_LEGACY_BANK_READ_MUX) != 1:
        raise RuntimeError("The legacy register-bank read mux template changed unexpectedly")
    return PRIMITIVES.replace(_LEGACY_BANK_READ_MUX, _V1_RANGE_COMPLETE_BANK_READ_MUX)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _rtl_id(value, prefix="node"):
    readable = re.sub(r"[^a-zA-Z0-9_]", "_", str(value))[:32]
    return f"{prefix}_{readable}_{hashlib.sha256(str(value).encode()).hexdigest()[:10]}"


def _bits(count):
    return max(1, (count - 1).bit_length())


def _integer(value, minimum=0):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _backend_checks(graph):
    """Small independent backend guard; the IR validator proves dataflow/math."""
    errors = []
    if graph.get("mode") != "executable":
        errors.append("The backend compiles only executable architecture graphs")
    if not isinstance(graph.get("constraints", {}), dict):
        errors.append("Architecture constraints must be a dictionary")
    workload = graph.get("workload", {})
    if (workload.get("kind") != "matmul" or workload.get("size") not in (2, 4, 8)
            or workload.get("input_bits") != 8 or workload.get("accumulator_bits") != 32
            or workload.get("signed") is not True or workload.get("overflow") != "wrap32"):
        errors.append("Backend requires signed int8 matmul of size 2, 4, or 8 with wrap32 accumulation")
    nodes = graph.get("nodes", [])
    if not isinstance(nodes, list) or not nodes:
        return errors + ["Architecture requires a nonempty node list"]
    ids = [node.get("id") for node in nodes if isinstance(node, dict)]
    if len(ids) != len(nodes) or any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
        return errors + ["Every node requires a distinct nonempty string identifier"]
    by_id = {node["id"]: node for node in nodes}
    banks = {name: node for name, node in by_id.items() if node.get("kind") == "bank"}
    for node in nodes:
        kind = node.get("kind")
        if kind not in PRIMITIVE_TOPS:
            errors.append(f"Unsupported primitive {kind!r} at {node['id']}")
        elif kind == "bank":
            if node.get("width") not in (8, 32) or any(not _integer(node.get(k), 1) for k in ("depth", "read_ports", "write_ports")):
                errors.append(f"Bank {node['id']} requires width 8/32 and positive depth/read_ports/write_ports")
            if node.get("tensor") in ("A", "B") and node.get("width") != 8:
                errors.append(f"Input bank {node['id']} must be exactly 8 bits wide")
            if node.get("tensor") == "C" and node.get("width") != 32:
                errors.append(f"Output bank {node['id']} must be exactly 32 bits wide")
        elif node.get("latency") != 1:
            errors.append(f"Unit {node['id']} requires latency=1 (combinational compute plus destination register write)")
    hierarchy = graph.get("hierarchy", [])
    if not isinstance(hierarchy, list) or any(not isinstance(x, dict) or not isinstance(x.get("id"), str) for x in hierarchy):
        return errors + ["Hierarchy must contain named containment groups"]
    groups = {group["id"]: group for group in hierarchy}
    if len(groups) != len(hierarchy) or set(groups) & set(ids):
        errors.append("Hierarchy IDs must be unique and distinct from physical node IDs")
    for item in [*hierarchy, *nodes]:
        seen, parent = set(), item.get("parent")
        while parent is not None:
            if parent not in groups or parent in seen:
                errors.append(f"Invalid or cyclic containment at {item['id']}")
                break
            seen.add(parent)
            parent = groups[parent].get("parent")
    edge_set = set()
    for edge in graph.get("edges", []):
        src, dst, port, width = (edge.get(k) for k in ("src", "dst", "port", "width"))
        if src not in by_id or dst not in by_id or not _integer(width, 1):
            errors.append("Every data route requires existing endpoints and a positive width")
            continue
        source, destination = by_id[src], by_id[dst]
        if port == "write":
            good = source.get("kind") in OPERANDS and destination.get("kind") == "bank" and width == 32 and destination.get("width") == 32
        else:
            expected = OPERANDS.get(destination.get("kind"), {}).get(port)
            good = source.get("kind") == "bank" and expected is not None and width == expected and source.get("width") == expected
        if not good:
            errors.append(f"Unsupported or width-mismatched route {src}->{dst}:{port}")
        edge_set.add((src, dst, port, width))
    if len(edge_set) != len(graph.get("edges", [])):
        errors.append("Duplicate declared data routes are ambiguous")
    program = graph.get("program")
    if not isinstance(program, list) or not program:
        return errors + ["An explicit nonempty cycle program is required"]
    used_units, reads, writes = set(), defaultdict(set), defaultdict(list)
    for operation in program:
        unit, cycle, op = operation.get("unit"), operation.get("cycle"), operation.get("op")
        if unit not in by_id or op not in OPERANDS or by_id.get(unit, {}).get("kind") != op or not _integer(cycle):
            errors.append("Program operation must name an existing matching unit and a nonnegative integer cycle")
            continue
        if (cycle, unit) in used_units:
            errors.append(f"Unit {unit} executes more than once in cycle {cycle}")
        used_units.add((cycle, unit))
        for operand, width in OPERANDS[op].items():
            ref = operation.get(operand, {})
            if ref == {"const": 0}:
                continue
            if not isinstance(ref, dict) or set(ref) != {"bank", "addr"}:
                errors.append(f"Operand {unit}.{operand} requires a bank address or explicit constant zero")
                continue
            bank, addr = ref["bank"], ref["addr"]
            if bank not in banks or not _integer(addr) or not _integer(banks.get(bank, {}).get("depth"), 1) or addr >= banks[bank]["depth"]:
                errors.append(f"Operand {unit}.{operand} has an invalid bank/address")
            elif (bank, unit, operand, width) not in edge_set:
                errors.append(f"Missing declared route {bank}->{unit}:{operand}")
            reads[(cycle, bank)].add(addr)
        dest = operation.get("dst", {})
        bank, addr = dest.get("bank"), dest.get("addr")
        if (bank not in banks or not _integer(addr) or not _integer(banks.get(bank, {}).get("depth"), 1)
                or addr >= banks[bank]["depth"] or banks[bank].get("tensor") in ("A", "B")):
            errors.append(f"Unit {unit} has an invalid or read-only destination")
        elif (unit, bank, "write", 32) not in edge_set:
            errors.append(f"Missing declared write route {unit}->{bank}")
        writes[(cycle, bank)].append(addr)
    for (cycle, bank), addresses in reads.items():
        if bank in banks and _integer(banks[bank].get("read_ports"), 1) and len(addresses) > banks[bank]["read_ports"]:
            errors.append(f"Bank {bank} exceeds distinct read-address capacity in cycle {cycle}")
    for (cycle, bank), addresses in writes.items():
        if bank in banks and _integer(banks[bank].get("write_ports"), 1) and (len(addresses) > banks[bank]["write_ports"] or len(set(addresses)) != len(addresses)):
            errors.append(f"Bank {bank} has excessive or conflicting writes in cycle {cycle}")
    return errors


def _lower(graph, analysis):
    size = graph["workload"]["size"]
    nodes = {node["id"]: node for node in graph["nodes"]}
    banks = {key: value for key, value in nodes.items() if value["kind"] == "bank"}
    units = {key: value for key, value in nodes.items() if value["kind"] in OPERANDS}
    names = {key: _rtl_id(key) for key in nodes}
    groups = {item["id"]: item for item in graph.get("hierarchy", [])}
    group_names = {key: _rtl_id(key, "group") for key in groups}
    cycles = max(operation["cycle"] for operation in graph["program"]) + 1
    operations = defaultdict(list)
    for operation in graph["program"]:
        operations[operation["cycle"]].append(operation)
    output_slots = {name: sorted((int(addr), index) for addr, index in bank.get("tensor_indices", {}).items())
                    for name, bank in banks.items() if bank.get("tensor") == "C"}
    drain_cycles = max((len(slots) + banks[name]["read_ports"] - 1) // banks[name]["read_ports"] for name, slots in output_slots.items())
    pc_width, drain_width = _bits(cycles), _bits(drain_cycles)
    trace = [{"transformation": "parallel_transaction_initialization", "bank": name,
              "storage_kind": "flip_flop_register_array", "loaded_tensor": bank.get("tensor") if bank.get("tensor") in ("A", "B") else None,
              "initialized_bits": bank["width"] * bank["depth"], "separate_from_program_write_ports": True}
             for name, bank in sorted(banks.items())]
    declarations = [f"module {TOP}(input clk, input rst, input in_valid, output in_ready,",
                    f"  input [{size*size*8-1}:0] a_flat, input [{size*size*8-1}:0] b_flat,",
                    f"  output reg out_valid, input out_ready, output reg [{size*size*32-1}:0] c_flat);",
                    "  reg busy;", "  reg collecting;", f"  reg [{pc_width-1}:0] program_cycle;",
                    f"  reg [{drain_width-1}:0] collection_cycle;",
                    "  assign in_ready = !rst && !busy && !out_valid;",
                    "  wire accept_transaction = in_valid && in_ready;"]
    instances = {}
    for name, bank in sorted(banks.items()):
        prefix, width, depth = names[name], bank["width"], bank["depth"]
        rp, wp, aw = bank["read_ports"], bank["write_ports"], _bits(depth)
        declarations += [f"  wire [{depth*width-1}:0] {prefix}_initial;",
                         f"  reg [{rp*aw-1}:0] {prefix}_ra;", f"  wire [{rp*width-1}:0] {prefix}_rd;",
                         f"  reg [{wp-1}:0] {prefix}_we;", f"  reg [{wp*aw-1}:0] {prefix}_wa;",
                         f"  reg [{wp*width-1}:0] {prefix}_wd;"]
        for addr in range(depth):
            index = bank.get("tensor_indices", {}).get(str(addr))
            value = (f"{bank['tensor'].lower()}_flat[{index*8} +: 8]"
                     if bank.get("tensor") in ("A", "B") and index is not None else f"{width}'d0")
            declarations.append(f"  assign {prefix}_initial[{addr*width} +: {width}] = {value};")
        instances[name] = [f"monolith_register_bank #(.WIDTH({width}), .DEPTH({depth}), .READ_PORTS({rp}), .WRITE_PORTS({wp}), .ADDR_WIDTH({aw})) {prefix}_instance (",
                           f"  .clk(clk), .rst(rst), .load(accept_transaction), .initial_data({prefix}_initial),",
                           f"  .read_address({prefix}_ra), .read_data({prefix}_rd), .write_enable({prefix}_we),",
                           f"  .write_address({prefix}_wa), .write_data({prefix}_wd));"]
    for name, unit in sorted(units.items()):
        prefix, kind = names[name], unit["kind"]
        for operand, width in OPERANDS[kind].items():
            declarations.append(f"  reg signed [{width-1}:0] {prefix}_{operand};")
        declarations.append(f"  wire signed [31:0] {prefix}_y;")
        ports = [f".{('acc' if operand == 'c' else operand)}({prefix}_{operand})" for operand in OPERANDS[kind]]
        instances[name] = [f"{PRIMITIVE_TOPS[kind]} {prefix}_instance ({', '.join(ports)}, .y({prefix}_y));"]
    links, read_links = {}, {}
    for edge in graph["edges"]:
        key = edge["src"], edge["dst"], edge["port"]
        name = _rtl_id(json.dumps(key), "link")
        links[key] = name
        if edge["port"] == "write":
            declarations.append(f"  wire [31:0] {name}_data = {names[edge['src']]}_y;")
        else:
            bank = banks[edge["src"]]
            read_links[key] = name
            declarations += [f"  reg [{_bits(bank['read_ports'])-1}:0] {name}_port;",
                             f"  wire [{edge['width']-1}:0] {name}_data = {names[edge['src']]}_rd[{name}_port*{edge['width']} +: {edge['width']}];"]
        trace.append({"transformation": "declared_data_route", "src": edge["src"], "dst": edge["dst"],
                      "port": edge["port"], "width": edge["width"], "rtl_wire": name+"_data",
                      "bank_port_selection": "scheduled selector among existing read ports" if edge["port"] != "write" else None})
    instance_paths = {}
    def emit_group(parent, depth=2, path=TOP):
        lines = []
        for name, node in sorted(nodes.items()):
            if node.get("parent") == parent:
                lines.extend(" "*depth + line for line in instances[name])
                instance_paths[name] = f"{path}.{names[name]}_instance"
        for name, group in sorted(groups.items()):
            if group.get("parent") == parent:
                lines.append(" "*depth + f"if (1) begin : {group_names[name]}")
                lines.extend(emit_group(name, depth+2, path+"."+group_names[name]))
                lines.append(" "*depth + "end")
        return lines
    declarations += ["  generate", *emit_group(None, 4), "  endgenerate"]
    mux = ["  always @* begin"]
    for name in sorted(banks):
        mux.extend(f"    {names[name]}_{suffix} = 0;" for suffix in ("ra", "we", "wa", "wd"))
    for name, unit in sorted(units.items()):
        mux.extend(f"    {names[name]}_{operand} = 0;" for operand in OPERANDS[unit["kind"]])
    mux.extend(f"    {name}_port = 0;" for name in read_links.values())
    mux += ["    if (busy && !collecting) begin", "      case (program_cycle)"]
    for cycle in sorted(operations):
        ops = operations[cycle]
        reads, writes = defaultdict(set), defaultdict(list)
        for operation in ops:
            for operand in OPERANDS[operation["op"]]:
                ref = operation[operand]
                if "bank" in ref:
                    reads[ref["bank"]].add(ref["addr"])
            writes[operation["dst"]["bank"]].append(operation)
        read_ports = {(bank, addr): port for bank, addresses in reads.items() for port, addr in enumerate(sorted(addresses))}
        mux.append(f"        {pc_width}'d{cycle}: begin")
        for (bank, addr), port in sorted(read_ports.items()):
            aw = _bits(banks[bank]["depth"])
            mux.append(f"          {names[bank]}_ra[{port*aw} +: {aw}] = {aw}'d{addr};")
            trace.append({"transformation": "read_port_assignment", "cycle": cycle, "bank": bank, "address": addr, "port": port})
        for operation in ops:
            for operand, width in OPERANDS[operation["op"]].items():
                ref = operation[operand]
                if "bank" in ref:
                    link = links[(ref["bank"], operation["unit"], operand)]
                    mux.append(f"          {link}_port = {read_ports[(ref['bank'], ref['addr'])]};")
                    value = f"{link}_data"
                else:
                    value = f"{width}'d0"
                mux.append(f"          {names[operation['unit']]}_{operand} = {value};")
        for bank, bank_ops in sorted(writes.items()):
            aw = _bits(banks[bank]["depth"])
            for port, operation in enumerate(sorted(bank_ops, key=lambda item: (item["dst"]["addr"], item["unit"]))):
                mux += [f"          {names[bank]}_we[{port}] = 1'b1;",
                        f"          {names[bank]}_wa[{port*aw} +: {aw}] = {aw}'d{operation['dst']['addr']};",
                        f"          {names[bank]}_wd[{port*32} +: 32] = {links[(operation['unit'], bank, 'write')]}_data;"]
                trace.append({"transformation": "write_port_assignment", "cycle": cycle, "bank": bank,
                              "address": operation["dst"]["addr"], "port": port, "unit": operation["unit"]})
        mux.append("        end")
    mux += ["        default: begin end", "      endcase", "    end else if (busy && collecting) begin", "      case (collection_cycle)"]
    captures = {}
    for cycle in range(drain_cycles):
        mux.append(f"        {drain_width}'d{cycle}: begin")
        captures[cycle] = []
        for bank, slots in sorted(output_slots.items()):
            rp, aw = banks[bank]["read_ports"], _bits(banks[bank]["depth"])
            for port, (addr, index) in enumerate(slots[cycle*rp:(cycle+1)*rp]):
                mux.append(f"          {names[bank]}_ra[{port*aw} +: {aw}] = {aw}'d{addr};")
                captures[cycle].append(f"c_flat[{index*32} +: 32] <= {names[bank]}_rd[{port*32} +: 32];")
                trace.append({"transformation": "output_collection", "collection_cycle": cycle,
                              "bank": bank, "address": addr, "read_port": port, "C_flat_index": index})
        mux.append("        end")
    mux += ["        default: begin end", "      endcase", "    end", "  end"]
    controller = ["  always @(posedge clk) begin", "    if (rst) begin", "      busy <= 0; collecting <= 0;",
                  "      program_cycle <= 0; collection_cycle <= 0; out_valid <= 0; c_flat <= 0;",
                  "    end else begin", "      if (out_valid && out_ready) out_valid <= 0;",
                  "      if (accept_transaction) begin", "        busy <= 1; collecting <= 0;",
                  "        program_cycle <= 0; collection_cycle <= 0; out_valid <= 0; c_flat <= 0;",
                  "      end else if (busy && !collecting) begin",
                  f"        if (program_cycle == {pc_width}'d{cycles-1}) begin collecting <= 1; collection_cycle <= 0; end",
                  "        else program_cycle <= program_cycle + 1'b1;",
                  "      end else if (busy && collecting) begin", "        case (collection_cycle)"]
    for cycle, lines in captures.items():
        controller += [f"          {drain_width}'d{cycle}: begin", *("            "+line for line in lines), "          end"]
    controller += ["          default: begin end", "        endcase",
                   f"        if (collection_cycle == {drain_width}'d{drain_cycles-1}) begin busy <= 0; collecting <= 0; out_valid <= 1; end",
                   "        else collection_cycle <= collection_cycle + 1'b1;", "      end", "    end", "  end", "endmodule"]
    bank_bits = sum(bank["width"]*bank["depth"] for bank in banks.values())
    resources = {"physical_compute_units": len(units), "physical_banks": len(banks), "bank_storage_bits": bank_bits,
                 "interface_output_register_bits": size*size*32, "controller_register_bits": pc_width+drain_width+3,
                 "total_register_bits": bank_bits+size*size*32+pc_width+drain_width+3,
                 "storage_implementation": "flip_flop_register_arrays_with_parallel_initialization_and_declared_async_read_ports"}
    trace += [{"transformation": "containment_to_named_generate_scopes", "source_to_rtl_instances": instance_paths},
              {"transformation": "output_holding_register", "bits": size*size*32, "included_in_resource_accounting": True},
              {"transformation": "fixed_transaction_controller", "program_cycles": cycles, "collection_cycles": drain_cycles,
               "rescheduled_operations": 0, "added_compute_units": 0, "added_program_bank_ports": 0}]
    return "\n".join([*declarations, *mux, *controller])+"\n", trace, resources, cycles, drain_cycles, instance_paths


def compile_architecture(graph, run_dir, *, resume=True, compiler_variant="legacy"):
    """Compile a validated executable graph, retaining exact inputs and lowering.

    Returns status ``complete`` or ``rejected``. The schedule/latency metadata
    are implementation predictions, never substituted for measured simulation.
    Changed inputs or corrupted cached artifacts require a fresh directory.
    """
    from . import architecture_graph
    graph = json.loads(Path(graph).read_text()) if isinstance(graph, (str, Path)) else copy.deepcopy(graph)
    if not isinstance(graph, dict):
        raise ValueError("An architecture must be a JSON object")
    primitive_source = _primitive_source(compiler_variant)
    compiler_version = COMPILER_VERSIONS[compiler_variant]
    directory = Path(run_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    identity = _digest({"graph": graph, "compiler_version": compiler_version,
                        "compiler_variant": compiler_variant,
                        "compiler_sha256": _sha(__file__), "validator_sha256": _sha(architecture_graph.__file__)})
    with (directory / ".compile.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another process is compiling into this directory") from error
        result_path = directory / "compile.json"
        if result_path.exists():
            cached = json.loads(result_path.read_text())
            if cached["input_digest"] != identity:
                raise ValueError("Compiler inputs/code changed; preserve this result and choose a new run directory")
            if resume:
                for path, digest in cached.get("artifact_hashes", {}).items():
                    if not Path(path).is_file() or _sha(path) != digest:
                        raise ValueError("A cached compiled artifact is missing or modified; use a new run directory")
                return {**cached, "reused": True}
        try:
            errors = _backend_checks(graph)
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            errors = [f"Malformed architecture fields: {error}"]
        analysis = {"valid": False, "errors": []}
        if not errors:
            analysis = architecture_graph.validate_architecture(graph, check_function=True)
            if not analysis.get("valid"):
                errors.extend(analysis.get("errors", ["Architecture validation did not pass"]))
        graph_path = directory / "architecture.json"
        _json(graph_path, graph)
        result = {"protocol": compiler_version, "compiler_variant": compiler_variant,
                  "input_digest": identity, "graph_sha256": _digest(graph),
                  "status": "rejected" if errors else "complete", "errors": errors, "reused": False,
                  "top": TOP, "rtl_files": [], "graph_path": str(graph_path), "static_analysis": analysis,
                  "repairs": [], "architecture_fallback_used": False, "tool_invocations": 0,
                  "artifact_hashes": {str(graph_path): _sha(graph_path)}}
        if not errors:
            rtl, trace, resources, cycles, collection, paths = _lower(graph, analysis)
            limits = graph.get("constraints", {})
            budget_errors = []
            for key, actual in (("max_register_bits", resources["total_register_bits"]),
                                ("max_storage_bits", resources["total_register_bits"]),
                                ("max_compute_units", resources["physical_compute_units"]),
                                ("max_units", resources["physical_compute_units"]),
                                ("max_banks", resources["physical_banks"]),
                                ("max_cycles", cycles+collection)):
                maximum = limits.get(key)
                if maximum is not None and (not _integer(maximum, 1) or actual > maximum):
                    budget_errors.append(f"Compiled resource {actual} exceeds or has invalid {key}={maximum}")
            if budget_errors:
                result.update(status="rejected", errors=budget_errors, resource_accounting=resources)
            else:
                primitive_path, rtl_path, trace_path = directory / "primitives.v", directory / "architecture.v", directory / "lowering-trace.json"
                primitive_path.write_text(primitive_source)
                rtl_path.write_text(rtl)
                _json(trace_path, trace)
                result.update(rtl_files=[str(primitive_path), str(rtl_path)], rtl_path=str(rtl_path),
                              primitive_tops=PRIMITIVE_TOPS, lowering_trace=trace, trace_path=str(trace_path),
                              source_to_rtl_instances=paths, resource_accounting=resources,
                              expected_schedule_cycles=cycles, output_collection_cycles=collection,
                              expected_latency_cycles=cycles+collection,
                              cycle_metadata_scope="Expected acceptance-to-first-out_valid rising edges from exact program plus interface collection; independently measure before performance claims",
                              arithmetic="Signed 8x8 multiplication, signed 32-bit addition/accumulation modulo 2^32",
                              handshake="Synchronous active-high reset aborts; accept only in_valid&&in_ready; stable result until out_ready; no simultaneous result consumption and next acceptance")
                result["artifact_hashes"].update({str(path): _sha(path) for path in (primitive_path, rtl_path, trace_path)})
        _json(result_path, result)
        return result
