"""Cycle traces sampled from running emitted or mapped RTL, never an IR oracle."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import re

from .architecture_verification import independent_reference
from .real_eda import simulate_iverilog


def witness():
    a, b = [0]*16, [0]*16
    a[:4] = [1, 2, 3, 4]
    for k, value in enumerate((5, 6, 7, 8)):
        b[4*k] = value
    return {"a": a, "b": b, "expected": independent_reference(a, b, 4)}


def _packed(values, width):
    bits = sum((value & ((1 << width)-1)) << (width*i) for i, value in enumerate(values))
    return f"{width*len(values)}'h{bits:x}"


def _freeze(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != content:
        raise ValueError(f"Witness inputs changed: {path}; use a new result directory")
    if not path.exists():
        path.write_text(content)


def run_witness(graph, compiled, directory, *, rtl_files=None, mapped_json=None, max_edges=64, registers_only=False):
    """Probe real combinational operands immediately before an edge and banks after it.

    A failed numerical comparison retains all observed rows, including the
    published wrong output. The software integer reference is independent of
    the graph/compiler. No expected register trace is fabricated from the IR.
    """
    directory = Path(directory).resolve()
    observation = graph["observation"]
    mapped = json.loads(Path(mapped_json).read_text())["modules"][compiled["top"]] if mapped_json else None
    resolved = {}
    def signal(name, address=None):
        key = f"{name}[{address}]" if address is not None else name
        if mapped is not None:
            if key not in mapped["netnames"]:
                raise ValueError(f"Mapped signal eliminated: {key}; cannot fabricate a trace")
            reference = "dut." + (key if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) else "\\"+key+" ")
        else:
            reference = "dut."+key
        resolved[key] = reference
        return reference

    pre = [("pc_before", signal("pc")), ("busy_before", signal("busy")),
           ("in_valid_before", "in_valid"), ("in_ready_before", "in_ready")]
    for category in (() if registers_only else ("products", "combinations")):
        for label, name in observation.get(category, {}).items():
            prefix = compiled["source_to_rtl_units"][name]
            for port in ("a", "b", "y"):
                pre.append((f"{label}_{port}_before", signal(prefix+"_"+port)))
    after = []
    for label, ref in observation["registers"].items():
        expression = signal(compiled["source_to_rtl_banks"][ref["bank"]], ref["addr"])
        pre.append((f"{label}_before", expression))
        after.append((f"{label}_after", expression))
    after += [("out_valid_after", "out_valid"), ("c00_after", "c_flat[31:0]")]
    columns = ["edge"]+[label for label, _ in pre]+[label for label, _ in after]
    samples = witness()
    declarations = "\n".join(f"integer snap_{i};" for i in range(len(pre)))
    controls = {"pc_before", "busy_before", "in_valid_before", "in_ready_before", "out_valid_after"}
    def sampled(label, expression):
        return f"{'$unsigned' if label in controls else '$signed'}({expression})"
    capture = "\n".join(f"snap_{i}={sampled(label, expression)};" for i, (label, expression) in enumerate(pre))
    values = ["cycle_index"]+[f"snap_{i}" for i in range(len(pre))]+[sampled(label, expression) for label, expression in after]
    display = '$display("DPTRACE,'+','.join('%0d' for _ in values)+'",'+','.join(values)+');'
    tb = f"""`timescale 1ns/1ps
// Verification-only probes. All trace values are sampled from simulated wires/registers.
module datapath_witness_tb;
reg clk=0; always #5 clk=~clk;
reg rst=1,in_valid=0,out_ready=0;
reg [127:0] a_flat=0,b_flat=0;
wire in_ready,out_valid; wire [511:0] c_flat;
{compiled['top']} dut(.*);
integer cycle_index;
{declarations}
initial begin
  $dumpfile("witness.vcd"); $dumpvars(0,datapath_witness_tb);
  repeat(2) @(posedge clk);
  @(negedge clk); rst=0; in_valid=1;
  a_flat={_packed(samples['a'],8)}; b_flat={_packed(samples['b'],8)};
  for(cycle_index=0;cycle_index<{max_edges};cycle_index=cycle_index+1) begin
    @(posedge clk);
    {capture}
    #1;
    {display}
    if(out_valid) begin
      if(c_flat !== {_packed(samples['expected'],32)}) begin
        $display("WITNESS_MISMATCH expected_c00=70 observed_c00=%0d",$signed(c_flat[31:0]));
        $fatal(1,"numerical mismatch against independent integer reference");
      end
      $display("WITNESS_PASS"); $finish;
    end
    @(negedge clk); in_valid=0;
  end
  $display("WITNESS_TIMEOUT"); $fatal(1,"bounded completion failed");
end
initial begin #100000; $fatal(1,"wall-clock simulation watchdog"); end
endmodule
"""
    tb_path = directory/"witness_tb.sv"
    _freeze(tb_path, tb)
    _freeze(directory/"inputs.json", json.dumps(samples, indent=2, sort_keys=True)+"\n")
    simulation = simulate_iverilog([*(rtl_files or compiled["rtl_files"]), tb_path],
        "datapath_witness_tb", directory/"simulation", expected_marker="WITNESS_PASS", timeout=120)
    runtime = Path(simulation["log_path"]).read_text().rsplit("COMMAND ", 1)[-1].partition("\n")[2]
    raw_rows = [line.removeprefix("DPTRACE,").split(",") for line in runtime.splitlines() if line.startswith("DPTRACE,")]
    rows = [{key: int(value) if re.fullmatch(r"-?\d+", value) else value for key, value in zip(columns, row)} for row in raw_rows]
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    (directory/"trace.csv").write_text(output.getvalue())
    mismatch = re.search(r"WITNESS_MISMATCH expected_c00=(\d+) observed_c00=(-?\d+)", runtime)
    status = "pass" if simulation["simulation_passed"] else "mismatch" if mismatch else "timeout" if "WITNESS_TIMEOUT" in runtime else "tool_error"
    first = next((row for row in rows if row["out_valid_after"] == 1), None)
    result = {"status": status, "compiled_and_simulated": bool(rows), "simulation": simulation,
        "csv": str(directory/"trace.csv"), "rows": rows, "signal_bindings": resolved,
        "observation": observation, "reference": "independent Python integer triple-loop, not compiler interpreter",
        "registers_only": registers_only,
        "unobserved": "Post-mapping combinational unit names may be optimized away; their values are not reconstructed" if registers_only else None,
        "observed_output": first["c00_after"] if first else None,
        "observed_latency_cycles": first["edge"] if first else None,
        "expected_output": 70, "formal_proof": False,
        "sampling": "Unit inputs/results and bank pre-state sampled before NBA; bank post-state/out_valid sampled after NBA. edge0 accepts input."}
    (directory/"result.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    return result
