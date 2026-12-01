"""Generated graph fixtures exercise software only; they never train the model."""
import copy
import json
from pathlib import Path
import random

import pytest

from monolith.architecture_compiler import compile_architecture
from monolith.architecture_graph import build_architecture


def architecture(size=2, style="mac", *, reads=2):
    partition = [size] if style == "mac" else [1]*size
    return build_architecture(size, {"chunk_sizes": [partition]*(size*size),
            "unit_counts": {"mul": 0 if style == "mac" else 4, "mac": 2 if style == "mac" else 0, "add": 0 if style == "mac" else 2},
            "bank_counts": {"A": 2, "B": 2, "C": 2, "temp": 2}, "read_ports": reads, "hierarchy_groups": 2})


def pack(values, bits):
    return sum((value & ((1 << bits)-1)) << (index*bits) for index, value in enumerate(values))


def bench(size, expected_cycles):
    count = size*size
    rng = random.Random(19+size)
    matrices = [([0]*count, [rng.randint(-128, 127) for _ in range(count)]),
                ([int(i == j) for i in range(size) for j in range(size)], [rng.randint(-128, 127) for _ in range(count)]),
                ([-128]*count, [127]*count),
                ([rng.randint(-128, 127) for _ in range(count)], [rng.randint(-128, 127) for _ in range(count)])]
    calls = []
    for a, b in matrices:
        # This reference uses only the mathematical definition, not graph or
        # compiler execution helpers, and packs the signed result modulo 2^32.
        c = [sum(a[i*size+k]*b[k*size+j] for k in range(size)) for i in range(size) for j in range(size)]
        calls.append(f"transaction({count*8}'h{pack(a,8):x}, {count*8}'h{pack(b,8):x}, {count*32}'h{pack(c,32):x});")
    return f'''module tb;
reg clk=0; always #5 clk=~clk;
reg rst=1, in_valid=0, out_ready=0;
reg [{count*8-1}:0] a_flat=0,b_flat=0;
wire in_ready,out_valid; wire [{count*32-1}:0] c_flat;
monolith_accelerator dut(clk,rst,in_valid,in_ready,a_flat,b_flat,out_valid,out_ready,c_flat);
integer elapsed;
task transaction;
 input [{count*8-1}:0] a,b;
 input [{count*32-1}:0] expected;
 integer cycles, stall;
 begin
  @(negedge clk); if (!in_ready) $fatal(1,"not ready before transaction");
  a_flat=a; b_flat=b; in_valid=1;
  @(negedge clk); in_valid=0; a_flat=~a; b_flat=~b; cycles=0;
  while (!out_valid && cycles<10000) begin @(negedge clk); cycles=cycles+1; end
  if (!out_valid || c_flat !== expected) $fatal(1,"matrix mismatch got=%h expected=%h",c_flat,expected);
  if (cycles != {expected_cycles}) $fatal(1,"schedule metadata mismatch cycles=%0d",cycles);
  for (stall=0; stall<3; stall=stall+1) begin
   @(negedge clk); if (!out_valid || c_flat !== expected || in_ready) $fatal(1,"backpressure violated");
  end
  out_ready=1; @(negedge clk); out_ready=0;
  if (out_valid || !in_ready) $fatal(1,"completion handshake violated");
 end
endtask
initial begin
 repeat(2) @(negedge clk); rst=0;
 // Abort a computation and require the next transaction to start cleanly.
 a_flat=0; b_flat=0; in_valid=1; @(negedge clk); in_valid=0;
 @(negedge clk); rst=1; @(negedge clk); rst=0; #1;
 if (out_valid || !in_ready || c_flat !== 0) $fatal(1,"compute reset failed");
 {chr(10).join(calls)}
 // Reset also aborts a completed result stalled by the receiver.
 @(negedge clk); in_valid=1; a_flat=0; b_flat=0;
 @(negedge clk); in_valid=0; elapsed=0;
 while (!out_valid && elapsed<10000) begin @(negedge clk); elapsed=elapsed+1; end
 if (!out_valid) $fatal(1,"missing stalled result");
 rst=1; @(negedge clk); rst=0; #1;
 if (out_valid || !in_ready || c_flat !== 0) $fatal(1,"stalled-output reset failed");
 $display("ARCHITECTURE_COMPILER_PASS"); $finish;
end
initial begin #2000000; $fatal(1,"timeout"); end
endmodule
'''


def test_compiler_preserves_instances_routes_schedule_and_interface_cost(tmp_path):
    graph = architecture()
    saved = copy.deepcopy(graph)
    result = compile_architecture(graph, tmp_path)
    assert result["status"] == "complete" and graph == saved
    assert result["repairs"] == [] and result["architecture_fallback_used"] is False
    assert set(result["source_to_rtl_instances"]) == {node["id"] for node in graph["nodes"]}
    assert all("group_accelerator_" in name for name in result["source_to_rtl_instances"].values())
    rtl = Path(result["rtl_path"]).read_text()
    for path in result["source_to_rtl_instances"].values():
        assert path.split(".")[-1] in rtl
    links = [row for row in result["lowering_trace"] if row["transformation"] == "declared_data_route"]
    assert len(links) == len(graph["edges"]) and all(row["rtl_wire"] in rtl for row in links)
    assert result["expected_schedule_cycles"] == max(op["cycle"] for op in graph["program"])+1
    assert result["expected_latency_cycles"] == result["expected_schedule_cycles"]+result["output_collection_cycles"]
    resources = result["resource_accounting"]
    assert resources["interface_output_register_bits"] == 4*32
    assert resources["total_register_bits"] == resources["bank_storage_bits"]+128+resources["controller_register_bits"]
    assert compile_architecture(graph, tmp_path)["reused"] is True
    changed = copy.deepcopy(graph)
    changed["provenance"]["test_only_change"] = True
    with pytest.raises(ValueError, match="inputs/code changed"):
        compile_architecture(changed, tmp_path)
    Path(result["rtl_path"]).write_text(rtl + "// altered artifact\n")
    with pytest.raises(ValueError, match="missing or modified"):
        compile_architecture(graph, tmp_path)


def test_range_complete_v1_register_bank_read_mux_is_explicit_and_cache_separated(tmp_path):
    graph = architecture(style="reduction")
    legacy = compile_architecture(graph, tmp_path / "legacy")
    v1 = compile_architecture(graph, tmp_path / "v1",
                              compiler_variant="v1_range_complete_read_mux")

    assert legacy["compiler_variant"] == "legacy"
    assert legacy["protocol"] == "monolith-architecture-compiler-v03-1"
    assert v1["compiler_variant"] == "v1_range_complete_read_mux"
    assert v1["protocol"] == "monolith-architecture-compiler-v1-range-complete-read-mux-1"
    legacy_primitives = Path(legacy["rtl_files"][0]).read_text()
    v1_primitives = Path(v1["rtl_files"][0]).read_text()
    assert "= storage[read_address[read_port*ADDR_WIDTH +: ADDR_WIDTH]];" in legacy_primitives
    assert "selected_read = {WIDTH{1'b0}};" in v1_primitives
    assert "read_index<DEPTH" in v1_primitives
    assert Path(legacy["rtl_path"]).read_bytes() == Path(v1["rtl_path"]).read_bytes()
    assert compile_architecture(graph, tmp_path / "legacy")["reused"] is True
    assert compile_architecture(graph, tmp_path / "v1",
                                compiler_variant="v1_range_complete_read_mux")["reused"] is True
    with pytest.raises(ValueError, match="inputs/code changed"):
        compile_architecture(graph, tmp_path / "v1")


def test_v1_range_complete_read_mux_runs_multiple_transactions_at_non_power_of_two_depth(tmp_path):
    from monolith.real_eda import discover_toolchain, simulate_iverilog
    if not discover_toolchain().get("available"):
        pytest.skip("Native EDA toolchain unavailable")
    graph = build_architecture(2, {"chunk_sizes": [[1, 1]]*4,
        "unit_counts": {"mul": 4, "mac": 0, "add": 2},
        "bank_counts": {"A": 2, "B": 2, "C": 2, "temp": 3},
        "read_ports": 2, "hierarchy_groups": 2})
    assert any(node.get("kind") == "bank" and node["depth"] == 3 for node in graph["nodes"])
    result = compile_architecture(graph, tmp_path / "compile",
                                  compiler_variant="v1_range_complete_read_mux")
    assert result["status"] == "complete", result["errors"]
    testbench = tmp_path / "tb.v"
    testbench.write_text(bench(2, result["expected_latency_cycles"]))
    simulation = simulate_iverilog([*result["rtl_files"], testbench], "tb", tmp_path / "simulate",
                                  expected_marker="ARCHITECTURE_COMPILER_PASS", timeout=60)
    assert simulation["simulation_passed"] is True, Path(simulation["log_path"]).read_text()


@pytest.mark.parametrize("mutation", ["unknown", "missing_route", "width", "latency", "unit_conflict", "read_ports", "write_conflict", "wrong_math", "same_cycle_dependency"])
def test_compiler_rejects_without_fallback_or_scheduling_repair(tmp_path, mutation):
    graph = architecture(style="reduction")
    units = [node for node in graph["nodes"] if node["kind"] != "bank"]
    if mutation == "unknown":
        units[0]["kind"] = "magic_multiply"
    elif mutation == "missing_route":
        graph["edges"].pop(0)
    elif mutation == "width":
        graph["edges"][0]["width"] = 64
    elif mutation == "latency":
        units[0]["latency"] = 2
    elif mutation == "unit_conflict":
        graph["program"].append(copy.deepcopy(graph["program"][0]))
    elif mutation == "read_ports":
        # Choose a real cycle with two distinct reads and remove its capacity.
        reads = {}
        for op in graph["program"]:
            for port in ("a", "b", "c"):
                if "bank" in op.get(port, {}):
                    ref = op[port]
                    reads.setdefault((op["cycle"], ref["bank"]), set()).add(ref["addr"])
        bank = next(bank for (_, bank), addresses in reads.items() if len(addresses) > 1)
        next(node for node in graph["nodes"] if node["id"] == bank)["read_ports"] = 1
    elif mutation == "write_conflict":
        ops = next([op for op in graph["program"] if op["cycle"] == cycle] for cycle in sorted({op["cycle"] for op in graph["program"]})
                   if sum(op["cycle"] == cycle for op in graph["program"]) > 1)
        ops[1]["dst"] = copy.deepcopy(ops[0]["dst"])
    elif mutation == "wrong_math":
        graph["program"][0]["a"] = {"const": 0}
    else:
        producer = {tuple(sorted(op["dst"].items())): op for op in graph["program"]}
        dependent = next(op for op in graph["program"] if op["op"] == "add")
        dependent["cycle"] = producer[tuple(sorted(dependent["a"].items()))]["cycle"]
    result = compile_architecture(graph, tmp_path)
    assert result["status"] == "rejected" and result["errors"]
    assert result["rtl_files"] == [] and result["repairs"] == []
    assert not (tmp_path / "architecture.v").exists()


@pytest.mark.parametrize("limit", ["max_register_bits", "max_storage_bits", "max_compute_units", "max_units", "max_banks", "max_cycles"])
def test_compiled_resource_budgets_include_interface_overhead(tmp_path, limit):
    graph = architecture()
    baseline = compile_architecture(graph, tmp_path / "baseline")
    value = {"max_register_bits": baseline["resource_accounting"]["bank_storage_bits"],
             "max_storage_bits": baseline["resource_accounting"]["bank_storage_bits"],
             "max_compute_units": 1, "max_units": 1, "max_banks": 1,
             "max_cycles": baseline["expected_schedule_cycles"]}[limit]
    graph["constraints"] = {limit: value}
    result = compile_architecture(graph, tmp_path / "limited")
    assert result["status"] == "rejected" and any(limit in error for error in result["errors"])


@pytest.mark.parametrize("constraints", [None, [], "invalid", 5])
def test_malformed_constraints_are_rejected_cleanly(tmp_path, constraints):
    graph = architecture()
    graph["constraints"] = constraints
    result = compile_architecture(graph, tmp_path)
    assert result["status"] == "rejected" and result["rtl_files"] == []
    assert any("constraints must be a dictionary" in error for error in result["errors"])


def test_compute_aliases_each_apply_when_both_are_present(tmp_path):
    graph = architecture()
    graph["constraints"] = {"max_compute_units": 10, "max_units": 1}
    result = compile_architecture(graph, tmp_path)
    assert result["status"] == "rejected" and any("max_units" in error for error in result["errors"])


@pytest.mark.parametrize("size,style", [(2,"mac"), (2,"reduction"), (4,"mac"), (8,"mac")])
def test_native_rtl_signed_arithmetic_transactions_reset_and_backpressure(tmp_path, size, style):
    from monolith.real_eda import discover_toolchain, simulate_iverilog
    if not discover_toolchain().get("available"):
        pytest.skip("Native EDA toolchain unavailable")
    result = compile_architecture(architecture(size, style), tmp_path / "compile")
    assert result["status"] == "complete", result["errors"]
    testbench = tmp_path / "tb.v"
    testbench.write_text(bench(size, result["expected_latency_cycles"]))
    simulation = simulate_iverilog([*result["rtl_files"], testbench], "tb", tmp_path / "simulate",
                                  expected_marker="ARCHITECTURE_COMPILER_PASS", timeout=60)
    assert simulation["simulation_passed"] is True, Path(simulation["log_path"]).read_text()


def test_native_simultaneous_writes_use_distinct_declared_ports(tmp_path):
    from monolith.real_eda import discover_toolchain, simulate_iverilog
    if not discover_toolchain().get("available"):
        pytest.skip("Native EDA toolchain unavailable")
    graph = build_architecture(2, {"chunk_sizes": [[1, 1]]*4,
            "unit_counts": {"mul": 4, "mac": 0, "add": 2},
            "bank_counts": {"A": 1, "B": 1, "C": 1, "temp": 1}, "read_ports": 4, "write_ports": 2})
    result = compile_architecture(graph, tmp_path / "compile")
    assert result["status"] == "complete"
    writes = [row for row in result["lowering_trace"] if row["transformation"] == "write_port_assignment"]
    assert any(row["port"] == 1 for row in writes), "Fixture must exercise the second physical write port"
    testbench = tmp_path / "tb.v"
    testbench.write_text(bench(2, result["expected_latency_cycles"]))
    simulation = simulate_iverilog([*result["rtl_files"], testbench], "tb", tmp_path / "simulate",
                                  expected_marker="ARCHITECTURE_COMPILER_PASS", timeout=60)
    assert simulation["simulation_passed"] is True, Path(simulation["log_path"]).read_text()


def test_actual_compiler_mac_primitive_formal_covers_overflow_and_all_signed_inputs(tmp_path):
    from monolith.architecture_verification import verify_mac_primitive
    from monolith.real_eda import discover_toolchain
    if not discover_toolchain().get("available"):
        pytest.skip("Native EDA toolchain unavailable")
    result = compile_architecture(architecture(), tmp_path / "compile")
    proof = verify_mac_primitive([result["rtl_files"][0]], result["primitive_tops"]["mac"], tmp_path / "proof", timeout=30)
    assert proof["status"] == "pass", proof
