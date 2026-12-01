"""Independent transaction verification for signed integer matrix accelerators.

Python generates mathematical expectations without reading architecture schedules,
training examples or compiler cycle estimates. Native Icarus observes handshakes
and output publication. Finite simulation and bounded SAT have separate scopes.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import re
from typing import Sequence

from . import real_eda

VERIFICATION_VERSION = "monolith-v0.3-transaction-verification-v1"
PASS_MARKER = "MONOLITH_ARCH_PASS"


def independent_reference(a: Sequence[int], b: Sequence[int], size: int) -> list[int]:
    """Row-major signed8 × signed8 with a signed32 wrapping accumulator.

    This deliberately uses only integer arithmetic and indexing, independently
    of the graph mapper, compiler, learned model and any source RTL algorithm.
    """
    if isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= 8 or len(a) != size * size or len(b) != size * size:
        raise ValueError("Reference requires integer N in [1,8] and exactly N*N entries per matrix")
    if any(isinstance(value, bool) or not isinstance(value, int) or not -128 <= value <= 127 for value in [*a, *b]):
        raise ValueError("Matrix operands must be signed8 integers in [-128,127]")
    result = []
    for row in range(size):
        for column in range(size):
            accumulator = 0
            for inner in range(size):
                accumulator = (accumulator + a[row * size + inner] * b[inner * size + column]) & 0xFFFFFFFF
            result.append(accumulator - (1 << 32) if accumulator & (1 << 31) else accumulator)
    return result


def stimulus_cases(size: int, seed: int = 42, samples: int = 16) -> list[dict]:
    """Deterministic directed/extreme/random tests, never a training corpus."""
    if isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= 8 or samples < 0:
        raise ValueError("Stimulus requires integer N in [1,8] and samples >= 0")
    rng = random.Random(seed)
    count = size * size
    identity = [int(row == col) for row in range(size) for col in range(size)]
    pattern = [((index * 53 + 17) % 256) - 128 for index in range(count)]
    raw = [
        ("zeros", [0] * count, pattern),
        ("left_identity", identity, pattern),
        ("right_identity", pattern, identity),
        ("negative", [-1 - index % 127 for index in range(count)], [-127 + index % 127 for index in range(count)]),
        ("signed_extrema", [-128 if index % 2 else 127 for index in range(count)], [127 if index % 3 else -128 for index in range(count)]),
        ("minus128_squared", [-128] * count, [-128] * count),
        ("positive_extrema", [127] * count, [127] * count),
        ("cancellation", [-128 if i % 2 == 0 else 127 for i in range(count)],
                         [1 if i % 2 == 0 else -1 for i in range(count)]),
    ]
    for index in range(samples):
        raw.append((f"random_{index}", [rng.randint(-128, 127) for _ in range(count)],
                    [rng.randint(-128, 127) for _ in range(count)]))
    return [{"name": name, "a": a, "b": b, "expected": independent_reference(a, b, size)} for name, a, b in raw]


def _packed(values: Sequence[int], bits: int) -> str:
    value = sum((entry & ((1 << bits) - 1)) << (bits * index) for index, entry in enumerate(values))
    width = bits * len(values)
    return f"{width}'h{value:0{(width + 3) // 4}x}"


def _freeze(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != content:
        raise ValueError(f"Verification inputs changed: {path}; use a separate run directory")
    if not path.exists():
        path.write_text(content)


def _persist_summary(path: Path, result: dict, *, reused: bool) -> None:
    """Keep the original evidence bytes; reuse costs belong to the call receipt.

    The native cache validates its source/tool/output hashes before reporting
    reuse. Higher-level wrappers also hash this summary, so transient zero-cost
    and ``reused`` fields must never rewrite previously retained evidence.
    """
    if reused and path.exists():
        return
    real_eda._json(path, result)


def _testbench(top: str, size: int, cases: list[dict], max_cycles: int) -> str:
    assignments = "\n".join(
        f"    a_cases[{i}]={_packed(case['a'], 8)}; b_cases[{i}]={_packed(case['b'], 8)}; expected[{i}]={_packed(case['expected'], 32)};"
        for i, case in enumerate(cases))
    # The scoreboard samples handshakes before NBA and publication after NBA.
    # This distinguishes first-valid latency from the later acceptance edge.
    return f"""`timescale 1ns/1ps
// Independent verification fixture; excluded_training=true; {VERIFICATION_VERSION}
module monolith_transaction_tb;
  localparam integer N={size}, CASES={len(cases)}, LIMIT={max_cycles}, QMAX=1024;
  reg clk=0; always #5 clk=~clk;
  reg rst=1, in_valid=0, out_ready=0;
  reg [N*N*8-1:0] a_flat=0,b_flat=0;
  wire in_ready,out_valid; wire [N*N*32-1:0] c_flat;
  {top} dut(.clk(clk),.rst(rst),.in_valid(in_valid),.in_ready(in_ready),
    .a_flat(a_flat),.b_flat(b_flat),.out_valid(out_valid),.out_ready(out_ready),.c_flat(c_flat));
  reg [N*N*8-1:0] a_cases[0:CASES-1],b_cases[0:CASES-1];
  reg [N*N*32-1:0] expected[0:CASES-1];
  integer q_case[0:QMAX-1],q_accept[0:QMAX-1],q_first[0:QMAX-1],q_phase[0:QMAX-1];
  integer head=0,tail=0,cycle=0,accepted=0,completed=0,aborted=0;
  integer first_valid_count=0,hold_input_cycles=0,blocked_cycles=0;
  integer reset_inflight=0,reset_blocked=0,continuous_completions=0;
  integer last_continuous_output=-1;
  reg was_blocked=0; reg [N*N*32-1:0] blocked_value=0;
  reg last_accept=0,last_output=0;
  integer i,sent,goal,guard;

  task fail_check;
    input [511:0] reason;
    begin $display("MONOLITH_ARCH_FAIL cycle=%0d reason=%0s",cycle,reason); $fatal(1,"transaction verification failed"); end
  endtask
  task timeout_check;
    input [511:0] reason;
    begin $display("MONOLITH_ARCH_TIMEOUT cycle=%0d reason=%0s",cycle,reason); $fatal(1,"transaction watchdog expired"); end
  endtask
  task tick;
    input reset_value,input_valid_value,output_ready_value;
    input integer case_id,phase;
    begin
      @(negedge clk);
      rst=reset_value; in_valid=input_valid_value; out_ready=output_ready_value;
      a_flat=a_cases[case_id]; b_flat=b_cases[case_id];
      @(posedge clk); cycle=cycle+1; last_accept=0; last_output=0;
      if (rst) begin
        if (tail>head) begin
          aborted=aborted+tail-head;
          if (out_valid===1'b1 && !out_ready) reset_blocked=reset_blocked+1;
          if (out_valid===1'b0) reset_inflight=reset_inflight+1;
        end
        head=0; tail=0; was_blocked=0;
      end else begin
        if ((in_ready!==1'b0)&&(in_ready!==1'b1)) fail_check("unknown in_ready");
        if ((out_valid!==1'b0)&&(out_valid!==1'b1)) fail_check("unknown out_valid");
        if (was_blocked && ((out_valid!==1'b1)||(c_flat!==blocked_value))) fail_check("output changed while blocked");
        if (in_valid && !in_ready) hold_input_cycles=hold_input_cycles+1;
        if (out_valid && !out_ready) blocked_cycles=blocked_cycles+1;
        if (out_valid) begin
          if (head>=tail) fail_check("unsolicited or duplicate output");
          if (c_flat!==expected[q_case[head]]) fail_check("output differs from independent signed matmul");
        end
        if (out_valid && out_ready) begin
          if (q_first[head]<0) fail_check("output accepted before first-valid observation");
          completed=completed+1; last_output=1;
          $display("MONOLITH_OUTPUT cycle=%0d accept=%0d first=%0d phase=%0d case=%0d",cycle,q_accept[head],q_first[head],q_phase[head],q_case[head]);
          if (q_phase[head]==1) begin
            continuous_completions=continuous_completions+1;
            if (last_continuous_output>=0) $display("MONOLITH_INTERVAL cycles=%0d",cycle-last_continuous_output);
            last_continuous_output=cycle;
          end
          head=head+1;
        end
        if (in_valid && in_ready) begin
          if (tail>=QMAX) fail_check("scoreboard queue limit exceeded");
          q_case[tail]=case_id; q_accept[tail]=cycle; q_first[tail]=-1; q_phase[tail]=phase;
          tail=tail+1; accepted=accepted+1; last_accept=1;
        end
        if (tail>head && cycle-q_accept[head]>LIMIT) timeout_check("outstanding transaction exceeded cycle limit");
      end
      #1;
      if (rst) begin
        if (out_valid!==1'b0) fail_check("reset did not clear out_valid");
      end else begin
        if ((out_valid!==1'b0)&&(out_valid!==1'b1)) fail_check("unknown published out_valid");
        if (out_valid) begin
          if (head>=tail) fail_check("unsolicited post-edge output");
          if (c_flat!==expected[q_case[head]]) fail_check("published output differs from signed matmul");
          if (q_first[head]<0) begin
            q_first[head]=cycle; first_valid_count=first_valid_count+1;
            $display("MONOLITH_FIRST cycle=%0d latency=%0d phase=%0d case=%0d",cycle,cycle-q_accept[head],q_phase[head],q_case[head]);
          end
        end
      end
      was_blocked=(!rst && out_valid && !out_ready); blocked_value=c_flat;
    end
  endtask
  task submit;
    input integer case_id,phase;
    input ready_value;
    integer waiting;
    begin
      waiting=0;
      begin: wait_accept
        while (1) begin
          tick(0,1,ready_value,case_id,phase);
          if (last_accept) disable wait_accept;
          waiting=waiting+1; if(waiting>LIMIT) timeout_check("input never accepted");
        end
      end
    end
  endtask
  task drain;
    integer waiting;
    begin
      waiting=0;
      while(head<tail) begin
        tick(0,0,1,0,0); waiting=waiting+1;
        if(waiting>LIMIT) timeout_check("output never completed");
      end
    end
  endtask
  task wait_publication;
    integer waiting;
    begin
      waiting=0;
      while(out_valid!==1'b1) begin
        tick(0,0,0,0,0); waiting=waiting+1;
        if(waiting>LIMIT) timeout_check("output never became valid");
      end
    end
  endtask
  initial begin
{assignments}
    // Reset before the first transaction.
    tick(1,0,0,0,0); tick(1,0,0,0,0); tick(0,0,1,0,0);
    // Every mathematical vector is checked against the independent Python result.
    for(i=0;i<CASES;i=i+1) begin submit(i,0,1); drain(); end
    // Continuous valid input, changed only after acceptance; continuous ready output.
    sent=0; goal=completed+CASES; guard=0;
    while(completed<goal) begin
      if(sent<CASES) tick(0,1,1,sent,1); else tick(0,0,1,0,1);
      if(last_accept) sent=sent+1;
      guard=guard+1; if(guard>LIMIT*CASES) timeout_check("continuous traffic did not drain");
    end
    // Hold a valid result blocked for several edges and then consume it.
    submit(4,2,0); wait_publication(); repeat(8) tick(0,0,0,0,2); drain();
    // Abort an in-flight transaction; the next request must not see its result.
    submit(5,3,0); tick(1,0,0,0,3); tick(0,0,1,0,3);
    submit(1,3,1); drain();
    // Abort an already published blocked result, then accept a fresh transaction.
    submit(6,4,0); wait_publication(); repeat(3) tick(0,0,0,0,4);
    tick(1,0,0,0,4); tick(0,0,1,0,4); submit(2,4,1); drain();
    // Idle edges detect stale or duplicated output after the scoreboard empties.
    repeat(8) tick(0,0,1,0,0);
    if(accepted != completed+aborted) fail_check("transaction conservation mismatch");
    if(continuous_completions != CASES) fail_check("continuous completion count mismatch");
    $display("MONOLITH_COUNTS accepted=%0d completed=%0d aborted=%0d first_valid=%0d continuous=%0d held_input=%0d blocked=%0d reset_inflight=%0d reset_blocked=%0d cycles=%0d",accepted,completed,aborted,first_valid_count,continuous_completions,hold_input_cycles,blocked_cycles,reset_inflight,reset_blocked,cycle);
    $display("{PASS_MARKER}"); $finish;
  end
endmodule
"""


def _parse_log(log: str) -> dict:
    publications = [int(match.group(1)) for match in re.finditer(r"^MONOLITH_FIRST .*?latency=(\d+)", log, re.M)]
    latencies = [int(match.group(2)) - int(match.group(1)) for match in
                 re.finditer(r"^MONOLITH_OUTPUT .*?accept=(\d+) first=(\d+)", log, re.M)]
    intervals = [int(match.group(1)) for match in re.finditer(r"^MONOLITH_INTERVAL cycles=(\d+)", log, re.M)]
    counts_line = re.search(r"^MONOLITH_COUNTS (.*)$", log, re.M)
    counts = {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", counts_line.group(1))} if counts_line else {}
    return {
        "latency_cycles": latencies,
        "first_valid_latencies_including_reset_aborted": publications,
        "latency_cycles_min": min(latencies) if latencies else None,
        "latency_cycles_max": max(latencies) if latencies else None,
        "latency_cycles_mean": sum(latencies) / len(latencies) if latencies else None,
        "output_accept_intervals_cycles": intervals,
        "steady_state_output_interval_cycles": sum(intervals) / len(intervals) if intervals else None,
        "accepted_transactions": counts.get("accepted"), "completed_transactions": counts.get("completed"),
        "reset_aborted_transactions": counts.get("aborted"),
        "continuous_completed_transactions": counts.get("continuous"),
        "held_input_cycles": counts.get("held_input"), "backpressure_cycles": counts.get("blocked"),
        "reset_during_inflight_checks": counts.get("reset_inflight"),
        "reset_during_blocked_output_checks": counts.get("reset_blocked"),
        "observed_clock_edges": counts.get("cycles"),
        "measurement_basis": "For completed transactions, Icarus observed acceptance edge to first post-edge out_valid; intervals between actual accepted outputs under continuous valid input and ready output. Reset-aborted publications are listed separately. Compiler cycle estimates are not read.",
    }


def verify_rtl(files, top: str, size: int, run_dir, *, seed: int = 42,
               timeout: float = 120, resume: bool = True, samples: int = 16,
               max_cycles: int = 20000, tool_root=None, include_dirs=(), defines=()) -> dict:
    """Verify the common ready/valid matrix interface with an independent simulator.

    Status is ``pass``, ``fail`` (observed violation), ``error`` (tool/input error),
    or ``timeout`` (wall-clock or cycle watchdog). Only pass permits measured
    performance to be interpreted. Testbench source and stimulus remain inspectable.
    """
    directory = Path(run_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    result = {"verification_version": VERIFICATION_VERSION, "status": "error", "size": size,
              "seed": seed, "formal_proof": False, "training_labels_added": [],
              "scope": "Finite independent signed matmul and ready/valid/reset simulation; not full formal proof or silicon validation"}
    try:
        top = real_eda._identifier(top)
        if not isinstance(max_cycles, int) or max_cycles < 1 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("max_cycles and timeout must be positive")
        cases = stimulus_cases(size, seed, samples)
        stimuli = {"version": VERIFICATION_VERSION, "size": size, "seed": seed, "samples": samples,
                   "layout": "row-major; element zero is least-significant slice", "signed_operand_bits": 8,
                   "accumulator_bits": 32, "overflow": "wrap modulo2^32", "excluded_training": True, "cases": cases}
        stimulus_path, tb_path = directory / "stimulus.json", directory / "transaction_tb.sv"
        _freeze(stimulus_path, json.dumps(stimuli, indent=2, sort_keys=True) + "\n")
        _freeze(tb_path, _testbench(top, size, cases, max_cycles))
        simulation = real_eda.simulate_iverilog([*files, tb_path], "monolith_transaction_tb", directory / "simulation",
            include_dirs=include_dirs, defines=defines, expected_marker=PASS_MARKER,
            timeout=timeout, resume=resume, tool_root=tool_root)
        log = Path(simulation["log_path"]).read_text()
        runtime_log = log.rsplit("COMMAND ", 1)[-1].partition("\n")[2]
        failed = re.search(r"^MONOLITH_ARCH_FAIL .*", runtime_log, re.M)
        watchdog = re.search(r"^MONOLITH_ARCH_TIMEOUT .*", runtime_log, re.M)
        status = ("timeout" if simulation.get("timed_out") or watchdog else "fail" if failed else
                  "pass" if simulation.get("simulation_passed") else "error")
        metrics = _parse_log(runtime_log)
        if status == "pass" and (not metrics["latency_cycles"] or not metrics["output_accept_intervals_cycles"]
                or metrics["accepted_transactions"] != metrics["completed_transactions"] + metrics["reset_aborted_transactions"]):
            status = "error"
            result["error"] = "Simulator pass marker lacked complete independent measurement/accounting evidence"
        result.update(status=status, simulation=simulation, metrics=metrics,
                      measured_performance_valid=status == "pass", test_case_count=len(cases),
                      failure=failed.group() if failed else watchdog.group() if watchdog else None,
                      artifacts={"stimulus_json": str(stimulus_path), "testbench_rtl": str(tb_path),
                                 "simulator_log": simulation["log_path"], "summary": str(directory / "verification.json")},
                      tool_invocations=simulation["tool_invocations"], new_tool_invocations=simulation["new_tool_invocations"],
                      reused=simulation["reused"])
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}", measured_performance_valid=False)
    # An incompatible rerun must not erase the previously retained experiment.
    report = directory / "verification.json"
    if report.exists() and "simulation" not in result:
        report = directory / "verification_request_error.json"
    _persist_summary(report, result, reused=bool(result.get("reused")))
    return result


def verify_architecture(graph, compiled_artifact, run_dir, seed: int = 42,
                        timeout: float = 120, resume: bool = True, **kwargs) -> dict:
    """Adapt compiler artifacts without consulting expected schedule/cycle fields."""
    artifact = compiled_artifact if isinstance(compiled_artifact, dict) else vars(compiled_artifact)
    files = artifact.get("files") or artifact.get("rtl_files")
    if files is None and artifact.get("rtl_path"):
        files = [artifact["rtl_path"]]
    size = artifact.get("size") or artifact.get("n")
    if size is None:
        if isinstance(graph, dict):
            size = graph.get("size") or graph.get("n") or graph.get("workload", {}).get("size") or graph.get("metadata", {}).get("size")
        else:
            size = getattr(graph, "size", None)
    result = verify_rtl(files or [], artifact.get("top", artifact.get("top_module", "monolith_accelerator")),
                        size, run_dir, seed=seed, timeout=timeout, resume=resume, **kwargs)
    result["compiler_expected_cycles_used"] = False
    destination = Path(run_dir).resolve() / ("verification.json" if "simulation" in result else "verification_request_error.json")
    _persist_summary(destination, result, reused=bool(result.get("reused")))
    return result


def verify_mac_primitive(files, top: str, run_dir, *, a_port="a", b_port="b",
                         acc_port="acc", y_port="y", timeout=120, resume=True,
                         tool_root=None, include_dirs=()) -> dict:
    """SAT-check an actual fixed-width combinational primitive for every input.

    Exhaustive means the defined 8+8+32 input bits of this primitive only. It
    makes no sequential accelerator/protocol or unbounded proof claim.
    """
    directory = Path(run_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    for name in (top, a_port, b_port, acc_port, y_port):
        real_eda._identifier(name)
    reference = directory / "independent_mac_reference.v"
    wrapper = directory / "candidate_mac_wrapper.v"
    _freeze(reference, """module independent_mac_reference(input [7:0] a,b,input [31:0] acc,output [31:0] y);
wire signed [15:0] product=$signed(a)*$signed(b);
wire [31:0] extended={{16{product[15]}},product};
assign y=acc+extended;
endmodule
""")
    _freeze(wrapper, f"""module candidate_mac_wrapper(input [7:0] a,b,input [31:0] acc,output [31:0] y);
{top} dut(.{a_port}(a),.{b_port}(b),.{acc_port}(acc),.{y_port}(y));
endmodule
""")
    proof = real_eda.verify_equivalence([reference], "independent_mac_reference", [*files, wrapper],
        "candidate_mac_wrapper", directory / "sat", frontend="verilog", include_dirs=include_dirs,
        timeout=timeout, resume=resume, tool_root=tool_root)
    result = {"verification_version": VERIFICATION_VERSION, "status": "pass" if proof.get("equivalent") is True
              else "fail" if proof.get("equivalent") is False else "timeout" if proof.get("timed_out") else "error",
              "proof_scope": "All 2^48 defined combinational inputs for this fixed 8×8+32 signed primitive; no sequential accelerator proof",
              "kind": "fixed_width_combinational_sat", "sequential_proof": False, "primitive_top": top, "proof": proof,
              "training_labels_added": [], "tool_invocations": proof["tool_invocations"],
              "new_tool_invocations": proof["new_tool_invocations"]}
    _persist_summary(directory / "primitive_verification.json", result, reused=bool(proof.get("reused")))
    return result


def verify_bounded_matmul(files, top: str, size: int, run_dir, *, steps: int = 32,
                          timeout: float = 120, resume: bool = True, tool_root=None,
                          include_dirs=(), check_arithmetic: bool = True) -> dict:
    """Bounded N=2 symbolic arithmetic/protocol check, never an unbounded proof.

    A reset is followed by one symbolic transaction. Output is blocked until the
    final two symbolic edges. Every signed8 matrix is considered, but the reset,
    input-valid and output-ready schedule and finite horizon are fixed. Use a
    horizon based on independently observed simulation plus drain margin.
    """
    directory = Path(run_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if size != 2 or not isinstance(steps, int) or not 8 <= steps <= 96:
        raise ValueError("Bounded symbolic matrix check supports N=2 and 8..96 steps")
    top = real_eda._identifier(top)
    products, sums = [], []
    for row in range(2):
        for column in range(2):
            terms = []
            for inner in range(2):
                name = f"product_{row}_{column}_{inner}"
                products.append(f"wire signed [15:0] {name}=$signed(a_flat[{8*(row*2+inner)} +:8])*$signed(b_flat[{8*(inner*2+column)} +:8]);")
                terms.append(f"{{{{16{{{name}[15]}}}},{name}}}")
            sums.append(f"assign mathematical_result[{32*(row*2+column)} +:32]={terms[0]}+{terms[1]};")
    harness = directory / "bounded_matmul_harness.v"
    arithmetic_violation = "||(c_flat!=expected)" if check_arithmetic else ""
    content = f"""// Bounded symbolic verification harness; excluded_training=true.
module monolith_bounded_harness(input clk,rst,in_valid,out_ready,
    input [31:0] a_flat,b_flat,output fail,output done);
wire in_ready,out_valid; wire [127:0] c_flat,mathematical_result;
{top} dut(.clk(clk),.rst(rst),.in_valid(in_valid),.in_ready(in_ready),
 .a_flat(a_flat),.b_flat(b_flat),.out_valid(out_valid),.out_ready(out_ready),.c_flat(c_flat));
{chr(10).join(products)}
{chr(10).join(sums)}
reg pending,accepted,completed,was_stalled,bad_seen;
reg [127:0] expected,held;
wire violation=(!rst)&&((out_valid&&(!pending{arithmetic_violation}))||
 (was_stalled&&(!out_valid||(c_flat!=held))));
assign fail=bad_seen||violation;
assign done=accepted&&completed;
always @(posedge clk) begin
 if(rst) begin pending<=0;accepted<=0;completed<=0;was_stalled<=0;bad_seen<=0;expected<=0;held<=0;end
 else begin
  bad_seen<=bad_seen||violation;
  was_stalled<=out_valid&&!out_ready;held<=c_flat;
  if(out_valid&&out_ready) begin pending<=0;completed<=1;end
  if(in_valid&&in_ready) begin pending<=1;accepted<=1;expected<=mathematical_result;end
 end
end
endmodule
"""
    _freeze(harness, content)
    toolchain = real_eda._require(tool_root)
    spec = {"kind": "bounded_transaction_matmul", "verification_version": VERIFICATION_VERSION,
            "source": real_eda._sources([*files, harness], include_dirs), "top": top, "size": size,
            "steps": steps, "toolchain": toolchain, "check_arithmetic": check_arithmetic,
            "stimulus_constraints": {"reset_steps": [1], "in_valid_steps": [2],
                                     "out_ready_steps": [steps-1, steps]},
            "claim": ("Bounded sequential SAT for all signed8 N=2 matrices under one reset/input/backpressure schedule. Not an unbounded accelerator proof."
                      if check_arithmetic else "Bounded protocol-only SAT under one reset/input/backpressure schedule: no unsolicited output, blocked-output stability and completion. Arithmetic is not checked; not an unbounded accelerator proof.")}
    filelists = {}
    script = real_eda._read([*files, harness], "monolith_bounded_harness", include_dirs=include_dirs,
                            frontend="verilog", filelists=filelists)
    script += ("hierarchy -check -top monolith_bounded_harness\nproc\nflatten\n"
               "async2sync\nmemory_map\nopt\ndffunmap\ncheck -assert\nwrite_json bounded_netlist.json\n"
               f"sat -verify -seq {steps} -set-init-zero -set-def-inputs "
               f"-set rst 0 -set-at 1 rst 1 -set in_valid 0 -set-at 2 in_valid 1 "
               f"-set out_ready 0 -set-at {steps-1} out_ready 1 -set-at {steps} out_ready 1 "
               f"-prove fail 0 -prove done 1 -prove-skip {steps-1} -show-inputs -show-outputs "
               "-dump_json counterexample.json\n")
    proof = real_eda._run_yosys(directory / "sat", spec, script, ["bounded_netlist.json"],
                               timeout, resume, toolchain, filelists)
    log = Path(proof["log_path"]).read_text()
    counterexample = Path(proof["run_dir"]) / "counterexample.json"
    proven = proof["status"] == "complete" and "SAT proof finished - no model found: SUCCESS!" in log
    disproven = counterexample.exists() and "proof did fail" in log
    if counterexample.exists():
        proof["output_sha256"]["counterexample.json"] = real_eda._sha(counterexample)
    proof = real_eda._finish(proof, bounded_proof_passed=proven,
                            counterexample_path=str(counterexample) if counterexample.exists() else None)
    result = {"verification_version": VERIFICATION_VERSION,
              "status": "pass" if proven else "fail" if disproven else "timeout" if proof["timed_out"] else "error",
              "proof_status": "bounded_proven" if proven else "bounded_counterexample" if disproven else "not_proven",
              "size": size, "steps": steps, "check_arithmetic": check_arithmetic,
              "initial_state_assumption": "All formal registers start at zero before the explicit reset; arbitrary-state reset recovery is not proved",
              "unbounded_proof": False, "proof_scope": spec["claim"],
              "proof": proof, "training_labels_added": [], "tool_invocations": proof["tool_invocations"],
              "new_tool_invocations": proof["new_tool_invocations"]}
    _persist_summary(directory / "bounded_verification.json", result, reused=bool(proof.get("reused")))
    return result
