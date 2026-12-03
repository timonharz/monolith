#!/usr/bin/env python3
"""Measure repeated-operation latency and initiation interval for the pinned pair."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
SOURCE_ROOT = ROOT / "runs/monolith-v0.3/sources/audit-bgordeev"
MANIFEST = SOURCE_ROOT / "audit-manifest.json"
PAIR_ROOT = TRACK / "source-expansion/bgordeev-int8-matmul-source-outcomes-v2"
PAIR = PAIR_ROOT / "matched-pair.json"
OUT = TRACK / "source-expansion/bgordeev-int8-matmul-ii-outcomes-v1"
RTL = (SOURCE_ROOT / "rtl/sequential_matmul.sv",
       SOURCE_ROOT / "rtl/matmul_controller.sv",
       SOURCE_ROOT / "rtl/systolic_array.sv",
       SOURCE_ROOT / "rtl/systolic_pe.sv")
sys.path.insert(0, str(ROOT))
from monolith.real_eda import discover_toolchain  # noqa: E402

TB = r'''`timescale 1ns/1ps
module tb_bgordeev_pair_ii;
  localparam int N = 4;
  localparam int DATA_WIDTH = 8;
  localparam int ACC_WIDTH = 32;
  logic clk = 0;
  logic rst_n = 0;
  logic start_seq = 0, start_sys = 0;
  logic signed [DATA_WIDTH-1:0] A [N][N];
  logic signed [DATA_WIDTH-1:0] B [N][N];
  logic [N*N*ACC_WIDTH-1:0] c_seq, c_sys;
  logic busy_seq, done_seq, busy_sys, done_sys;
  logic signed [ACC_WIDTH-1:0] expected [N][N];
  integer cycle_count = 0;
  integer seq_accept [0:3], seq_done [0:3], seq_latency [0:3], seq_ii [0:3];
  integer sys_accept [0:3], sys_done [0:3], sys_latency [0:3], sys_ii [0:3];

  always #5 clk = ~clk;
  always @(posedge clk) cycle_count <= cycle_count + 1;

  sequential_matmul #(.DATA_WIDTH(DATA_WIDTH), .ACC_WIDTH(ACC_WIDTH), .MATRIX_SIZE(N)) seq_dut (
    .clk(clk), .rst_n(rst_n), .start(start_seq), .a_in(A), .b_in(B),
    .c_flat(c_seq), .busy(busy_seq), .done(done_seq));

  matmul_controller #(.DATA_WIDTH(DATA_WIDTH), .ACC_WIDTH(ACC_WIDTH), .MATRIX_SIZE(N)) sys_dut (
    .clk(clk), .rst_n(rst_n), .start(start_sys), .a_in(A), .b_in(B),
    .c_flat(c_sys), .busy(busy_sys), .done(done_sys));

  task automatic set_pattern(input integer txn);
    for (int r = 0; r < N; r++) begin
      for (int c = 0; c < N; c++) begin
        A[r][c] = ((r*3 + c*2 + txn) % 13) - 6;
        B[r][c] = ((r*5 + c*7 + txn*2) % 11) - 5;
      end
    end
  endtask

  task automatic make_expected;
    for (int r = 0; r < N; r++) begin
      for (int c = 0; c < N; c++) begin
        expected[r][c] = '0;
        for (int k = 0; k < N; k++) expected[r][c] += A[r][k] * B[k][c];
      end
    end
  endtask

  task automatic check_seq(input integer txn);
    for (int r = 0; r < N; r++) begin
      for (int c = 0; c < N; c++) begin
        if ($signed(c_seq[(r*N+c)*ACC_WIDTH +: ACC_WIDTH]) !== expected[r][c])
          $fatal(1, "SEQ mismatch txn=%0d C[%0d][%0d] got=%0d expected=%0d", txn, r, c,
                 $signed(c_seq[(r*N+c)*ACC_WIDTH +: ACC_WIDTH]), expected[r][c]);
      end
    end
  endtask

  task automatic check_sys(input integer txn);
    for (int r = 0; r < N; r++) begin
      for (int c = 0; c < N; c++) begin
        if ($signed(c_sys[(r*N+c)*ACC_WIDTH +: ACC_WIDTH]) !== expected[r][c])
          $fatal(1, "SYS mismatch txn=%0d C[%0d][%0d] got=%0d expected=%0d", txn, r, c,
                 $signed(c_sys[(r*N+c)*ACC_WIDTH +: ACC_WIDTH]), expected[r][c]);
      end
    end
  endtask

  task automatic run_seq_transactions;
    seq_ii[0] = 0;
    for (int txn = 0; txn < 4; txn++) begin
      set_pattern(txn);
      make_expected();
      start_seq = 1;
      @(posedge clk); #1; seq_accept[txn] = cycle_count;
      if (txn > 0) seq_ii[txn] = seq_accept[txn] - seq_accept[txn-1];
      @(negedge clk); start_seq = 0;
      while (done_seq !== 1'b1) @(negedge clk);
      seq_done[txn] = cycle_count;
      seq_latency[txn] = seq_done[txn] - seq_accept[txn];
      check_seq(txn);
      $display("MEASURE arch=sequential_matmul txn=%0d accept_cycle=%0d done_cycle=%0d latency_cycles=%0d ii_cycles=%0d",
               txn, seq_accept[txn], seq_done[txn], seq_latency[txn], seq_ii[txn]);
    end
  endtask

  task automatic run_sys_transactions;
    sys_ii[0] = 0;
    for (int txn = 0; txn < 4; txn++) begin
      set_pattern(txn);
      make_expected();
      start_sys = 1;
      @(posedge clk); #1; sys_accept[txn] = cycle_count;
      if (txn > 0) sys_ii[txn] = sys_accept[txn] - sys_accept[txn-1];
      @(negedge clk); start_sys = 0;
      while (done_sys !== 1'b1) @(negedge clk);
      sys_done[txn] = cycle_count;
      sys_latency[txn] = sys_done[txn] - sys_accept[txn];
      check_sys(txn);
      $display("MEASURE arch=matmul_controller txn=%0d accept_cycle=%0d done_cycle=%0d latency_cycles=%0d ii_cycles=%0d",
               txn, sys_accept[txn], sys_done[txn], sys_latency[txn], sys_ii[txn]);
    end
  endtask

  initial begin
    repeat (3) @(negedge clk);
    rst_n = 1;
    @(negedge clk);
    run_seq_transactions();
    run_sys_transactions();
    $display("SUMMARY arch=sequential_matmul transactions=4 mean_latency_cycles=%0d mean_ii_cycles=%0d",
             (seq_latency[0] + seq_latency[1] + seq_latency[2] + seq_latency[3]) / 4,
             (seq_ii[1] + seq_ii[2] + seq_ii[3]) / 3);
    $display("SUMMARY arch=matmul_controller transactions=4 mean_latency_cycles=%0d mean_ii_cycles=%0d",
             (sys_latency[0] + sys_latency[1] + sys_latency[2] + sys_latency[3]) / 4,
             (sys_ii[1] + sys_ii[2] + sys_ii[3]) / 3);
    $display("ALL REPEATED TRANSACTIONS PASS");
    $finish;
  end
endmodule
'''


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def main() -> int:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite interval-measurement attempt: {OUT}")
    source_manifest = json.loads(MANIFEST.read_text())
    pair = json.loads(PAIR.read_text())
    if pair.get("status") != "qualified_same_spec_pair" or pair.get("ranker_label_admission") is not True:
        raise ValueError("The linked same-spec pair is not qualified")
    entries = {item["relative_path"]: item["sha256"] for item in source_manifest["source_files"]}
    for path in [*RTL, SOURCE_ROOT / "LICENSE"]:
        if sha(path) != entries.get(path.relative_to(SOURCE_ROOT).as_posix()):
            raise ValueError(f"Pinned RTL/license hash mismatch: {path}")
    OUT.mkdir(parents=True)
    tb_path = OUT / "tb_bgordeev_pair_ii.sv"
    tb_path.write_text(TB)
    toolchain = discover_toolchain()
    tools = toolchain["tools"]
    compile_command = [tools["iverilog"], "-g2012", "-s", "tb_bgordeev_pair_ii", "-o",
                       str(OUT / "sim.vvp"), *[str(path) for path in RTL], str(tb_path)]
    started = time.monotonic()
    build = subprocess.run(compile_command, cwd=OUT, text=True, capture_output=True, timeout=180)
    (OUT / "compile.stdout").write_text(build.stdout)
    (OUT / "compile.stderr").write_text(build.stderr)
    if build.returncode != 0:
        raise RuntimeError(f"Icarus compile failed: {build.stderr[-1000:]}")
    sim = subprocess.run([tools["vvp"], str(OUT / "sim.vvp")], cwd=OUT,
                         text=True, capture_output=True, timeout=180)
    (OUT / "simulation.stdout").write_text(sim.stdout)
    (OUT / "simulation.stderr").write_text(sim.stderr)
    if sim.returncode != 0 or "ALL REPEATED TRANSACTIONS PASS" not in sim.stdout:
        raise RuntimeError("Repeated-transaction testbench failed; inspect preserved simulation logs")
    import re
    measurements = re.findall(
        r"MEASURE arch=(\S+) txn=(\d+) accept_cycle=(\d+) done_cycle=(\d+) latency_cycles=(\d+) ii_cycles=(\d+)",
        sim.stdout)
    records = {}
    for arch in ("sequential_matmul", "matmul_controller"):
        rows = [row for row in measurements if row[0] == arch]
        if len(rows) != 4:
            raise ValueError(f"Expected four transaction records for {arch}, got {len(rows)}")
        latencies = [int(row[4]) for row in rows]
        iis = [int(row[5]) for row in rows[1:]]
        records[arch] = {"transactions": 4, "latency_cycles": latencies,
                         "initiation_interval_cycles": iis,
                         "mean_latency_cycles": sum(latencies) / len(latencies),
                         "mean_initiation_interval_cycles": sum(iis) / len(iis),
                         "latency_consistent": len(set(latencies)) == 1,
                         "initiation_interval_consistent": len(set(iis)) == 1}
    if records["sequential_matmul"]["mean_latency_cycles"] != 81 or records["matmul_controller"]["mean_latency_cycles"] != 11:
        raise ValueError(f"Repeated-run latency disagrees with upstream integration bench: {records}")
    result = {"schema_version": "monolith-repeated-transaction-measurement-v1",
              "status": "passed", "source_pair": str(PAIR.relative_to(ROOT)),
              "source_pair_sha256": sha(PAIR), "rtl_source_manifest": str(MANIFEST.relative_to(ROOT)),
              "rtl_source_manifest_sha256": sha(MANIFEST),
              "testbench": str(tb_path.relative_to(ROOT)), "testbench_sha256": sha(tb_path),
              "testbench_scope": "Four repeated transactions per architecture, independent golden matrix multiplication for every transaction, start pulsed on the first legal idle/done negedge, acceptance/done cycles measured on the shared clock.",
              "reset_protocol": "Active-low reset asserted for three rising edges, then deasserted before transactions.",
              "functional_contract": pair["specification"], "records": records,
              "compile_command": compile_command, "compile_return_code": build.returncode,
              "simulation_return_code": sim.returncode,
              "simulation_stdout_sha256": sha(OUT / "simulation.stdout"),
              "toolchain": toolchain, "elapsed_seconds": time.monotonic() - started,
              "limitations": ["Finite four-transaction simulation per architecture; not an unbounded proof.",
                              "This measures cycles only. Nanosecond end-to-end latency and sustained transaction rate are computed in the comparison receipt using separately qualified Nangate45 operating periods.",
                              "No physical or silicon throughput measurement is claimed."]}
    write_json(OUT / "result.json", result)
    print(json.dumps({"status": result["status"], "records": records,
                      "receipt": str((OUT / "result.json").relative_to(ROOT)),
                      "elapsed_seconds": result["elapsed_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
