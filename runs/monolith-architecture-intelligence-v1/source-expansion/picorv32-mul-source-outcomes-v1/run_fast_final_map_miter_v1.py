#!/usr/bin/env python3
"""Try unbounded source-to-final-timed-map proof for the PicoRV32 fast PCPI multiplier."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time


ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
OUT = Path(__file__).resolve().parent / "fast-final-map-miter-v1"
SOURCE = ROOT / "runs/monolith-real-1/sources/picorv32/picorv32.v"
QUAL = Path(__file__).resolve().parent / "qualification-v3/result.json"
TIMING = RUN / "measurements/source-sequential-timing/qualification-v1/records/picorv32__picorv32_pcpi_fast_mul.json"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
SBY = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/sby"
TIMEOUT_SECONDS = 660


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    qualification = json.loads(QUAL.read_text())
    timing = json.loads(TIMING.read_text())
    fast = qualification["candidates"]["fast"]
    expected_source = fast["source_file_hashes"][0]
    if sha(SOURCE) != expected_source["sha256"]:
        raise ValueError("Pinned PicoRV32 source changed")
    final_map = ROOT / timing["final_mapped_verilog"]
    if (sha(final_map) != timing["final_mapped_verilog_sha256"] or
            timing["timing_status"] != "measured" or
            any(value != 0 for value in timing["electrical_violations_after_repair"].values())):
        raise ValueError("Final mapped netlist or timing qualification changed")
    OUT.mkdir(parents=True)
    filelist = OUT / "source-map-sources.f"
    filelist.write_text("\n".join(["--top", "picorv32_pcpi_fast_mul", "-D", "SYNTHESIS=1",
                                   str(SOURCE)]) + "\n")
    miter = OUT / "fast_source_map_miter.v"
    miter.write_text("""module fast_source_map_miter (
  input wire clk, resetn,
  input wire pcpi_valid,
  input wire [31:0] pcpi_insn, pcpi_rs1, pcpi_rs2
);
  wire wr_src, wait_src, ready_src;
  wire wr_map, wait_map, ready_map;
  wire [31:0] rd_src, rd_map;
  picorv32_pcpi_fast_mul_source source_inst (
    .clk, .resetn, .pcpi_valid, .pcpi_insn, .pcpi_rs1, .pcpi_rs2,
    .pcpi_wr(wr_src), .pcpi_rd(rd_src), .pcpi_wait(wait_src), .pcpi_ready(ready_src)
  );
  picorv32_pcpi_fast_mul mapped_inst (
    .clk, .resetn, .pcpi_valid, .pcpi_insn, .pcpi_rs1, .pcpi_rs2,
    .pcpi_wr(wr_map), .pcpi_rd(rd_map), .pcpi_wait(wait_map), .pcpi_ready(ready_map)
  );
  reg started = 1'b0;
  always @(posedge clk) begin
    if (!started) assume (!resetn);
    if (started && resetn) begin
      assert (wr_src == wr_map);
      assert (wait_src == wait_map);
      assert (ready_src == ready_map);
      if (ready_src || ready_map) assert (rd_src == rd_map);
    end
    started <= 1'b1;
  end
endmodule
""")
    config = OUT / "fast-source-map.sby"
    config.write_text(
        "[options]\nmode prove\ndepth 20\ntimeout 600\n\n"
        "[engines]\nabc pdr -rfi\n\n"
        "[script]\nread_slang -F source-map-sources.f\n"
        "rename picorv32_pcpi_fast_mul picorv32_pcpi_fast_mul_source\n"
        f"read_liberty -ignore_miss_func {LIBERTY}\n"
        f"read_verilog {final_map}\n"
        "read_verilog -formal -sv fast_source_map_miter.v\n"
        "prep -top fast_source_map_miter\nasync2sync\ndffunmap\n\n"
        "[files]\nsource-map-sources.f\nfast_source_map_miter.v\n"
    )
    command = [str(SBY), "-d", "proof", "fast-source-map.sby"]
    started = time.monotonic()
    proc = subprocess.Popen(command, cwd=OUT, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True)
    try:
        output, _ = proc.communicate(timeout=TIMEOUT_SECONDS)
        status_path = OUT / "proof/status"
        proof_status = status_path.read_text().split()[0] if status_path.exists() else None
        status = "pass" if proc.returncode == 0 and proof_status == "PASS" else "fail"
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            output, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            output, _ = proc.communicate()
        proof_status = None
        status = "timeout"
    log = OUT / "sby.log"
    log.write_text(output)
    result = {
        "schema_version": "monolith-picorv32-fast-final-map-whole-output-pdr-v1",
        "design_id": fast["design_id"],
        "status": status,
        "proof_status": proof_status,
        "return_code": proc.returncode,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "timeout_seconds": TIMEOUT_SECONDS,
        "method": "Whole-output unbounded ABC PDR source-to-exact-final-buffered-map proof after an initial reset edge; PCPI control always checked, result data checked only when ready. All later input sequences are symbolic.",
        "claim_limit": "A pass would prove final-map fidelity for clock-edge reset modeling and valid PCPI outputs, not standalone RV32M functional correctness, arbitrary asynchronous reset pulses, or unconstrained invalid-result data.",
        "source": ref(SOURCE),
        "source_qualification": ref(QUAL),
        "final_timing_qualification": ref(TIMING),
        "final_map": ref(final_map),
        "liberty": ref(LIBERTY),
        "filelist": ref(filelist),
        "miter": ref(miter),
        "config": ref(config),
        "log": ref(log),
        "log_tail": output[-1600:],
        "reproduction_command": f"./.venv/bin/python {Path(__file__).relative_to(ROOT)}",
    }
    if (OUT / "proof/status").exists():
        result["proof_status_file"] = ref(OUT / "proof/status")
    (OUT / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "proof_status", "elapsed_seconds", "log_tail")}, indent=2))


if __name__ == "__main__":
    main()
