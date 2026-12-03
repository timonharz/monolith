#!/usr/bin/env python3
"""Check every read output of a source register file against its exact map."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from run_hardware import FILES, INCLUDE, LIBERTY, ROOT, RUN, TOPS


SBY = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/sby"
TIMEOUT_SECONDS = 360


def artifact(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def miter(top: str) -> str:
    ports = (".clk(clk), .reset_n(reset_n), .raddr_a(raddr_a), "
             ".raddr_b(raddr_b), .waddr(waddr), .wdata(wdata), .we(we)")
    return f"""module source_map_miter (
    input wire clk, reset_n,
    input wire [4:0] raddr_a, raddr_b, waddr,
    input wire [31:0] wdata,
    input wire we
);
  wire [31:0] src_a, src_b, map_a, map_b;
  {top}_source source_inst (
    {ports}, .rdata_a(src_a), .rdata_b(src_b)
  );
  {top} mapped_inst (
    {ports}, .rdata_a(map_a), .rdata_b(map_b)
  );
  reg started = 1'b0;
  always @(posedge clk) begin
    if (!started) assume (!reset_n);
    if (started && reset_n) begin
      assert (src_a == map_a);
      assert (src_b == map_b);
    end
    started <= 1'b1;
  end
endmodule
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(TOPS))
    args = parser.parse_args()
    name, top = args.candidate, TOPS[args.candidate]
    base = RUN / "candidates" / name
    output = base / "source-map-miter-v1"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite proof {output}")
    synthesis = json.loads((base / "synthesis/result.json").read_text())
    timing = json.loads((base / "timing/result.json").read_text())
    if synthesis["status"] != "complete" or timing["measurement_status"] != "measured":
        raise ValueError(f"Incomplete map or timing qualification for {name}")
    mapped = Path(synthesis["mapped_verilog"])
    output.mkdir(parents=True)
    filelist = output / "source-map-sources.f"
    filelist.write_text("\n".join(["--top", top, "-D", "SYNTHESIS=1",
                                    *[part for inc in INCLUDE for part in ("-I", str(inc))],
                                    *[str(p) for p in FILES]]) + "\n")
    miter_path = output / "source_map_miter.v"
    miter_path.write_text(miter(top))
    config = output / "source-map-miter.sby"
    config.write_text(
        "[options]\nmode prove\ndepth 20\ntimeout 300\n\n"
        "[engines]\nabc pdr -rfi\n\n"
        "[script]\n"
        "read_slang -F source-map-sources.f\n"
        f"rename {top} {top}_source\n"
        f"read_liberty -ignore_miss_func {LIBERTY}\n"
        f"read_verilog {mapped}\n"
        "read_verilog -formal -sv source_map_miter.v\n"
        "prep -top source_map_miter\n"
        "async2sync\ndffunmap\n\n"
        "[files]\nsource-map-sources.f\nsource_map_miter.v\n"
    )
    command = [str(SBY), "-d", "proof", "source-map-miter.sby"]
    started = time.monotonic()
    proc = subprocess.Popen(command, cwd=output, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True)
    try:
        log_text, _ = proc.communicate(timeout=TIMEOUT_SECONDS)
        status_path = output / "proof/status"
        proof_status = status_path.read_text().split()[0] if status_path.exists() else None
        status = "pass" if proc.returncode == 0 and proof_status == "PASS" else "fail"
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            log_text, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            log_text, _ = proc.communicate()
        proof_status = None
        status = "timeout"
    log = output / "sby.log"
    log.write_text(log_text)
    result = {
        "schema_version": "monolith-cva6-ibex-register-file-source-map-miter-v1",
        "candidate": name,
        "top": top,
        "status": status,
        "proof_status": proof_status,
        "return_code": proc.returncode,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "timeout_seconds": TIMEOUT_SECONDS,
        "method": "Whole-output unbounded ABC PDR miter of pinned source and exact Nangate45 map after an initial reset edge; both 32-bit asynchronous read outputs are asserted equal for arbitrary later reads, writes and resets.",
        "claim_limit": "Clock-edge model only; no claim for asynchronous reset pulses between edges, routed timing, power, or silicon behavior.",
        "command": command,
        "sources": [artifact(path) for path in FILES],
        "liberty": artifact(LIBERTY),
        "mapped": artifact(mapped),
        "filelist": artifact(filelist),
        "miter": artifact(miter_path),
        "config": artifact(config),
        "log": artifact(log),
        "log_tail": log_text[-1600:],
        "reproduction_command": f"./.venv/bin/python {Path(__file__).relative_to(ROOT)} {name}",
    }
    if (output / "proof/status").exists():
        result["proof_status_file"] = artifact(output / "proof/status")
    (output / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("candidate", "status", "elapsed_seconds", "log_tail")}, indent=2))


if __name__ == "__main__":
    main()
