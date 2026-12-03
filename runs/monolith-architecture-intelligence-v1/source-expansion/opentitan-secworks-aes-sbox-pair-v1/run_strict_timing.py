#!/usr/bin/env python3
"""Measure OpenTitan S-box combinational delay with the established strict STA policy."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from run_source_proof import ROOT, RUN, TOPS, check_sources, ref, save

sys.path.insert(0, str(ROOT))
from monolith.real_timing import discover_opensta  # noqa: E402


SHARED_HARNESS = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/secworks-aes-sbox-pair-v1/run_strict_timing.py"
spec = importlib.util.spec_from_file_location("secworks_strict_combinational_harness", SHARED_HARNESS)
if spec is None or spec.loader is None:
    raise RuntimeError("Cannot load the audited common combinational timing harness")
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)


def script(netlist: Path, top: str) -> str:
    original = shared.script(netlist)
    old = "link_design -no_black_boxes aes_sbox"
    if original.count(old) != 1:
        raise ValueError("Common timing harness top cannot be adapted unambiguously")
    return original.replace(old, f"link_design -no_black_boxes {top}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(TOPS))
    args = parser.parse_args()
    check_sources()
    base = RUN / "candidates" / args.candidate
    synthesis = json.loads((base / "synthesis/result.json").read_text())
    proof = json.loads((base / "source-to-final-map-v1/result.json").read_text())
    netlist = base / "synthesis/mapped.v"
    if synthesis["status"] != "complete" or proof["status"] != "pass" or \
       proof["mapped_netlist"]["sha256"] != ref(netlist)["sha256"]:
        raise ValueError("Exact original-to-map proof is required before timing")
    out = base / "strict-timing-original-v1"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite strict timing: {out}")
    out.mkdir()
    tool = discover_opensta()
    if not tool["available"]:
        raise RuntimeError("Native OpenSTA unavailable")
    tcl = out / "timing.tcl"
    tcl.write_text(script(netlist, TOPS[args.candidate]))
    command = [tool["executable"], "-no_splash", "-no_init", "-exit", str(tcl)]
    started = time.monotonic()
    try:
        proc = subprocess.run(command, cwd=out, capture_output=True, text=True, timeout=180)
        output, code, timed_out = proc.stdout + proc.stderr, proc.returncode, False
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or b"").decode() + (exc.stderr or b"").decode()
        code, timed_out = None, True
    (out / "tool.log").write_text(output)
    data = {}
    data_path = out / "timing-data.txt"
    if data_path.is_file():
        for line in data_path.read_text().splitlines():
            key, value = line.split(maxsplit=1)
            data[key] = value
    status = "timeout" if timed_out else data.get("status", "tool_error") if code == 0 else "tool_error"
    electrical = {}
    for key in ("max_slew_violation_count", "max_capacitance_violation_count", "max_fanout_violation_count"):
        value = data.get(key)
        electrical[key] = int(value) if value is not None and value.isdigit() else None
    delay = float(data["critical_path_ns"]) if status == "measured" else None
    if status == "measured" and (not math.isfinite(delay) or delay <= 0 or
                                 data.get("sequential_cells") != "0" or
                                 data.get("input_ports") != "32" or data.get("output_ports") != "32" or
                                 any(value != 0 for value in electrical.values())):
        status, delay = "invalid_measurement", None
    receipt = {
        "schema_version": "monolith-opentitan-strict-combinational-nangate45-timing-v1",
        "candidate": args.candidate,
        "status": status,
        "netlist": ref(netlist),
        "source_to_mapped_proof": ref(base / "source-to-final-map-v1/result.json"),
        "synthesis": ref(base / "synthesis/result.json"),
        "shared_harness": ref(SHARED_HARNESS),
        "liberty": ref(shared.LIBERTY),
        "constraints": shared.CONSTRAINTS,
        "toolchain": tool,
        "command": command,
        "returncode": code,
        "timed_out": timed_out,
        "timing_data": data,
        "electrical_violations": electrical,
        "critical_path_ns": delay,
        "script": ref(tcl),
        "log": ref(out / "tool.log"),
        "sdc": ref(out / "constraints.sdc") if (out / "constraints.sdc").is_file() else None,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "interpretation": "Independent pre-layout combinational input-to-output delay with a 0.05 ns input transition, 5 fF output load, and Nangate45 5K wire-load model. A legal delay requires zero max slew, capacitance and fanout violations; no sequential clock, routed parasitics, power, or operation throughput is inferred.",
    }
    save(out / "result.json", receipt)
    print(json.dumps({"candidate": args.candidate, "status": status,
                      "electrical_violations": electrical, "critical_path_ns": delay}, sort_keys=True))
    if status != "measured":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
