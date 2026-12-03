#!/usr/bin/env python3
"""Measure combinational delay only after Nangate45 electrical closure."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
sys.path.insert(0, str(ROOT))

from monolith.real_timing import _tcl_quote, discover_opensta  # noqa: E402
from run_source_proof import check_sources, ref, save  # noqa: E402


CONSTRAINTS = {"input_slew_ns": 0.05, "output_load_ff": 5.0,
               "input_delay_ns": 0.0, "output_delay_ns": 0.0,
               "virtual_clock_period_ns": 1000.0,
               "wire_load_model": "5K_hvratio_1_1",
               "path_class": "combinational input-to-output",
               "extracted_parasitics": False,
               "electrical_checks": ["max_slew", "max_capacitance", "max_fanout"]}


def script(netlist: Path) -> str:
    return f'''proc qualify_combinational {{}} {{
    read_liberty {_tcl_quote(LIBERTY)}
    read_verilog {_tcl_quote(netlist)}
    if {{![link_design -no_black_boxes aes_sbox]}} {{error "Netlist linking failed"}}
    set stream [open "timing-data.txt" w]
    fconfigure $stream -buffering line
    set seq_count [llength [all_registers -cells]]
    puts $stream "sequential_cells $seq_count"
    if {{$seq_count != 0}} {{puts $stream "status unsupported_sequential"; close $stream; return}}
    foreach instance [get_cells -hierarchical *] {{
        if {{[get_property $instance is_memory] || [get_property $instance is_clock_gate]}} {{
            puts $stream "status unsupported_memory_or_clock_gate"; close $stream; return
        }}
    }}
    set inputs [all_inputs]
    set outputs [all_outputs]
    puts $stream "input_ports [llength $inputs]"
    puts $stream "output_ports [llength $outputs]"
    if {{[llength $inputs] != 32 || [llength $outputs] != 32}} {{
        puts $stream "status wrong_interface"; close $stream; return
    }}
    set time_scale [sta::unit_scale "time"]
    set cap_scale [sta::unit_scale "capacitance"]
    puts $stream "library_time_unit_seconds $time_scale"
    puts $stream "library_capacitance_unit_farads $cap_scale"
    create_clock -name MONOLITH_VIRTUAL -period [expr {{1000e-9 / $time_scale}}]
    set_input_delay 0 -clock MONOLITH_VIRTUAL $inputs
    set_output_delay 0 -clock MONOLITH_VIRTUAL $outputs
    set_input_transition [expr {{0.05e-9 / $time_scale}}] $inputs
    set_load [expr {{5e-15 / $cap_scale}}] $outputs
    set_wire_load_model -name "5K_hvratio_1_1"
    if {{![check_setup -verbose -no_input_delay -no_output_delay -unconstrained_endpoints -loops]}} {{
        puts $stream "status invalid_constraints_or_loops"; close $stream; return
    }}
    write_sdc constraints.sdc
    report_units
    set slew_violations [sta::max_slew_violation_count]
    set cap_violations [sta::max_capacitance_violation_count]
    set fanout_violations [sta::max_fanout_violation_count]
    puts $stream "max_slew_violation_count $slew_violations"
    puts $stream "max_capacitance_violation_count $cap_violations"
    puts $stream "max_fanout_violation_count $fanout_violations"
    report_check_types -max_slew -max_capacitance -max_fanout -violators -digits 8
    if {{$slew_violations > 0 || $cap_violations > 0 || $fanout_violations > 0}} {{
        puts $stream "status design_rule_violations"; close $stream; return
    }}
    report_checks -path_delay max -from $inputs -to $outputs -group_path_count 10 -digits 8
    set paths [find_timing_paths -path_delay max -from $inputs -to $outputs -group_path_count 1 -sort_by_slack]
    if {{[llength $paths] != 1}} {{puts $stream "status no_unique_worst_path"; close $stream; return}}
    set path [lindex $paths 0]
    set points [get_property $path points]
    set arrival [get_property [lindex $points end] arrival]
    puts $stream "critical_path_ns [expr {{$arrival * $time_scale / 1e-9}}]"
    puts $stream "startpoint [get_full_name [get_property $path startpoint]]"
    puts $stream "endpoint [get_full_name [get_property $path endpoint]]"
    puts $stream "status measured"
    close $stream
}}
if {{[catch {{qualify_combinational}} failure]}} {{
    puts stderr "MONOLITH_STRICT_COMBINATIONAL_TIMING_ERROR: $failure"
    exit 2
}}
exit 0
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=("rom", "cmt"))
    parser.add_argument("--netlist", type=Path)
    parser.add_argument("--tag", default="original")
    args = parser.parse_args()
    check_sources()
    base = RUN / "candidates" / args.candidate
    synthesis = json.loads((base / "synthesis/result.json").read_text())
    if synthesis["status"] != "complete":
        raise ValueError("Pinned synthesis did not complete")
    original = base / "synthesis/mapped.v"
    netlist = (args.netlist or original).resolve()
    if not netlist.is_file():
        raise FileNotFoundError(netlist)
    if args.tag == "original" and netlist != original.resolve():
        raise ValueError("Original tag requires the exact synthesized map")
    if args.tag == "original":
        proof = json.loads((base / "source-to-final-map-v1/result.json").read_text())
        if proof["status"] != "pass" or proof["mapped_netlist"]["sha256"] != ref(netlist)["sha256"]:
            raise ValueError("Pinned exact source-to-map proof missing")
    out = base / f"strict-timing-{args.tag}-v1"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite strict timing: {out}")
    out.mkdir()
    tool = discover_opensta()
    if not tool["available"]:
        raise RuntimeError("Native OpenSTA unavailable")
    tcl = out / "timing.tcl"
    tcl.write_text(script(netlist))
    command = [tool["executable"], "-no_splash", "-no_init", "-exit", str(tcl)]
    started = time.monotonic()
    try:
        proc = subprocess.run(command, cwd=out, capture_output=True, text=True, timeout=180)
        output, code, timed_out = proc.stdout + proc.stderr, proc.returncode, False
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        output, code, timed_out = stdout + stderr, None, True
    (out / "tool.log").write_text(output)
    data = {}
    path = out / "timing-data.txt"
    if path.is_file():
        for line in path.read_text().splitlines():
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
    receipt = {"schema_version": "monolith-strict-combinational-nangate45-timing-v1",
               "candidate": args.candidate, "status": status, "measurement_status": status,
               "netlist": ref(netlist), "synthesis": ref(base / "synthesis/result.json"),
               "liberty": ref(LIBERTY), "constraints": CONSTRAINTS,
               "toolchain": tool, "command": command, "returncode": code,
               "timed_out": timed_out, "timing_data": data, "electrical_violations": electrical,
               "critical_path_ns": delay, "script": ref(tcl), "log": ref(out / "tool.log"),
               "sdc": ref(out / "constraints.sdc") if (out / "constraints.sdc").is_file() else None,
               "elapsed_seconds": round(time.monotonic() - started, 3),
               "interpretation": "Independent pre-layout combinational input-to-output delay with a 0.05 ns input transition, 5 fF output load, and Nangate45 5K wire-load model. A legal delay requires zero max slew, capacitance and fanout violations; no sequential clock, routed parasitics, power, or operation throughput is inferred."}
    save(out / "result.json", receipt)
    print(json.dumps({"candidate": args.candidate, "status": status,
                      "electrical_violations": electrical, "critical_path_ns": delay}, sort_keys=True))
    if status != "measured":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
