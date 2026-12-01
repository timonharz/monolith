"""Independent, explicitly constrained pre-layout combinational static timing.

OpenSTA and a real Liberty library are optional local tools. This is not routed
timing, workload execution latency, power analysis, or manufactured-chip data.
Sequential designs require clocks and constraints beyond this small protocol.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import subprocess

from .real_eda import REPOSITORY, _finish, _identifier, _job, _sha

TIMING_VERSION = "monolith-real-combinational-sta-v1"
TECHNOLOGY_ROOT = REPOSITORY / ".tools/real-1-technology"


def discover_opensta(executable: str | Path | None = None) -> dict:
    """Find the local build, an explicit executable, or an installed OpenSTA."""
    configured = executable or os.environ.get("MONOLITH_OPENSTA")
    if configured:
        path = Path(configured).expanduser().resolve()
    else:
        local = TECHNOLOGY_ROOT / "OpenSTA/build/sta"
        fallback = shutil.which("sta")
        path = local if local.is_file() else Path(fallback) if fallback else None
    version = None
    if path and path.is_file():
        try:
            completed = subprocess.run([str(path), "-version"], capture_output=True, text=True, timeout=15)
            if completed.returncode == 0:
                version = completed.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
    manifest = TECHNOLOGY_ROOT / "toolchain.json"
    local_manifest = path == TECHNOLOGY_ROOT / "OpenSTA/build/sta" and manifest.is_file()
    return {"available": bool(version), "executable": str(path) if path else None,
            "version": version, "binary_sha256": _sha(path) if version else None,
            "local_build_manifest": str(manifest) if local_manifest else None,
            "local_build_manifest_sha256": _sha(manifest) if local_manifest else None}


def default_liberty() -> Path | None:
    """The pinned Nangate45 generic research library, when locally installed."""
    path = TECHNOLOGY_ROOT / "nangate45/NangateOpenCellLibrary_typical.lib"
    return path if path.is_file() else None


def _tcl_quote(value: str | Path) -> str:
    value = str(value)
    if any(character in value for character in "\r\n\x00"):
        raise ValueError("Tcl arguments may not contain line breaks or NUL")
    return '"' + "".join("\\" + character if character in '\\"$[]' else character
                         for character in value) + '"'


def _script(netlist: Path, top: str, liberty: Path, input_slew_ns: float,
            output_load_ff: float, wire_load_model: str) -> str:
    # Unit scales come from OpenSTA's loaded library, not guessed Liberty units.
    # All ports share one virtual clock and zero external delay, so the largest
    # arrival time is the largest constrained input-to-output propagation delay.
    return f'''proc monolith_timing {{}} {{
    read_liberty {_tcl_quote(liberty)}
    read_verilog {_tcl_quote(netlist)}
    if {{![link_design -no_black_boxes {_tcl_quote(top)}]}} {{error "Netlist linking failed"}}
    set stream [open "timing-data.txt" w]
    set sequential_count [llength [all_registers -cells]]
    puts $stream "sequential_cells $sequential_count"
    if {{$sequential_count > 0}} {{
        puts $stream "status unsupported_sequential"
        close $stream
        return
    }}
    foreach instance [get_cells -hierarchical *] {{
        if {{[get_property $instance is_memory]}} {{
            puts $stream "status unsupported_memory"
            close $stream
            return
        }}
    }}
    set inputs [all_inputs]
    set outputs [all_outputs]
    puts $stream "input_ports [llength $inputs]"
    puts $stream "output_ports [llength $outputs]"
    if {{[llength $inputs] == 0 || [llength $outputs] == 0}} {{
        puts $stream "status no_data_ports"
        close $stream
        return
    }}
    set time_scale [sta::unit_scale "time"]
    set cap_scale [sta::unit_scale "capacitance"]
    puts $stream "library_time_unit_seconds $time_scale"
    puts $stream "library_capacitance_unit_farads $cap_scale"
    create_clock -name MONOLITH_VIRTUAL -period [expr {{1000e-9 / $time_scale}}]
    set_input_delay 0 -clock MONOLITH_VIRTUAL $inputs
    set_output_delay 0 -clock MONOLITH_VIRTUAL $outputs
    set_input_transition [expr {{{input_slew_ns!r} * 1e-9 / $time_scale}}] $inputs
    set_load [expr {{{output_load_ff!r} * 1e-15 / $cap_scale}}] $outputs
    set_wire_load_model -name {_tcl_quote(wire_load_model)}
    if {{![check_setup -verbose -no_input_delay -no_output_delay -unconstrained_endpoints -loops]}} {{
        error "Timing constraints or combinational-loop check failed"
    }}
    report_units
    report_checks -path_delay max -from $inputs -to $outputs -group_path_count 10 -digits 8
    set paths [find_timing_paths -path_delay max -from $inputs -to $outputs -group_path_count 1 -sort_by_slack]
    if {{[llength $paths] == 0}} {{
        puts $stream "status no_paths"
        close $stream
        return
    }}
    set points [get_property [lindex $paths 0] points]
    set arrival [get_property [lindex $points end] arrival]
    puts $stream "critical_path_ns [expr {{$arrival * $time_scale / 1e-9}}]"
    puts $stream "status measured"
    close $stream
}}
if {{[catch {{monolith_timing}} failure]}} {{
    puts stderr "MONOLITH_TIMING_ERROR: $failure"
    exit 2
}}
exit 0
'''


def run_static_timing(mapped_verilog: str | Path, top: str, liberty: str | Path,
                      run_dir: str | Path, *, input_slew_ns: float = 0.05,
                      output_load_ff: float = 5.0,
                      wire_load_model: str = "5K_hvratio_1_1", executable=None,
                      timeout: float = 120, resume: bool = True) -> dict:
    """Measure a mapped combinational netlist with identical explicit constraints.

    Only ``measurement_status == 'measured'`` supplies a critical path. Failed,
    sequential, memory and pathless cases remain missing measurements. The
    existing EDA journal refuses changed cached inputs and ambiguous interrupted
    attempts; this function never silently retries a tool invocation.
    """
    top = _identifier(top)
    for name, value in (("input_slew_ns", input_slew_ns), ("output_load_ff", output_load_ff), ("timeout", timeout)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive number")
    if not wire_load_model:
        raise ValueError("An explicit wire-load model is required")
    _tcl_quote(wire_load_model)
    netlist, liberty_path = Path(mapped_verilog).resolve(), Path(liberty).resolve()
    for path in (netlist, liberty_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    tool = discover_opensta(executable)
    if not tool["available"]:
        raise RuntimeError("OpenSTA is unavailable; install the documented local toolchain or set MONOLITH_OPENSTA")
    constraints = {"input_slew_ns": float(input_slew_ns), "output_load_ff": float(output_load_ff),
                   "wire_load_model": wire_load_model, "virtual_clock_period_ns": 1000.0,
                   "input_delay_ns": 0.0, "output_delay_ns": 0.0,
                   "path_class": "combinational input-to-output", "extracted_parasitics": False}
    specification = {"kind": "static_timing", "protocol": TIMING_VERSION, "toolchain": tool, "top": top,
                     "mapped_verilog": str(netlist), "mapped_verilog_sha256": _sha(netlist),
                     "liberty": str(liberty_path), "liberty_sha256": _sha(liberty_path),
                     "constraints": constraints}
    directory = Path(run_dir).resolve()
    script = _script(netlist, top, liberty_path, float(input_slew_ns), float(output_load_ff), wire_load_model)
    command = [tool["executable"], "-no_splash", "-no_init", "-exit", str(directory / "timing.tcl")]
    result = _job(directory, specification, [command], "", ["timing-data.txt"], timeout, resume,
                  filelists={"timing.tcl": script})
    data = {}
    if result["status"] == "complete":
        for line in (directory / "timing-data.txt").read_text().splitlines():
            key, value = line.split(maxsplit=1)
            data[key] = value
    measurement_status = data.get("status", "failed")
    delay = None
    if measurement_status == "measured":
        try:
            delay = float(data["critical_path_ns"])
            if not math.isfinite(delay) or delay < 0:
                raise ValueError("invalid propagation delay")
        except (KeyError, ValueError):
            delay, measurement_status = None, "failed"
    return _finish(result, measurement_status=measurement_status,
                   metrics={"critical_path_ns": delay, "power_watts": None, "workload_latency_cycles": None},
                   constraints=constraints, timing_data=data,
                   interpretation="Independent OpenSTA pre-layout combinational propagation estimate with Liberty and statistical wireload; not routed timing, workload latency, power, or silicon measurement.")
