"""Single-clock sequential accelerator timing using independent native OpenSTA.

The protocol estimates pre-layout timing in an explicitly named Liberty/wireload
model. It does not claim routed timing, silicon frequency, power, or energy.
Historical Real-1 combinational timing and results are intentionally untouched.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
from functools import lru_cache

from .real_eda import _digest, _finish, _identifier, _job, _sha
from .real_timing import _tcl_quote, discover_opensta

TIMING_VERSION = "monolith-v0.3-sequential-sta-v3"
PERIOD_QUANTUM_NS = 0.001
SLACK_TOLERANCE_NS = 0.000001


def _finite(name, value, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or (positive and value == 0)):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return float(value)


@lru_cache(maxsize=8)
def _async_inactive_table(liberty_path, liberty_sha256):
    """Read simple async-control polarity from actual Liberty FF definitions.

    Complex expressions, FF banks and ambiguous definitions are deliberately
    unsupported. A pin name alone is never used to guess its active polarity.
    """
    source = Path(liberty_path).read_text()
    quoted = r'"(?:\\.|[^"\\])*"'
    source = re.sub(quoted + r'|/\*.*?\*/|//[^\n]*',
                    lambda match: match.group() if match.group().startswith('"') else " ",
                    source, flags=re.S)
    cells = list(re.finditer(r'\bcell\s*\(\s*"?([A-Za-z_][A-Za-z0-9_]*)"?\s*\)\s*\{', source))
    result = {}
    for index, cell in enumerate(cells):
        body = source[cell.end():cells[index + 1].start() if index + 1 < len(cells) else len(source)]
        flipflops = re.findall(r'\bff\s*\([^)]*\)\s*\{([^}]*)\}', body)
        if len(flipflops) != 1:
            continue
        expressions = re.findall(r'\b(?:clear|preset)\s*:\s*"([^\"]+)"\s*;', flipflops[0])
        simple_expressions = [re.fullmatch(r'\s*(!?)\s*([A-Za-z_][A-Za-z0-9_]*)\s*', expression)
                              for expression in expressions]
        if any(simple is None for simple in simple_expressions):
            continue
        for simple in simple_expressions:
            key = cell.group(1) + "/" + simple.group(2)
            value = 1 if simple.group(1) else 0
            if key in result and result[key] != value:
                result[key] = -1  # Conflicting clear/preset never qualifies.
            else:
                result[key] = value
    return result


def _script(netlist, top, liberty, constraints):
    values = "\n".join(f"set {key} {value!r}" for key, value in constraints.items()
                       if isinstance(value, float))
    inactive = _async_inactive_table(str(liberty), _sha(liberty))
    async_table = " ".join(f"{_tcl_quote(name)} {value}" for name, value in sorted(inactive.items()))
    reset_case = ""
    if constraints["reset_port"] is not None:
        reset_case = f'''set reset_ports [get_ports -quiet {_tcl_quote(constraints['reset_port'])}]
    if {{[llength $reset_ports] != 1 || [get_property [lindex $reset_ports 0] direction] != "input"}} {{
        monolith_status $stream unsupported_reset_port; return
    }}
    set_case_analysis {constraints['reset_inactive_value']} $reset_ports
    puts $stream "reset_case_applied 1"
'''
    # get_property times are in library user units; direct SWIG timing values
    # (e.g. find_clk_min_period) are SI seconds. Keep their conversions separate.
    return f'''proc monolith_status {{stream status}} {{
    puts $stream "status $status"
    close $stream
}}
proc monolith_phase {{stream label started}} {{
    set elapsed [expr {{([clock milliseconds] - $started) / 1000.0}}]
    puts $stream "phase_${{label}}_elapsed_seconds $elapsed"
    flush $stream
    puts "MONOLITH_TIMING_PHASE $label elapsed_seconds $elapsed"
    flush stdout
}}
proc monolith_path {{stream label from to time_scale started}} {{
    monolith_phase $stream ${{label}}_start $started
    if {{[llength $from] == 0 || [llength $to] == 0}} {{
        puts $stream "${{label}}_path_count 0"
        monolith_phase $stream ${{label}}_done $started
        return
    }}
    set paths [find_timing_paths -path_delay max -from $from -to $to -group_path_count 1 -sort_by_slack]
    puts $stream "${{label}}_path_count [llength $paths]"
    if {{[llength $paths] > 0}} {{
        set path [lindex $paths 0]
        set points [get_property $path points]
        set arrival [get_property [lindex $points end] arrival]
        set launch [get_property [lindex $points 0] arrival]
        puts $stream "${{label}}_setup_slack_ns [expr {{[get_property $path slack] * $time_scale / 1e-9}}]"
        puts $stream "${{label}}_data_delay_ns [expr {{($arrival - $launch) * $time_scale / 1e-9}}]"
        puts $stream "${{label}}_startpoint [get_full_name [get_property $path startpoint]]"
        puts $stream "${{label}}_endpoint [get_full_name [get_property $path endpoint]]"
    }}
    monolith_phase $stream ${{label}}_done $started
}}
proc monolith_timing {{}} {{
    set started [clock milliseconds]
    {values}
    read_liberty {_tcl_quote(liberty)}
    read_verilog {_tcl_quote(netlist)}
    if {{![link_design -no_black_boxes {_tcl_quote(top)}]}} {{error "Netlist linking failed"}}
    set stream [open "timing-data.txt" w]
    fconfigure $stream -buffering line
    monolith_phase $stream linked $started
    set registers [all_registers -cells -edge_triggered]
    puts $stream "register_count [llength $registers]"
    if {{[llength [all_registers -cells -level_sensitive]] > 0}} {{
        monolith_status $stream unsupported_latches; return
    }}
    set async_pins [all_registers -async_pins]
    puts $stream "async_control_pin_count [llength $async_pins]"
    foreach instance [get_cells -hierarchical *] {{
        if {{[get_property $instance is_memory] || [get_property $instance is_clock_gate]}} {{
            monolith_status $stream unsupported_memory_or_clock_gating; return
        }}
    }}
    if {{[llength $registers] == 0}} {{monolith_status $stream no_registers; return}}
    set clock_ports [get_ports -quiet {_tcl_quote(constraints['clock_port'])}]
    if {{[llength $clock_ports] != 1 || [get_property [lindex $clock_ports 0] direction] != "input"}} {{
        monolith_status $stream unsupported_clock_port; return
    }}
    set time_scale [sta::unit_scale "time"]
    set cap_scale [sta::unit_scale "capacitance"]
    puts $stream "library_time_unit_seconds $time_scale"
    puts $stream "library_capacitance_unit_farads $cap_scale"
    set period [expr {{$clock_period_ns * 1e-9 / $time_scale}}]
    create_clock -name MONOLITH_CLOCK -period $period -waveform [list 0 [expr {{$period / 2}}]] $clock_ports
    set clock [get_clocks MONOLITH_CLOCK]
    {reset_case}
    array set inactive_async {{ {async_table} }}
    foreach pin $async_pins {{
        set key "[get_property [$pin instance] ref_name]/[get_property $pin lib_pin_name]"
        if {{![info exists inactive_async($key)]
                || [sta::pin_sim_logic_value $pin] ne "$inactive_async($key)"}} {{
            monolith_status $stream unsupported_active_or_unknown_async_control; return
        }}
        puts "MONOLITH_RESET_INACTIVE [get_full_name $pin] [sta::pin_sim_logic_value $pin]"
    }}
    set_clock_transition [expr {{$clock_slew_ns * 1e-9 / $time_scale}}] $clock
    set_clock_uncertainty -setup [expr {{$setup_uncertainty_ns * 1e-9 / $time_scale}}] $clock
    set_clock_uncertainty -hold [expr {{$hold_uncertainty_ns * 1e-9 / $time_scale}}] $clock
    # All FF clock pins must directly share the top clock net. Top port pins
    # connect through a Term; querying their outer Pin.net returns NULL.
    set clock_net [[[sta::get_port_pin [lindex $clock_ports 0]] term] net]
    set clock_pins [all_registers -clock_pins]
    puts $stream "clock_pin_count [llength $clock_pins]"
    foreach pin $clock_pins {{
        if {{[$pin net] != $clock_net || [llength [get_property $pin clocks]] != 1}} {{
            monolith_status $stream unsupported_derived_or_missing_clock; return
        }}
    }}
    if {{[llength [all_registers -cells -rise_clock MONOLITH_CLOCK]] != [llength $registers]
            || [llength [all_registers -cells -fall_clock MONOLITH_CLOCK]] != 0}} {{
        monolith_status $stream unsupported_clock_edge; return
    }}
    monolith_phase $stream clock_validated $started
    set inputs [all_inputs -no_clocks]
    set outputs [all_outputs]
    if {{[llength $inputs] == 0 || [llength $outputs] == 0}} {{
        monolith_status $stream no_data_ports; return
    }}
    set_input_delay -clock MONOLITH_CLOCK -max [expr {{$input_delay_ns * 1e-9 / $time_scale}}] $inputs
    set_input_delay -clock MONOLITH_CLOCK -min [expr {{$input_min_delay_ns * 1e-9 / $time_scale}}] $inputs
    set_output_delay -clock MONOLITH_CLOCK -max [expr {{$output_delay_ns * 1e-9 / $time_scale}}] $outputs
    set_output_delay -clock MONOLITH_CLOCK -min [expr {{$output_min_delay_ns * 1e-9 / $time_scale}}] $outputs
    set_input_transition [expr {{$input_slew_ns * 1e-9 / $time_scale}}] $inputs
    set_load [expr {{$output_load_ff * 1e-15 / $cap_scale}}] $outputs
    set_wire_load_model -name {_tcl_quote(constraints['wire_load_model'])}
    if {{![check_setup -verbose]}} {{
        monolith_status $stream unsupported_unconstrained_or_invalid_paths; return
    }}
    monolith_phase $stream constraints_checked $started
    write_sdc constraints.sdc
    report_units
    monolith_phase $stream electrical_checks_start $started
    set slew_violations [sta::max_slew_violation_count]
    set capacitance_violations [sta::max_capacitance_violation_count]
    set fanout_violations [sta::max_fanout_violation_count]
    puts $stream "max_slew_violation_count $slew_violations"
    puts $stream "max_capacitance_violation_count $capacitance_violations"
    puts $stream "max_fanout_violation_count $fanout_violations"
    report_check_types -max_slew -max_capacitance -max_fanout -violators -digits 8
    monolith_phase $stream electrical_checks_done $started
    if {{$slew_violations > 0 || $capacitance_violations > 0 || $fanout_violations > 0}} {{
        # Any real electrical violation already prohibits an operating period.
        # Do not spend further native searches on diagnostics for a rejected
        # design. Nothing is inferred for the checks that were not computed.
        puts $stream "diagnostics_status not_computed_electrical_rejection"
        puts $stream "clock_checks_status not_computed_electrical_rejection"
        foreach key {{worst_setup_slack_ns worst_hold_slack_ns
                critical_setup_path_data_delay_ns opensta_min_period_ns}} {{
            puts $stream "$key not_computed"
        }}
        foreach label {{register_to_register input_to_register register_to_output input_to_output}} {{
            foreach suffix {{path_count setup_slack_ns data_delay_ns startpoint endpoint}} {{
                puts $stream "${{label}}_${{suffix}} not_computed"
            }}
        }}
        monolith_phase $stream rejected_electrical $started
        monolith_status $stream design_rule_violations; return
    }}
    monolith_phase $stream setup_hold_report_start $started
    report_checks -path_delay min_max -group_path_count 4 -digits 8
    monolith_phase $stream setup_hold_report_done $started
    monolith_phase $stream minimum_period_start $started
    set opensta_min_period [sta::find_clk_min_period [lindex $clock 0] 1]
    puts "MONOLITH_SETUP_ONLY_MIN_PERIOD_NS [expr {{$opensta_min_period * 1e9}}]"
    monolith_phase $stream minimum_period_done $started
    report_check_types -min_pulse_width -min_period -violators -digits 8 > clock-checks.txt
    puts $stream "clock_checks_status computed"
    monolith_phase $stream setup_metric_start $started
    set setup_paths [find_timing_paths -path_delay max -group_path_count 1 -sort_by_slack]
    if {{[llength $setup_paths] == 0}} {{
        monolith_status $stream no_timing_paths; return
    }}
    set worst [lindex $setup_paths 0]
    set points [get_property $worst points]
    puts $stream "worst_setup_slack_ns [expr {{[get_property $worst slack] * $time_scale / 1e-9}}]"
    puts $stream "critical_setup_path_data_delay_ns [expr {{([get_property [lindex $points end] arrival] - [get_property [lindex $points 0] arrival]) * $time_scale / 1e-9}}]"
    monolith_phase $stream setup_metric_done $started
    # A new find_timing_paths call invalidates previously returned PathEnds.
    # Read every setup property before making the independent hold query.
    monolith_phase $stream hold_metric_start $started
    set hold_paths [find_timing_paths -path_delay min -group_path_count 1 -sort_by_slack]
    if {{[llength $hold_paths] == 0}} {{monolith_status $stream no_timing_paths; return}}
    puts $stream "worst_hold_slack_ns [expr {{[get_property [lindex $hold_paths 0] slack] * $time_scale / 1e-9}}]"
    puts $stream "opensta_min_period_ns [expr {{$opensta_min_period * 1e9}}]"
    monolith_phase $stream hold_metric_done $started
    set data_pins [all_registers -data_pins]
    monolith_path $stream register_to_register $clock_pins $data_pins $time_scale $started
    monolith_path $stream input_to_register $inputs $data_pins $time_scale $started
    monolith_path $stream register_to_output $clock_pins $outputs $time_scale $started
    monolith_path $stream input_to_output $inputs $outputs $time_scale $started
    puts $stream "diagnostics_status computed"
    monolith_phase $stream characterized $started
    monolith_status $stream characterized
}}
if {{[catch {{monolith_timing}} failure]}} {{
    puts stderr "MONOLITH_SEQUENTIAL_TIMING_ERROR: $failure"
    exit 2
}}
exit 0
'''


def _characterize(netlist, top, liberty, directory, constraints, tool, timeout, resume):
    spec = {"kind": "sequential_static_timing", "protocol": TIMING_VERSION, "top": top,
            "toolchain": tool, "mapped_verilog": str(netlist), "mapped_verilog_sha256": _sha(netlist),
            "liberty": str(liberty), "liberty_sha256": _sha(liberty), "constraints": constraints}
    result = _job(directory, spec, [[tool["executable"], "-no_splash", "-no_init", "-exit",
                                   str(directory / "timing.tcl")]], "", ["timing-data.txt"], timeout, resume,
                  filelists={"timing.tcl": _script(netlist, top, liberty, constraints)})
    data = {}
    if result["status"] == "complete":
        for line in (directory / "timing-data.txt").read_text().splitlines():
            key, value = line.split(maxsplit=1)
            try:
                data[key] = float(value)
            except ValueError:
                data[key] = value
    # These extra artifacts exist only after constraints have passed validation.
    for name in ("constraints.sdc", "clock-checks.txt"):
        if (directory / name).is_file():
            result["output_sha256"][name] = _sha(directory / name)
    clock_checks = directory / "clock-checks.txt"
    data["clock_check_violations"] = "VIOLATED" in clock_checks.read_text() if clock_checks.is_file() else None
    return _finish(result, timing_data=data)


def run_sequential_timing(mapped_verilog, top, liberty, run_dir, *, clock_port="clk",
                          reset_port="rst", reset_inactive_value=0,
                          clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
                          output_delay_ns=0.2, output_min_delay_ns=0.0, input_slew_ns=0.05,
                          clock_slew_ns=0.05, output_load_ff=5.0, setup_uncertainty_ns=0.1,
                          hold_uncertainty_ns=0.02, wire_load_model="5K_hvratio_1_1",
                          executable=None, timeout=120, resume=True):
    """Characterize at a common period, then independently recheck a derived one.

    Only ``measurement_status == 'measured'`` permits use of operating period.
    A conclusive electrical violation returns early with uncomputed timing
    diagnostics explicitly marked; all numeric period/frequency values stay null.
    A setup-only estimate can be retained for hold or clock-check failures,
    but never qualifies as an operating period. No multicycle paths, arbitrary false paths or hidden repairs
    are applied. Reset is explicitly held inactive for operational characterization;
    its transition/recovery behavior is outside this timing claim. Each phase
    is a separately cached, counted native tool invocation.
    """
    top, clock_port = _identifier(top), _identifier(clock_port)
    if reset_port is not None:
        reset_port = _identifier(reset_port)
        if reset_port == clock_port:
            raise ValueError("Reset and clock ports must be distinct")
    if isinstance(reset_inactive_value, bool) or not isinstance(reset_inactive_value, int) or reset_inactive_value not in (0, 1):
        raise ValueError("reset_inactive_value must be integer zero or one")
    constraints = {"clock_port": clock_port, "wire_load_model": wire_load_model,
                   "clock_model": "single direct ideal rising-edge clock, 50% duty cycle",
                   "reset_port": reset_port, "reset_inactive_value": reset_inactive_value,
                   "reset_model": "steady-state reset deasserted by case analysis; every async control verified inactive from Liberty and propagated constant; no reset-transition/recovery timing claim" if reset_port else "no reset case analysis; async controls must already be tied inactive",
                   "path_classes": ["register_to_register", "input_to_register", "register_to_output", "input_to_output"],
                   "extracted_parasitics": False, "physical_clock_tree": False}
    numbers = {"clock_period_ns": clock_period_ns, "input_delay_ns": input_delay_ns,
               "input_min_delay_ns": input_min_delay_ns, "output_delay_ns": output_delay_ns,
               "output_min_delay_ns": output_min_delay_ns, "input_slew_ns": input_slew_ns,
               "clock_slew_ns": clock_slew_ns, "output_load_ff": output_load_ff,
               "setup_uncertainty_ns": setup_uncertainty_ns, "hold_uncertainty_ns": hold_uncertainty_ns}
    for name, value in numbers.items():
        constraints[name] = _finite(name, value, positive=name in ("clock_period_ns", "input_slew_ns", "clock_slew_ns", "output_load_ff"))
    timeout = _finite("timeout", timeout, positive=True)
    if input_min_delay_ns > input_delay_ns or output_min_delay_ns > output_delay_ns:
        raise ValueError("Minimum external delay must not exceed maximum external delay")
    if not wire_load_model:
        raise ValueError("An explicit library wire-load model is required")
    _tcl_quote(wire_load_model)
    netlist, library, directory = Path(mapped_verilog).resolve(), Path(liberty).resolve(), Path(run_dir).resolve()
    for path in (netlist, library):
        if not path.is_file():
            raise FileNotFoundError(path)
    tool = discover_opensta(executable)
    if not tool["available"]:
        raise RuntimeError("Native OpenSTA is required; see docs/real-1-timing.md")
    reference = _characterize(netlist, top, library, directory / "reference", constraints, tool, timeout, resume)
    data, verification = reference["timing_data"], None
    status = data.get("status", "failed")
    metrics = {"estimated_min_period_ns": None, "operating_period_ns": None,
               "estimated_frequency_hz": None, "critical_setup_path_data_delay_ns": None,
               "reference_setup_slack_ns": None, "reference_hold_slack_ns": None,
               "verified_setup_slack_ns": None, "verified_hold_slack_ns": None,
               "power_watts": None, "energy_joules": None}
    if status == "characterized":
        try:
            setup, hold = float(data["worst_setup_slack_ns"]), float(data["worst_hold_slack_ns"])
            required = constraints["clock_period_ns"] - setup
            internal_delay = float(data["critical_setup_path_data_delay_ns"])
            if not all(math.isfinite(number) for number in (setup, hold, required, internal_delay)) or required <= 0:
                raise ValueError("Invalid timing values")
            metrics.update(estimated_min_period_ns=required, critical_setup_path_data_delay_ns=internal_delay,
                           reference_setup_slack_ns=setup, reference_hold_slack_ns=hold)
            # For this restricted single-edge protocol OpenSTA's own minimum
            # period calculation must agree with the affine slack calculation.
            if abs(float(data["opensta_min_period_ns"]) - required) > 0.0001:
                status = "unsupported_period_calculation"
        except (KeyError, TypeError, ValueError):
            status = "failed"
    if status == "characterized":
        period = math.ceil((required + PERIOD_QUANTUM_NS) / PERIOD_QUANTUM_NS) * PERIOD_QUANTUM_NS
        # Cache/identity errors must propagate, never become a numeric parse
        # failure that silently hides a changed or corrupted previous job.
        verification = _characterize(netlist, top, library, directory / "verification",
                                     {**constraints, "clock_period_ns": period}, tool, timeout, resume)
        verified = verification["timing_data"]
        status = verified.get("status", "failed")
        if status == "characterized":
            try:
                vsetup, vhold = float(verified["worst_setup_slack_ns"]), float(verified["worst_hold_slack_ns"])
                metrics.update(verified_setup_slack_ns=vsetup, verified_hold_slack_ns=vhold)
                violations = any(float(verified[name]) > 0 for name in
                                 ("max_slew_violation_count", "max_capacitance_violation_count", "max_fanout_violation_count"))
                if not math.isfinite(vsetup) or not math.isfinite(vhold):
                    status = "failed"
                elif vsetup < -SLACK_TOLERANCE_NS or vhold < -SLACK_TOLERANCE_NS:
                    status = "timing_violations"
                elif violations or verified["clock_check_violations"]:
                    status = "design_rule_violations"
                else:
                    status = "measured"
                    metrics.update(operating_period_ns=period, estimated_frequency_hz=1e9 / period)
            except (KeyError, TypeError, ValueError):
                status = "failed"
    phases = [reference] + ([verification] if verification else [])
    if status == "design_rule_violations":
        metrics.update(estimated_min_period_ns=None, operating_period_ns=None, estimated_frequency_hz=None)
    result = {"protocol": TIMING_VERSION, "input_digest": _digest([phase["input_digest"] for phase in phases]),
              "run_dir": str(directory), "status": "complete" if all(phase["status"] == "complete" for phase in phases) else "failed",
              "reused": all(phase["reused"] for phase in phases),
              "tool_invocations": sum(phase["tool_invocations"] for phase in phases),
              "new_tool_invocations": sum(phase["new_tool_invocations"] for phase in phases),
              "elapsed_seconds": sum(phase["elapsed_seconds"] for phase in phases),
              "output_sha256": {}, "log_path": reference["log_path"]}
    return _finish(result, measurement_status=status, metrics=metrics, constraints=constraints,
                   constraints_digest=_digest(constraints), reference=reference, verification=verification,
                   interpretation="Independent pre-layout single-clock timing estimate in a generic research library; not routed timing, physical silicon frequency, power, or energy.",
                   period_derivation="common reference period minus worst setup slack, including setup/clk-to-Q/I/O/uncertainty; upward 1ps rounding plus 1ps margin, independently rechecked; no period derived for conclusive electrical rejection")


def combine_execution_metrics(timing, observed_latency_cycles, observed_initiation_interval_cycles=None):
    """Combine observed simulation cycles with closed characterized timing only.

    Callers must supply actual transaction-level simulation observations. The
    accelerator's claimed schedule is not an observed cycle measurement.
    """
    observations = {"observed_latency_cycles": observed_latency_cycles,
                    "observed_initiation_interval_cycles": observed_initiation_interval_cycles}
    for key, value in observations.items():
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
            raise ValueError(f"{key} must be a positive observed integer cycle count")
    result = {**observations, "estimated_execution_time_ns": None,
              "estimated_matrices_per_second": None, "timing_usable": False,
              "basis": "Observed transaction cycles multiplied by independently characterized pre-layout period; not silicon throughput"}
    period = timing.get("metrics", {}).get("operating_period_ns")
    if timing.get("measurement_status") == "measured" and isinstance(period, (int, float)) and math.isfinite(period) and period > 0:
        result["timing_usable"] = True
        if observed_latency_cycles is not None:
            result["estimated_execution_time_ns"] = observed_latency_cycles * period
        if observed_initiation_interval_cycles is not None:
            result["estimated_matrices_per_second"] = 1e9 / (observed_initiation_interval_cycles * period)
    return result
