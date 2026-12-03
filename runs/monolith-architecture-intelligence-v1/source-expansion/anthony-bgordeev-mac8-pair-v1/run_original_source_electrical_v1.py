#!/usr/bin/env python3
"""Repair the unedited Anthony MAC map, then prove and time the observed top."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import time


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
BASE = RUN / "original-source-closure-v1"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
sys.path.insert(0, str(ROOT))

from monolith.architecture_timing import run_sequential_timing  # noqa: E402
from monolith.nangate45_netlist_equivalence import prove_equivalent_async2sync  # noqa: E402
from run_source_pilot import ref, save  # noqa: E402


def cell_properties(name: str) -> tuple[float, float]:
    text = LIBERTY.read_text()
    start = text.index("cell (" + name + ") {")
    end = text.find("\n  cell (", start + 1)
    section = text[start:end if end >= 0 else None]
    area = re.search(r"\barea\s*:\s*([0-9.]+)", section)
    cap = re.search(r"\bmax_capacitance\s*:\s*([0-9.]+)", section)
    if not area or not cap:
        raise ValueError(f"Missing Nangate45 area or max capacitance for {name}")
    return float(area.group(1)), float(cap.group(1))


def main() -> None:
    original = BASE / "synthesis/mapped.v"
    observed = BASE / "observed-elaboration/observed-elaborated.v"
    timing_path = BASE / "timing-original/result.json"
    synthesis = json.loads((BASE / "synthesis/result.json").read_text())
    timing = json.loads(timing_path.read_text())
    elaboration = json.loads((BASE / "observed-elaboration/result.json").read_text())
    if synthesis["status"] != "complete" or elaboration["status"] != "complete":
        raise ValueError("Pinned original-source elaboration or synthesis did not complete")
    data = timing["reference"]["timing_data"]
    if (timing["measurement_status"] != "design_rule_violations"
            or data["max_capacitance_violation_count"] != 2
            or data["max_fanout_violation_count"] != 0
            or data["max_slew_violation_count"] != 0):
        raise ValueError("Unexpected original-map electrical failure")
    log_path = Path(timing["reference"]["log_path"])
    log = log_path.read_text()
    expected = {"_549_/ZN": ("NOR4_X1", "NOR4_X2"),
                "_593_/ZN": ("NOR3_X1", "NOR3_X2")}
    violations = re.findall(
        r"(?m)^(_\d+_/ZN)\s+([0-9.]+)\s+([0-9.]+)\s+(-?[0-9.]+) \(VIOLATED\)$", log)
    if {row[0] for row in violations} != set(expected) or len(violations) != 2:
        raise ValueError(f"Unexpected violating pins: {violations}")
    body = original.read_text()
    changes = []
    for pin, (old, new) in expected.items():
        instance = pin.split("/", 1)[0]
        match = next(row for row in violations if row[0] == pin)
        before_area, before_cap = cell_properties(old)
        after_area, after_cap = cell_properties(new)
        if abs(float(match[1]) - before_cap) > 1e-5 or float(match[2]) > after_cap:
            raise ValueError(f"Drive-strength repair does not cover {pin}")
        body, count = re.subn(r"\b" + old + r"\s+" + re.escape(instance) + r"\s*\(",
                              new + " " + instance + " (", body)
        if count != 1:
            raise ValueError(f"Expected exactly one mapped driver {instance} of type {old}")
        changes.append({"pin": pin, "old_cell": old, "new_cell": new,
                        "reported_capacitance_ff": float(match[2]),
                        "old_max_capacitance_ff": before_cap,
                        "new_max_capacitance_ff": after_cap,
                        "area_delta_library_units": after_area - before_area})
    out = BASE / "electrical-repair-v1"
    for path in (out, BASE / "mapped-repair-equivalence-v1",
                 BASE / "source-to-final-map-v1", BASE / "timing-repaired-v1"):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite an existing original-source result: {path}")
    out.mkdir()
    fixed = out / "mapped-electrically-repaired.v"
    fixed.write_text(body)
    repair = {"schema_version": "monolith-original-anthony-electrical-repair-v1",
              "status": "requires_proof_and_timing_recheck",
              "original_rtl": ref(RUN / "../../../monolith-v0.3/sources/audit-anthony/src/mac.sv"),
              "original_map": ref(original), "repaired_map": ref(fixed),
              "original_timing": ref(timing_path), "reported_log": ref(log_path),
              "changes": changes, "constraints_modified": False,
              "source_modified": False}
    save(out / "repair.json", repair)
    started = time.monotonic()
    mapped_proof = prove_equivalent_async2sync(
        original, fixed, LIBERTY, BASE / "mapped-repair-equivalence-v1",
        top="anthony_mac8_stream", seq_depth=4, timeout=180)
    source_proof = prove_equivalent_async2sync(
        observed, fixed, LIBERTY, BASE / "source-to-final-map-v1",
        top="anthony_mac8_stream", seq_depth=8, timeout=180,
        protocol="monolith-original-anthony-observed-source-to-final-map-v1")
    final_timing = run_sequential_timing(
        fixed, "anthony_mac8_stream", LIBERTY, BASE / "timing-repaired-v1",
        clock_port="clk", reset_port="reset_n", reset_inactive_value=1,
        clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
        output_delay_ns=0.2, output_min_delay_ns=0.0,
        input_slew_ns=0.05, clock_slew_ns=0.05, output_load_ff=5.0,
        setup_uncertainty_ns=0.1, hold_uncertainty_ns=0.02,
        wire_load_model="5K_hvratio_1_1", timeout=180)
    qualified = (mapped_proof["status"] == "pass" and source_proof["status"] == "pass"
                 and final_timing["measurement_status"] == "measured")
    result = {"schema_version": "monolith-original-anthony-electrical-result-v1",
              "status": "mapping_and_timing_pass" if qualified else "incomplete",
              "repair": ref(out / "repair.json"),
              "mapped_repair_equivalence": ref(BASE / "mapped-repair-equivalence-v1/result.json"),
              "source_to_final_map": ref(BASE / "source-to-final-map-v1/result.json"),
              "timing": ref(BASE / "timing-repaired-v1/result.json"),
              "area_library_units_after_repair":
                  synthesis["metrics"]["cell_area_library_units"]
                  + sum(row["area_delta_library_units"] for row in changes),
              "elapsed_seconds": time.monotonic() - started,
              "claim_limit": "Proof is bounded mapping fidelity for the exact observed wrapper top. The original source has an undriven but unconnected accum_valid_o; it is not part of this contract. Timing is prelayout and accepted only after unchanged OpenSTA electrical/setup/hold checks."}
    save(out / "result.json", result)
    print(json.dumps({"status": result["status"], "mapped_equivalence": mapped_proof["status"],
                      "source_to_final_map": source_proof["status"],
                      "timing": final_timing["measurement_status"],
                      "area_after_repair": result["area_library_units_after_repair"]},
                     sort_keys=True))
    if not qualified:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
