#!/usr/bin/env python3
"""Repair measured Nangate45 capacitance/hold failures and requalify maps."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from monolith.architecture_timing import run_sequential_timing  # noqa: E402
from monolith.nangate45_netlist_equivalence import prove_equivalent_async2sync  # noqa: E402
from run_source_pilot import DESIGNS, RUN, ref, save  # noqa: E402
from run_hardware import LIBERTY  # noqa: E402


def repair_anthony(original: Path, timing: dict) -> tuple[str, dict]:
    data = timing["reference"]["timing_data"]
    if timing["measurement_status"] != "design_rule_violations" or data["max_capacitance_violation_count"] != 2:
        raise ValueError("Expected exactly two original max-capacitance violations")
    if data["max_fanout_violation_count"] != 0 or data["max_slew_violation_count"] != 0:
        raise ValueError("Unrelated electrical violation")
    log = Path(timing["reference"]["log_path"]).read_text()
    matches = re.findall(r"(?m)^(_\d+_/ZN)\s+10\.47130013\s+([0-9.]+)\s+-([0-9.]+) \(VIOLATED\)$", log)
    if len(matches) != 2 or {name for name, _, _ in matches} != {"_401_/ZN", "_441_/ZN"}:
        raise ValueError(f"Unexpected violating cells: {matches}")
    liberty = LIBERTY.read_text()
    x2 = liberty.split("cell (NOR4_X2) {", 1)[1].split("cell (NOR4_X4) {", 1)[0]
    cap = float(re.search(r"max_capacitance\s*:\s*([0-9.]+)", x2).group(1))
    if cap < max(float(load) for _, load, _ in matches):
        raise ValueError("NOR4_X2 cannot carry the reported loads")
    body = original.read_text()
    for cell in ("_401_", "_441_"):
        pattern = rf"\bNOR4_X1\s+{cell}\s*\("
        body, count = re.subn(pattern, f"NOR4_X2 {cell} (", body)
        if count != 1:
            raise ValueError(f"Expected exactly one {cell} NOR4_X1")
    return body, {"new_cells": ["NOR4_X2", "NOR4_X2"], "replaced_cells": ["NOR4_X1", "NOR4_X1"],
                  "reported_violations": matches, "replacement_max_capacitance_ff": cap}


def repair_bgordeev(original: Path, timing: dict) -> tuple[str, dict]:
    data = timing["reference"]["timing_data"]
    if timing["measurement_status"] != "timing_violations" or data["worst_hold_slack_ns"] >= 0:
        raise ValueError("Expected original hold violation")
    for key in ("max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count"):
        if data[key] != 0:
            raise ValueError(f"Unrelated electrical violation: {key}")
    log = Path(timing["reference"]["log_path"]).read_text()
    pattern = (r"Startpoint:\s+req_valid_i\s+\(input port[^\n]*\)\s*"
               r"Endpoint:\s+(?P<endpoint>_\w+)\s+\([^\n]*\)[\s\S]*?"
               r"Path Type:\s+min[\s\S]*?slack\s+\(VIOLATED\)")
    matches = list(re.finditer(pattern, log))
    if len(matches) != 1:
        raise ValueError(f"Expected one direct req_valid_i hold failure, got {len(matches)}")
    endpoint = matches[0].group("endpoint")
    mapped = original.read_text()
    cell_re = re.compile(r"(?m)^\s*DFFR_X1\s+" + re.escape(endpoint) + r"\s*\((?P<body>.*?)\);", re.S)
    cell = cell_re.search(mapped)
    if cell is None:
        raise ValueError("Reported DFFR endpoint absent")
    pin = re.search(r"(?P<prefix>\.D\s*\(\s*)(?P<net>[^()]+?)(?P<suffix>\s*\))", cell.group("body"))
    if pin is None or pin.group("net").strip() != "req_valid_i":
        raise ValueError("Reported endpoint is not directly driven by req_valid_i")
    net0, net1 = "_MONOLITH_MAC8_HOLD_0_NET", "_MONOLITH_MAC8_HOLD_1_NET"
    if net0 in mapped or net1 in mapped:
        raise ValueError("Repair net names collide")
    body = cell.group("body")
    body = body[:pin.start()] + pin.group("prefix") + net1 + pin.group("suffix") + body[pin.end():]
    fixed = mapped[:cell.start("body")] + body + mapped[cell.end("body"):]
    end = fixed.rfind("endmodule")
    if end < 0:
        raise ValueError("Mapped module termination absent")
    addition = (f"  wire {net0};\n  wire {net1};\n"
                f"  BUF_X1 _MONOLITH_MAC8_HOLD_0_BUF (.A(req_valid_i), .Z({net0}));\n"
                f"  BUF_X1 _MONOLITH_MAC8_HOLD_1_BUF (.A({net0}), .Z({net1}));\n")
    fixed = fixed[:end] + addition + fixed[end:]
    return fixed, {"new_cells": ["BUF_X1", "BUF_X1"], "endpoint": endpoint,
                   "reported_hold_slack_ns": data["worst_hold_slack_ns"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(DESIGNS))
    args = parser.parse_args()
    candidate = args.candidate
    base = RUN / "candidates" / candidate
    suffix = "-output-repair-v1" if candidate == "anthony" else ""
    original = base / ("synthesis" + suffix) / "mapped.v"
    timing_path = base / ("timing" + suffix) / "result.json"
    timing = json.loads(timing_path.read_text())
    fixed_body, change = (repair_anthony(original, timing) if candidate == "anthony"
                          else repair_bgordeev(original, timing))
    out = base / "electrical-repair-v1"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir()
    fixed = out / "mapped-electrically-repaired.v"
    fixed.write_text(fixed_body)
    receipt = {"schema_version": "monolith-authentic-mac8-electrical-repair-v1",
               "status": "requires_equivalence_and_timing_recheck", "candidate": candidate,
               "original_netlist": ref(original), "repaired_netlist": ref(fixed),
               "original_timing": ref(timing_path), "reported_log": ref(Path(timing["reference"]["log_path"])),
               "change": change, "timing_constraints_modified": False}
    save(out / "repair.json", receipt)
    top = DESIGNS[candidate]["top"].replace("_spec", "_stream")
    mapped_proof = prove_equivalent_async2sync(original, fixed, LIBERTY,
                                               base / "mapped-repair-equivalence-v1", top=top,
                                               seq_depth=4, timeout=180)
    source = base / ("elaboration" + suffix) / "elaborated.v"
    depth = 8 if candidate == "anthony" else 4
    source_proof = prove_equivalent_async2sync(source, fixed, LIBERTY,
                                               base / "source-to-final-map-v1", top=top,
                                               seq_depth=depth, timeout=180,
                                               protocol="monolith-authentic-mac8-source-to-final-map-v1")
    final_timing = run_sequential_timing(fixed, top, LIBERTY, base / "timing-repaired-v1",
                                         clock_port="clk", reset_port="reset_n", reset_inactive_value=1,
                                         clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
                                         output_delay_ns=0.2, output_min_delay_ns=0.0,
                                         input_slew_ns=0.05, clock_slew_ns=0.05, output_load_ff=5.0,
                                         setup_uncertainty_ns=0.1, hold_uncertainty_ns=0.02,
                                         wire_load_model="5K_hvratio_1_1", timeout=180)
    print(json.dumps({"candidate": candidate, "mapped_repair_equivalence": mapped_proof["status"],
                      "source_to_final_map": source_proof["status"],
                      "timing": final_timing["measurement_status"], "metrics": final_timing["metrics"]}, sort_keys=True))


if __name__ == "__main__":
    main()
