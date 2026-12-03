#!/usr/bin/env python3
"""Repair the reported direct valid-input hold path and requalify each map."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from monolith.architecture_timing import run_sequential_timing  # noqa: E402
from monolith.nangate45_netlist_equivalence import prove_equivalent_async2sync  # noqa: E402


RUN = Path(__file__).resolve().parent
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
TOPS = {"pulp": "pulp_popcount32_top", "ibex": "ibex_popcount32_top"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def save(path: Path, value: dict) -> None:
    body = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)


def repair(candidate: str) -> tuple[Path, Path, dict]:
    base = RUN / "candidates" / candidate
    original = base / "synthesis/mapped.v"
    timing_path = base / "timing/result.json"
    timing = json.loads(timing_path.read_text())
    data = timing["reference"]["timing_data"]
    if timing["measurement_status"] != "timing_violations" or data["worst_hold_slack_ns"] >= 0:
        raise ValueError("An explicit original hold failure is required")
    for key in ("max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count"):
        if data[key] != 0:
            raise ValueError(f"Original map has an unrelated electrical violation: {key}")
    log_path = Path(timing["reference"]["log_path"])
    log = log_path.read_text()
    pattern = re.compile(r"Startpoint:\s+(?P<input>\w+)\s+\(input port[^\n]*\)\s*"
                         r"Endpoint:\s+(?P<endpoint>_\w+)\s+\([^\n]*\)[\s\S]*?"
                         r"Path Type:\s+min[\s\S]*?slack\s+\(VIOLATED\)")
    violations = list(pattern.finditer(log))
    if len(violations) != 1 or violations[0].group("input") != "req_valid_i":
        raise ValueError(f"Expected exactly one direct valid-input hold path, got {len(violations)}")
    endpoint = violations[0].group("endpoint")
    mapped = original.read_text()
    cell_re = re.compile(r"(?m)^\s*DFFR_X1\s+" + re.escape(endpoint) + r"\s*\((?P<body>.*?)\);", re.S)
    cell = cell_re.search(mapped)
    if cell is None:
        raise ValueError(f"DFFR endpoint not found: {endpoint}")
    pin = re.search(r"(?P<prefix>\.D\s*\(\s*)(?P<net>[^()]+?)(?P<suffix>\s*\))", cell.group("body"))
    if pin is None or pin.group("net").strip() != "req_valid_i":
        raise ValueError("Reported hold endpoint is not a direct valid input")
    nets = ["_MONOLITH_CPOP_HOLD_0_NET", "_MONOLITH_CPOP_HOLD_1_NET"]
    instances = ["_MONOLITH_CPOP_HOLD_0_BUF", "_MONOLITH_CPOP_HOLD_1_BUF"]
    if any(name in mapped for name in nets + instances):
        raise ValueError("Repair names collide with original mapped design")
    body = cell.group("body")
    body = body[:pin.start()] + pin.group("prefix") + nets[1] + pin.group("suffix") + body[pin.end():]
    repaired = mapped[:cell.start("body")] + body + mapped[cell.end("body"):]
    end = repaired.rfind("endmodule")
    if end < 0:
        raise ValueError("Original mapped Verilog has no endmodule")
    addition = (f"  wire {nets[0]};\n  wire {nets[1]};\n"
                f"  BUF_X1 {instances[0]} (.A(req_valid_i), .Z({nets[0]}));\n"
                f"  BUF_X1 {instances[1]} (.A({nets[0]}), .Z({nets[1]}));\n")
    repaired = repaired[:end] + addition + repaired[end:]
    out = base / "repair-v1"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir()
    final = out / "mapped-hold-repaired.v"
    final.write_text(repaired)
    receipt = {"protocol": "monolith-popcount-direct-valid-hold-repair-v1",
               "status": "requires_equivalence_and_timing_recheck",
               "original_netlist": ref(original), "repaired_netlist": ref(final),
               "original_timing": ref(timing_path), "reported_log": ref(log_path),
               "violation_block_sha256": hashlib.sha256(violations[0].group(0).encode()).hexdigest(),
               "source_port": "req_valid_i", "endpoint": endpoint,
               "new_cells": ["BUF_X1", "BUF_X1"], "new_nets": nets,
               "timing_constraints_modified": False}
    save(out / "repair.json", receipt)
    return original, final, receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(TOPS))
    args = parser.parse_args()
    original, final, receipt = repair(args.candidate)
    base = RUN / "candidates" / args.candidate
    top = TOPS[args.candidate]
    proof = prove_equivalent_async2sync(original, final, LIBERTY,
                                        base / "mapped-repair-equivalence-v1", top=top, timeout=240)
    if proof["status"] != "pass":
        raise ValueError("Repaired map is not equivalent to original map")
    elaboration = json.loads((base / "elaboration/result.json").read_text())
    source_proof = prove_equivalent_async2sync(Path(elaboration["rtl_path"]), final, LIBERTY,
                                               base / "source-to-final-map-v1", top=top, timeout=240,
                                               protocol="monolith-popcount-source-to-final-map-async2sync-v1")
    if source_proof["status"] != "pass":
        raise ValueError("Repaired map is not verified against the source elaboration")
    timing = run_sequential_timing(final, top, LIBERTY, base / "timing-repaired-v1",
                                   clock_port="clk", reset_port="reset_n", reset_inactive_value=1,
                                   clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
                                   output_delay_ns=0.2, output_min_delay_ns=0.0,
                                   input_slew_ns=0.05, clock_slew_ns=0.05, output_load_ff=5.0,
                                   setup_uncertainty_ns=0.1, hold_uncertainty_ns=0.02,
                                   wire_load_model="5K_hvratio_1_1", timeout=180)
    print(json.dumps({"candidate": args.candidate, "mapped_repair_equivalence": proof["status"],
                      "source_to_final_map": source_proof["status"],
                      "timing": timing["measurement_status"], "metrics": timing["metrics"]}, sort_keys=True))


if __name__ == "__main__":
    main()
