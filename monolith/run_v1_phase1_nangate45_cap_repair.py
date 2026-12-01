"""Run opt-in Nangate45 cap repair and a strict, unchanged OpenSTA recheck."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from monolith.architecture_timing import run_sequential_timing  # noqa: E402
from monolith.nangate45_capacitance_repair import repair_netlist  # noqa: E402
from monolith.nangate45_netlist_equivalence import prove_equivalent  # noqa: E402
from monolith.real_eda import discover_toolchain  # noqa: E402

RUN = ROOT / "runs/monolith-architecture-intelligence-v1/search/typed-edit-decoder-sampling-seed23"
FOLLOWUP = RUN / "v1-range-complete-read-mux"
OUTPUT = ROOT / "runs/monolith-architecture-intelligence-v1/phase1-verification-timing-2026-11-19"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"


def liberty_area(cell_name: str) -> float:
    text = LIBERTY.read_text(errors="replace")
    match = re.search(r"cell\s*\(\s*" + re.escape(cell_name) + r"\s*\)\s*\{(.*?)(?=\n\s*cell\s*\(|\Z)", text, re.S)
    if not match:
        raise ValueError(f"Liberty cell not found: {cell_name}")
    area = re.search(r"\barea\s*:\s*([0-9.]+)\s*;", match.group(1))
    if not area:
        raise ValueError(f"Liberty area not found for {cell_name}")
    return float(area.group(1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", default="all")
    args = parser.parse_args()
    summary = json.loads((FOLLOWUP / "summary.json").read_text())
    rows = summary["candidates"] if args.candidate == "all" else [
        row for row in summary["candidates"] if row["candidate_fingerprint"] == args.candidate]
    if not rows:
        raise ValueError(f"No candidate found: {args.candidate}")
    run_id = f"run-{time.time_ns()}"
    output_root = OUTPUT / "timing-repair" / run_id
    results = []
    toolchain = discover_toolchain()
    for row in rows:
        fingerprint = row["candidate_fingerprint"]
        compile_arch = Path(next(k for k in row["rtl_sha256"] if k.endswith("/architecture.v")))
        cache = compile_arch.parent.parent
        mapped = cache / "synthesis" / "mapped.v"
        log_matches = list((cache / "timing").glob("*/reference/tool.log"))
        if len(log_matches) != 1:
            raise ValueError(f"Expected one historical OpenSTA log for {fingerprint}, got {len(log_matches)}")
        destination = output_root / fingerprint
        repaired = destination / "mapped-buffered.v"
        repair = repair_netlist(mapped, log_matches[0], repaired, max_loads_per_buffer=3)
        equivalence = prove_equivalent(mapped, repaired, LIBERTY, destination / "equivalence")
        timing = run_sequential_timing(
            repaired, "monolith_accelerator", LIBERTY, destination / "timing",
            clock_port="clk", reset_port="rst", reset_inactive_value=0,
            clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
            output_delay_ns=0.2, output_min_delay_ns=0.0,
            input_slew_ns=0.05, clock_slew_ns=0.05, output_load_ff=5.0,
            setup_uncertainty_ns=0.1, hold_uncertainty_ns=0.02,
            wire_load_model="5K_hvratio_1_1", timeout=180, resume=False)
        original_area = row["evaluation_metrics"]["cell_area_library_units"]
        buffer_area = liberty_area("BUF_X1")
        record = {
            "candidate_fingerprint": fingerprint,
            "compiler_variant": row["compiler_variant"],
            "original_mapped_netlist": str(mapped.resolve()),
            "original_mapped_netlist_sha256": repair["input_netlist_sha256"],
            "repair_receipt": repair,
            "mapped_netlist_equivalence": equivalence,
            "original_synthesis_cell_area_library_units": original_area,
            "inserted_buffer_area_library_units": repair["buffer_count"] * buffer_area,
            "repaired_synthesis_cell_area_library_units": original_area + repair["buffer_count"] * buffer_area,
            "opensta_recheck": timing,
            "same_constraints_as_historical_flow": True,
            "constraints_source": "monolith.architecture_timing.run_sequential_timing defaults explicitly passed at 100 ns, 0.2 ns I/O max, 0.05 ns min input delay, 5 fF output load, 0.1/0.02 ns setup/hold uncertainty, and 5K_hvratio_1_1.",
            "status": timing.get("measurement_status"),
        }
        record_path = destination / "repair-timing-result.json"
        record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        results.append(record)
        print(json.dumps({"candidate": fingerprint, "buffer_count": repair["buffer_count"],
                          "measurement_status": timing.get("measurement_status"),
                          "metrics": timing.get("metrics")}, indent=2, sort_keys=True), flush=True)
    report = {"protocol": "monolith-v1-nangate45-max-cap-repair-experiment-v1",
              "run_id": run_id, "status": "measured" if all(r["status"] == "measured" for r in results) else "incomplete",
              "results": results}
    report_path = output_root / "summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": report["status"], "summary": str(report_path)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
