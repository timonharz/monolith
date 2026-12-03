#!/usr/bin/env python3
"""Apply one common Nangate45 timing profile to either authentic FIFO mapping."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from monolith.architecture_timing import run_sequential_timing  # noqa: E402


RUN = Path(__file__).resolve().parent
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
TOP = {"generic": "pulp_generic_fifo_32x8", "v3": "pulp_fifo_v3_32x8"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(TOP))
    parser.add_argument("--netlist", type=Path, help="Use a repaired mapped netlist")
    parser.add_argument("--label", default="timing-original")
    args = parser.parse_args()
    base = RUN / "candidates" / args.candidate
    synthesis = json.loads((base / "synthesis/result.json").read_text())
    if synthesis["status"] != "complete":
        raise ValueError("Mapped synthesis did not complete")
    netlist = args.netlist or Path(synthesis["mapped_verilog"])
    if not netlist.is_absolute():
        netlist = ROOT / netlist
    out = base / args.label
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    result = run_sequential_timing(
        netlist, TOP[args.candidate], LIBERTY, out,
        clock_port="clk", reset_port="rst_n", reset_inactive_value=1,
        clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
        output_delay_ns=0.2, output_min_delay_ns=0.0, input_slew_ns=0.05,
        clock_slew_ns=0.05, output_load_ff=5.0, setup_uncertainty_ns=0.1,
        hold_uncertainty_ns=0.02, wire_load_model="5K_hvratio_1_1", timeout=180,
    )
    print(json.dumps({"candidate": args.candidate, "label": args.label,
                      "measurement_status": result.get("measurement_status"),
                      "operating_period_ns": result.get("operating_period_ns")}, sort_keys=True))


if __name__ == "__main__":
    main()
