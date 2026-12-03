#!/usr/bin/env python3
"""Elaborate, map, and qualify timing of the pinned popcount sources."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from monolith.real_eda import elaborate_rtl  # noqa: E402
from monolith.architecture_eda import synthesize_architecture  # noqa: E402
from monolith.architecture_timing import run_sequential_timing  # noqa: E402


RUN = Path(__file__).resolve().parent
TOOL_ROOT = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
PULP = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/upstream/cva6-v5.3.0/vendor/pulp-platform/common_cells/src/popcount.sv"
IBEX_ROOT = ROOT / "runs/monolith-real-1/sources/ibex"
INCLUDE = [IBEX_ROOT / "vendor/lowrisc_ip/ip/prim/rtl",
           IBEX_ROOT / "vendor/lowrisc_ip/dv/sv/dv_utils"]
DESIGNS = {
    "pulp": {"top": "pulp_popcount32_top", "files": [PULP, RUN / "pulp_wrapper.sv"], "include": []},
    "ibex": {"top": "ibex_popcount32_top",
             "files": [IBEX_ROOT / "rtl/ibex_pkg.sv", IBEX_ROOT / "rtl/ibex_cheriot_pkg.sv",
                       IBEX_ROOT / "rtl/ibex_alu.sv", RUN / "ibex_wrapper.sv"], "include": INCLUDE},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(DESIGNS))
    parser.add_argument("stage", choices=("elaboration", "synthesis", "timing"))
    args = parser.parse_args()
    if json.loads((RUN / "formal-pair-v1/result.json").read_text())["status"] != "pass" or \
       json.loads((RUN / "source-sim-v1/result.json").read_text())["status"] != "pass":
        raise ValueError("Pinned popcount source proof and simulation are required")
    spec = DESIGNS[args.candidate]
    base = RUN / "candidates" / args.candidate
    output = base / args.stage
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite stage {output}")
    if args.stage == "elaboration":
        result = elaborate_rtl(spec["files"], spec["top"], output,
                               include_dirs=spec["include"], defines=["SYNTHESIS=1"],
                               frontend="slang", timeout=180, tool_root=TOOL_ROOT)
    elif args.stage == "synthesis":
        result = synthesize_architecture(spec["files"], spec["top"], output,
                                         include_dirs=spec["include"], defines=["SYNTHESIS=1"],
                                         frontend="slang", liberty=LIBERTY,
                                         driving_cell="BUF_X1", output_load_ff=5.0,
                                         timeout=240, tool_root=TOOL_ROOT)
    else:
        synthesis = json.loads((base / "synthesis/result.json").read_text())
        if synthesis["status"] != "complete":
            raise ValueError("Synthesis did not complete")
        result = run_sequential_timing(synthesis["mapped_verilog"], spec["top"], LIBERTY, output,
                                       clock_port="clk", reset_port="reset_n", reset_inactive_value=1,
                                       clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
                                       output_delay_ns=0.2, output_min_delay_ns=0.0,
                                       input_slew_ns=0.05, clock_slew_ns=0.05, output_load_ff=5.0,
                                       setup_uncertainty_ns=0.1, hold_uncertainty_ns=0.02,
                                       wire_load_model="5K_hvratio_1_1", timeout=180)
    print(json.dumps({"candidate": args.candidate, "stage": args.stage,
                      "status": result.get("measurement_status", result.get("status")),
                      "metrics": result.get("metrics")}, sort_keys=True))


if __name__ == "__main__":
    main()
