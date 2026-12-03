#!/usr/bin/env python3
"""Elaborate, map and time one pinned depth-one FIFO candidate."""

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
ZROOT = ROOT / "runs/monolith-public-allocation-corpus-v2/sources/zprize/rtl/components"
PROOT = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/upstream/cva6-v5.3.0/vendor/pulp-platform/common_cells/src"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
TOOL_ROOT = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite"
DESIGNS = {
    "zprize": {"top": "zprize_fifo_32x1",
               "sources": [ZROOT / "fifo.sv", ZROOT / "fifo_ctrl.sv", ZROOT / "fifo_core.sv", RUN / "zprize_wrapper.sv"]},
    "pulp": {"top": "pulp_fifo_v3_32x1",
             "sources": [PROOT / "fifo_v3.sv", RUN / "pulp_wrapper.sv"]},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(DESIGNS))
    parser.add_argument("stage", choices=("elaboration", "synthesis", "timing"))
    args = parser.parse_args()
    if json.loads((RUN / "source-pilot-v1/result.json").read_text())["status"] != "pass":
        raise ValueError("Pinned cross-family source pilot did not pass")
    spec = DESIGNS[args.candidate]
    base = RUN / "candidates" / args.candidate
    out = base / args.stage
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    if args.stage == "elaboration":
        result = elaborate_rtl(spec["sources"], spec["top"], out,
                               defines=["SYNTHESIS=1"], frontend="slang",
                               timeout=180, tool_root=TOOL_ROOT)
    elif args.stage == "synthesis":
        result = synthesize_architecture(spec["sources"], spec["top"], out,
                                         defines=["SYNTHESIS=1"], frontend="slang",
                                         liberty=LIBERTY, driving_cell="BUF_X1", output_load_ff=5.0,
                                         timeout=240, tool_root=TOOL_ROOT)
    else:
        synth = json.loads((base / "synthesis/result.json").read_text())
        if synth["status"] != "complete":
            raise ValueError("Synthesis did not complete")
        result = run_sequential_timing(synth["mapped_verilog"], spec["top"], LIBERTY, out,
                                       clock_port="clk", reset_port="rst_n", reset_inactive_value=1,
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
