#!/usr/bin/env python3
"""Map and time the pinned authentic MAC pair under one Nangate45 policy."""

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
from run_source_pilot import DESIGNS, RUN, TOOL_ROOT, pin, sha  # noqa: E402


LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(DESIGNS))
    parser.add_argument("stage", choices=("elaboration", "synthesis", "timing"))
    args = parser.parse_args()
    pin()
    if json.loads((RUN / "source-sim-v2/result.json").read_text())["status"] != "pass" or \
       json.loads((RUN / "candidates" / args.candidate / "source-to-spec-v1/result.json").read_text())["status"] != "pass":
        raise ValueError("Pinned finite simulation and bounded source proof must pass")
    spec = DESIGNS[args.candidate]
    base = RUN / "candidates" / args.candidate
    stage_name = args.stage + ("-output-repair-v1" if args.candidate == "anthony" else "")
    output = base / stage_name
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite stage {output}")
    rtl = spec["rtl"]
    if args.candidate == "anthony":
        repair = json.loads((base / "output-repair-v1/result.json").read_text())
        rtl = ROOT / repair["repaired_source"]["path"]
        if repair["status"] != "pass" or sha(rtl) != repair["repaired_source"]["sha256"]:
            raise ValueError("Pinned Anthony output repair proof is required")
    files = [rtl, spec["wrapper"]]
    top = spec["top"].replace("_spec", "_stream")
    if args.stage == "elaboration":
        result = elaborate_rtl(files, top, output, frontend="slang", timeout=180, tool_root=TOOL_ROOT.parent)
    elif args.stage == "synthesis":
        result = synthesize_architecture(files, top, output, frontend="slang", liberty=LIBERTY,
                                         driving_cell="BUF_X1", output_load_ff=5.0,
                                         timeout=240, tool_root=TOOL_ROOT.parent)
    else:
        synthesis = json.loads((base / ("synthesis-output-repair-v1" if args.candidate == "anthony" else "synthesis") / "result.json").read_text())
        if synthesis["status"] != "complete":
            raise ValueError("Synthesis did not complete")
        result = run_sequential_timing(synthesis["mapped_verilog"], top, LIBERTY, output,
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
