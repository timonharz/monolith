#!/usr/bin/env python3
"""Map pinned CVA6/Ibex FF register files under one 32x32 contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from monolith.real_eda import elaborate_rtl  # noqa: E402
from monolith.architecture_eda import synthesize_architecture  # noqa: E402
from monolith.architecture_timing import run_sequential_timing  # noqa: E402


RUN = Path(__file__).resolve().parent
TOOL_ROOT = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
CVA6 = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/upstream/cva6-v5.3.0"
IBEX = ROOT / "runs/monolith-real-1/sources/ibex"
FILES = [
    CVA6 / "core/include/config_pkg.sv",
    IBEX / "rtl/ibex_pkg.sv",
    IBEX / "rtl/ibex_cheriot_pkg.sv",
    CVA6 / "core/ariane_regfile_ff.sv",
    IBEX / "rtl/ibex_register_file_ff.sv",
    RUN / "rf_contract.sv",
]
INCLUDE = [IBEX / "vendor/lowrisc_ip/ip/prim/rtl"]
TOPS = {"cva6": "cva6_rf_contract", "ibex": "ibex_rf_contract"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(TOPS))
    parser.add_argument("stage", choices=("elaboration", "synthesis", "timing"))
    args = parser.parse_args()
    if (RUN / "source-proof-v2/status").read_text().split()[0] != "PASS":
        raise ValueError("Source pair proof has not passed")
    if (RUN / "oracle-proof-v1/status").read_text().split()[0] != "PASS":
        raise ValueError("Independent source oracle proof has not passed")
    top = TOPS[args.candidate]
    base = RUN / "candidates" / args.candidate
    output = base / args.stage
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite stage {output}")
    if args.stage == "elaboration":
        result = elaborate_rtl(FILES, top, output, include_dirs=INCLUDE,
                               defines=["SYNTHESIS=1"], frontend="slang",
                               timeout=300, tool_root=TOOL_ROOT)
    elif args.stage == "synthesis":
        result = synthesize_architecture(FILES, top, output, include_dirs=INCLUDE,
                                         defines=["SYNTHESIS=1"], frontend="slang",
                                         liberty=LIBERTY, driving_cell="BUF_X1",
                                         output_load_ff=5.0, timeout=600,
                                         tool_root=TOOL_ROOT)
    else:
        synthesis = json.loads((base / "synthesis/result.json").read_text())
        if synthesis["status"] != "complete":
            raise ValueError("Synthesis did not complete")
        result = run_sequential_timing(
            synthesis["mapped_verilog"], top, LIBERTY, output,
            clock_port="clk", reset_port="reset_n", reset_inactive_value=1,
            clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
            output_delay_ns=0.2, output_min_delay_ns=0.0, input_slew_ns=0.05,
            clock_slew_ns=0.05, output_load_ff=5.0,
            setup_uncertainty_ns=0.1, hold_uncertainty_ns=0.02,
            wire_load_model="5K_hvratio_1_1", timeout=300)
    print(json.dumps({"candidate": args.candidate, "stage": args.stage,
                      "status": result.get("measurement_status", result.get("status")),
                      "metrics": result.get("metrics")}, sort_keys=True))


if __name__ == "__main__":
    main()
