#!/usr/bin/env python3
"""Map either pinned PULP FIFO to the repository's real Nangate45 library."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from monolith.architecture_eda import synthesize_architecture  # noqa: E402


RUN = Path(__file__).resolve().parent
TREE = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/upstream/cva6-v5.3.0"
SOURCE = {
    "generic": TREE / "vendor/pulp-platform/common_cells/src/deprecated/generic_fifo.sv",
    "v3": TREE / "vendor/pulp-platform/common_cells/src/fifo_v3.sv",
}
TOP = {"generic": "pulp_generic_fifo_32x8", "v3": "pulp_fifo_v3_32x8"}
WRAPPER = {"generic": RUN / "generic_wrapper.sv", "v3": RUN / "v3_wrapper.sv"}
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
TOOL_ROOT = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(SOURCE))
    args = parser.parse_args()
    source_sim = json.loads((RUN / "source-sim-v1/result.json").read_text())
    if source_sim["status"] != "pass":
        raise ValueError("Pinned independent queue-oracle run did not pass")
    out = RUN / "candidates" / args.candidate / "synthesis"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    result = synthesize_architecture(
        [SOURCE[args.candidate], WRAPPER[args.candidate]], TOP[args.candidate], out,
        defines=["PULP_FPGA_EMUL=1", "SYNTHESIS=1"], frontend="slang",
        liberty=LIBERTY, driving_cell="BUF_X1", output_load_ff=5.0,
        timeout=240, tool_root=TOOL_ROOT,
    )
    print(json.dumps({"candidate": args.candidate, "status": result.get("status"),
                      "metrics": result.get("metrics")}, sort_keys=True))


if __name__ == "__main__":
    main()
