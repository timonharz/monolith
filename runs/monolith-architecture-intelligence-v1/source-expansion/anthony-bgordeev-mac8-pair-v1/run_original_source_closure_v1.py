#!/usr/bin/env python3
"""Evaluate Anthony's original, unedited MAC in its observable stream wrapper."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
TOOL_ROOT = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
OUT = RUN / "original-source-closure-v1"
sys.path.insert(0, str(ROOT))

from monolith.real_eda import _finish, _read, _run_yosys, _sources, discover_toolchain  # noqa: E402
from monolith.architecture_eda import synthesize_architecture  # noqa: E402
from monolith.architecture_timing import run_sequential_timing  # noqa: E402
from run_source_pilot import DESIGNS, pin, ref, sha  # noqa: E402


def observed_elaboration(files: list[Path], top: str, out: Path, *, preserve_hierarchy: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    filelists = {}
    script = _read(files, top, frontend="slang", filelists=filelists)
    script += f"hierarchy -check -top {top}\nproc\n"
    if preserve_hierarchy:
        script += "write_json original-hierarchy.json\n"
    script += ("flatten\nopt_clean -purge\ncheck -assert\n"
               "write_json observed-hierarchy.json\nwrite_verilog -noattr observed-elaborated.v\n")
    spec = {"kind": "original_source_observed_cone_elaboration",
            "source": _sources(files), "top": top, "frontend": "Slang exact upstream RTL",
            "observation_policy": "Flatten the unchanged source and stream wrapper, purge unobserved wires, then run strict check -assert. The upstream undriven accum_valid_o is intentionally unconnected in the original research wrapper; all observed top outputs remain checked.",
            "toolchain": discover_toolchain()}
    outputs = ["observed-hierarchy.json", "observed-elaborated.v"]
    if preserve_hierarchy:
        outputs.append("original-hierarchy.json")
    result = _run_yosys(out, spec, script, outputs,
                        180, True, discover_toolchain(), filelists)
    if result["status"] == "complete":
        base = Path(result["run_dir"])
        fields = {"hierarchical_json": str(base / "observed-hierarchy.json"),
                  "rtl_path": str(base / "observed-elaborated.v")}
        if preserve_hierarchy:
            fields["original_hierarchical_json"] = str(base / "original-hierarchy.json")
        return _finish(result, **fields)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("observed-elaboration", "original-hierarchical-graph",
                                          "synthesis", "timing"))
    args = parser.parse_args()
    pin()
    candidate = DESIGNS["anthony"]
    files = [candidate["rtl"], candidate["wrapper"]]
    source = json.loads((RUN / "source-manifest.json").read_text())
    pinned = source["families"]["anthony"]["original_rtl"]
    if sha(candidate["rtl"]) != pinned["sha256"]:
        raise ValueError("Pinned original Anthony source changed")
    if any(not path.is_file() for path in files + [LIBERTY]):
        raise FileNotFoundError("Pinned source, wrapper, or Nangate45 library is missing")
    if json.loads((RUN / "source-sim-v2/result.json").read_text())["status"] != "pass" or \
       json.loads((RUN / "candidates/anthony/source-to-spec-v1/result.json").read_text())["status"] != "pass":
        raise ValueError("Original-source functional prerequisites did not pass")
    top = "anthony_mac8_stream"
    if args.stage == "observed-elaboration":
        result = observed_elaboration(files, top, OUT / "observed-elaboration")
    elif args.stage == "original-hierarchical-graph":
        result = observed_elaboration(files, top, OUT / "original-hierarchical-graph-v1",
                                      preserve_hierarchy=True)
    elif args.stage == "synthesis":
        result = synthesize_architecture(files, top, OUT / "synthesis",
                                         frontend="slang", liberty=LIBERTY,
                                         driving_cell="BUF_X1", output_load_ff=5.0,
                                         timeout=240, tool_root=TOOL_ROOT)
    else:
        synthesis = json.loads((OUT / "synthesis/result.json").read_text())
        if synthesis["status"] != "complete":
            raise ValueError("Pinned original-source synthesis did not complete")
        result = run_sequential_timing(synthesis["mapped_verilog"], top, LIBERTY,
                                       OUT / "timing-original",
                                       clock_port="clk", reset_port="reset_n", reset_inactive_value=1,
                                       clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
                                       output_delay_ns=0.2, output_min_delay_ns=0.0,
                                       input_slew_ns=0.05, clock_slew_ns=0.05, output_load_ff=5.0,
                                       setup_uncertainty_ns=0.1, hold_uncertainty_ns=0.02,
                                       wire_load_model="5K_hvratio_1_1", timeout=180)
    status = result.get("measurement_status", result.get("status"))
    print(json.dumps({"stage": args.stage, "status": status,
                      "top": top, "original_rtl": ref(candidate["rtl"]),
                      "mapped_area": result.get("metrics", {}).get("cell_area_library_units")},
                     sort_keys=True))
    if status not in ("complete", "measured"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
