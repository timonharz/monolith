#!/usr/bin/env python3
"""Elaborate and map original OpenTitan S-box architectures in Nangate45."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from run_source_proof import ROOT, RUN, TOPS, check_sources, source_files

sys.path.insert(0, str(ROOT))
from monolith.architecture_eda import synthesize_architecture  # noqa: E402
from monolith.real_eda import _finish, _read, _run_yosys, _sources, discover_toolchain  # noqa: E402


TOOL_ROOT = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"


def graph(candidate: str, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite original-source graph: {output}")
    output.mkdir(parents=True)
    top = TOPS[candidate]
    files = source_files(candidate)
    filelists = {}
    script = _read(files, top, frontend="slang", filelists=filelists)
    script += (f"hierarchy -check -top {top}\nproc\nopt_clean -purge\n"
               "check -assert\nwrite_json hierarchy.json\n")
    tool = discover_toolchain()
    result = _run_yosys(output, {"kind": "original_source_hierarchical_graph",
                                 "source": _sources(files), "top": top,
                                 "frontend": "Slang exact upstream RTL plus four-lane adapter",
                                 "toolchain": tool},
                        script, ["hierarchy.json"], 240, True, tool, filelists)
    if result["status"] == "complete":
        return _finish(result, hierarchy_json=str(output / "hierarchy.json"))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(TOPS))
    parser.add_argument("stage", choices=("graph", "synthesis"))
    args = parser.parse_args()
    check_sources()
    proof = json.loads((RUN / "source-proof-v1/result.json").read_text())
    if proof["status"] != "pass" or proof["results"][args.candidate] != "pass":
        raise ValueError("Pinned original-source oracle proof must pass first")
    out = RUN / "candidates" / args.candidate
    if args.stage == "graph":
        result = graph(args.candidate, out / "elaboration")
    else:
        output = out / "synthesis"
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite synthesis: {output}")
        result = synthesize_architecture(source_files(args.candidate), TOPS[args.candidate],
                                         output, frontend="slang", liberty=LIBERTY,
                                         driving_cell="BUF_X1", output_load_ff=5.0,
                                         timeout=300, tool_root=TOOL_ROOT)
    print(json.dumps({"candidate": args.candidate, "stage": args.stage,
                      "status": result["status"],
                      "area": result.get("metrics", {}).get("cell_area_library_units"),
                      "cells": result.get("metrics", {}).get("cell_count")}, sort_keys=True))
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
