#!/usr/bin/env python3
"""Elaborate and map pinned Secworks AES S-box architectures in Nangate45."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
TOOL_ROOT = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
sys.path.insert(0, str(ROOT))

from monolith.architecture_eda import synthesize_architecture  # noqa: E402
from monolith.real_eda import _finish, _read, _run_yosys, _sources, discover_toolchain  # noqa: E402
from run_source_proof import CMT, MASTER, RUN as PAIR, check_sources, ref  # noqa: E402


DESIGNS = {"rom": MASTER, "cmt": CMT}


def graph(source: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite graph run: {output}")
    output.mkdir(parents=True)
    filelists = {}
    script = _read([source], "aes_sbox", frontend="slang", filelists=filelists)
    script += ("hierarchy -check -top aes_sbox\nproc\nopt_clean -purge\n"
               "check -assert\nwrite_json hierarchy.json\n")
    tool = discover_toolchain()
    result = _run_yosys(output, {"kind": "original_source_hierarchical_graph",
                                 "source": _sources([source]), "top": "aes_sbox",
                                 "frontend": "Slang exact upstream RTL", "toolchain": tool},
                        script, ["hierarchy.json"], 180, True, tool, filelists)
    if result["status"] == "complete":
        return _finish(result, hierarchy_json=str(output / "hierarchy.json"))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(DESIGNS))
    parser.add_argument("stage", choices=("graph", "synthesis"))
    args = parser.parse_args()
    check_sources()
    if json.loads((PAIR / "source-proof-v1/result.json").read_text())["status"] != "pass":
        raise ValueError("Source-level AES S-box proofs must pass first")
    source = DESIGNS[args.candidate]
    out = RUN / "candidates" / args.candidate
    if args.stage == "graph":
        result = graph(source, out / "elaboration")
    else:
        output = out / "synthesis"
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite synthesis: {output}")
        result = synthesize_architecture([source], "aes_sbox", output,
                                         frontend="slang", liberty=LIBERTY,
                                         driving_cell="BUF_X1", output_load_ff=5.0,
                                         timeout=240, tool_root=TOOL_ROOT)
    print(json.dumps({"candidate": args.candidate, "stage": args.stage,
                      "status": result["status"], "source": ref(source),
                      "area": result.get("metrics", {}).get("cell_area_library_units"),
                      "cells": result.get("metrics", {}).get("cell_count")}, sort_keys=True))
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
