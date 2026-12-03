#!/usr/bin/env python3
"""Attempt full sequential source-to-final-map EQY for pinned N=2 engines."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from run_bgordeev_n2_source_campaign_v1 import ROOT, TRACK, ref, sha


BASE = TRACK / "source-expansion/bgordeev-int8-matmul-n2-source-pair-v1"
HARDWARE = BASE / "hardware-v1/result.json"
OUT = BASE / "source-map-eqy-v1"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
EQY = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/eqy"
TIMEOUT = 180
HARDWARE_FOLDER = "hardware-v1"
SCHEMA_VERSION = "monolith-bgordeev-n2-source-map-eqy-v1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("sequential", "systolic"))
    args = parser.parse_args()
    hardware = json.loads(HARDWARE.read_text())
    if hardware["status"] != "timing_qualified_pending_proof":
        raise ValueError("Pinned N=2 hardware outcome is not timing qualified")
    row = hardware["variants"][args.variant]
    if row["status"] != "timing_qualified_pending_source_map_proof":
        raise ValueError("Variant timing is not qualified")
    for source in row["source_files"]:
        if sha(ROOT / source["path"]) != source["sha256"]:
            raise ValueError(f"Pinned source changed: {source['path']}")
    mapped = ROOT / row["final_mapped_netlist"]["path"]
    if sha(mapped) != row["final_mapped_netlist"]["sha256"]:
        raise ValueError("Final mapped netlist changed")
    if sha(LIBERTY) != hardware["library"]["sha256"]:
        raise ValueError("Pinned Nangate45 library changed")
    filelist = BASE / HARDWARE_FOLDER / args.variant / "synthesis/sources_0.f"
    for source in row["source_files"]:
        if source["path"] not in filelist.read_text():
            raise ValueError("Source closure is absent from synthesis filelist")
    out = OUT / args.variant
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite an existing proof attempt: {out}")
    out.mkdir(parents=True)
    top = row["top"]
    config = out / "equivalence.eqy"
    config.write_text(
        "[gold]\n"
        f"read_slang --allow-use-before-declare -F {filelist}\n"
        f"prep -top {top}\n"
        "flatten\n"
        "memory_map\n"
        "sim -clock clk -resetn rst_n -n 1 -w\n\n"
        "[gate]\n"
        f"read_liberty -ignore_miss_func {LIBERTY}\n"
        f"read_verilog {mapped}\n"
        f"prep -top {top}\n"
        "uniquify\n"
        "memory_map\n"
        "sim -clock clk -resetn rst_n -n 1 -w\n\n"
        "[strategy simple]\n"
        "use sat\n"
        "depth 8\n")
    command = [str(EQY), "-j", "1", "-d", str(out / "work"), str(config)]
    started = time.monotonic()
    proc = subprocess.Popen(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True)
    try:
        output, _ = proc.communicate(timeout=TIMEOUT)
        status = "pass" if proc.returncode == 0 else "fail"
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            output, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            output, _ = proc.communicate()
        status = "timeout"
    log = out / "eqy.log"
    log.write_text(output)
    result = {
        "schema_version": SCHEMA_VERSION,
        "variant": args.variant, "top": top, "status": status,
        "return_code": proc.returncode, "elapsed_seconds": time.monotonic() - started,
        "timeout_seconds": TIMEOUT,
        "method": "Default EQY matched-cutpoint partitioning after one active-low reset edge, using depth-eight SAT induction. A mapping claim requires all partitions to pass and a separate assumption audit.",
        "claim_limit": "A pass here is source-to-final-map fidelity only. Source functional correctness and mapped finite behavior are separate evidence. A failed or timed-out attempt is no proof.",
        "hardware_receipt": ref(HARDWARE), "source_filelist": ref(filelist),
        "final_mapped_netlist": ref(mapped), "liberty": ref(LIBERTY),
        "config": ref(config), "log": ref(log), "log_tail": output[-1800:],
        "command": command,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("variant", "status", "elapsed_seconds", "log_tail")}, indent=2))


if __name__ == "__main__":
    main()
