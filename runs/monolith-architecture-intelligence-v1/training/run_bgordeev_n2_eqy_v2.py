#!/usr/bin/env python3
"""Attempt N=2 source-to-map proof with explicit FSM recoding and selected cuts."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import time

from run_bgordeev_n2_source_campaign_v1 import ROOT, TRACK, ref, sha


BASE = TRACK / "source-expansion/bgordeev-int8-matmul-n2-source-pair-v1"
HARDWARE = BASE / "hardware-v1/result.json"
OUT = BASE / "source-map-eqy-v2/sequential"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
EQY = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/eqy"
TIMEOUT = 180
DEPTH = 8
SCHEMA_VERSION = "monolith-bgordeev-n2-source-map-eqy-v2"


def main() -> None:
    hardware = json.loads(HARDWARE.read_text())
    row = hardware["variants"]["sequential"]
    if hardware["status"] != "timing_qualified_pending_proof" or row["timing_status"] != "measured":
        raise ValueError("Pinned N=2 hardware outcome is not timing qualified")
    for source in row["source_files"]:
        if sha(ROOT / source["path"]) != source["sha256"]:
            raise ValueError(f"Pinned source changed: {source['path']}")
    mapped = ROOT / row["final_mapped_netlist"]["path"]
    if sha(mapped) != row["final_mapped_netlist"]["sha256"]:
        raise ValueError("Final mapped netlist changed")
    if sha(LIBERTY) != hardware["library"]["sha256"]:
        raise ValueError("Pinned Nangate45 library changed")
    filelist = BASE / "hardware-v1/sequential/synthesis/sources_0.f"
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite an existing proof attempt: {OUT}")
    OUT.mkdir(parents=True)
    config = OUT / "equivalence.eqy"
    config.write_text(
        "[gold]\n"
        f"read_slang --allow-use-before-declare -F {filelist}\n"
        "prep -top sequential_matmul\n"
        "flatten\n"
        "memory_map\n"
        "sim -clock clk -resetn rst_n -n 1 -w\n\n"
        "[gate]\n"
        f"read_liberty -ignore_miss_func {LIBERTY}\n"
        f"read_verilog {mapped}\n"
        "prep -top sequential_matmul\n"
        "uniquify\n"
        "memory_map\n"
        "sim -clock clk -resetn rst_n -n 1 -w\n\n"
        "[match sequential_matmul]\n"
        "nodefault\n"
        "gold-match clk\n"
        "gold-match rst_n\n"
        "gold-match start\n"
        "gold-match a_in\n"
        "gold-match b_in\n"
        "gold-match c_flat\n"
        "gold-match busy\n"
        "gold-match done\n"
        "gold-match state\n"
        "gold-match i_idx\n"
        "gold-match j_idx\n"
        "gold-match k_idx\n"
        "gold-match acc\n"
        "gold-match a_reg*\n"
        "gold-match b_reg*\n"
        "gold-match c_reg*\n\n"
        "[collect sequential_matmul]\n"
        "group state busy\n"
        "group state done\n"
        "group state i_idx\n"
        "group state j_idx\n"
        "group state k_idx\n\n"
        "[partition sequential_matmul]\n"
        "sticky state\n"
        "amend c_flat c_reg*\n\n"
        "[recode sequential_matmul state]\n"
        "000 00001\n"
        "100 00010\n"
        "010 00100\n"
        "001 01000\n"
        "011 10000\n\n"
        "[strategy simple]\n"
        "use sat\n"
        f"depth {DEPTH}\n")
    command = [str(EQY), "-j", "1", "-d", str(OUT / "work"), str(config)]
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
    log = OUT / "eqy.log"
    log.write_text(output)
    result = {
        "schema_version": SCHEMA_VERSION,
        "variant": "sequential", "status": status, "return_code": proc.returncode,
        "elapsed_seconds": time.monotonic() - started, "timeout_seconds": TIMEOUT,
        "induction_depth": DEPTH,
        "method": "Selected state, datapath and top-port EQY cuts after an active-low reset edge. The gold binary FSM state is explicitly recoded to the mapped one-hot state, and the result bus is expanded into c_reg data partitions. All partitions must pass and assumptions must be audited.",
        "claim_limit": "A failed or timed-out EQY attempt gives no source-to-map proof; timing and finite source behavior are separate receipts.",
        "hardware_receipt": ref(HARDWARE), "source_filelist": ref(filelist),
        "final_mapped_netlist": ref(mapped), "liberty": ref(LIBERTY),
        "config": ref(config), "log": ref(log), "log_tail": output[-1800:], "command": command,
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("variant", "status", "elapsed_seconds", "log_tail")}, indent=2))


if __name__ == "__main__":
    main()
