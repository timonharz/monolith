#!/usr/bin/env python3
"""Prove exact combinational fidelity of OpenTitan AES S-box maps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import time

from run_source_proof import ROOT, RUN, TOPS, TOOL_ROOT, check_sources, ref, save, source_files


LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(TOPS))
    args = parser.parse_args()
    check_sources()
    base = RUN / "candidates" / args.candidate
    synthesis = json.loads((base / "synthesis/result.json").read_text())
    if (synthesis["status"] != "complete" or synthesis["unmapped_cell_types"] or
            synthesis["metrics"]["cell_area_library_units"] is None or
            synthesis["metrics"]["flip_flop_cell_count"] != 0 or
            synthesis["metrics"]["latch_cell_count"] != 0):
        raise ValueError("Mapped design has unmapped or sequential cells or missing area")
    original = base / "synthesis/mapped.v"
    out = base / "source-to-final-map-v1"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite mapped proof: {out}")
    out.mkdir()
    top = TOPS[args.candidate]
    mapped_top = f"{top}_gate"
    changed, count = re.subn(r"(?m)^(\s*module\s+)" + re.escape(top) + r"(?=\s*[\(#])",
                             r"\g<1>" + mapped_top, original.read_text(), count=1)
    if count != 1:
        raise ValueError("Expected exactly one mapped top module")
    gate = out / "gate.v"
    gate.write_text(changed)
    (out / "sources.f").write_text("--top\n" + top + "\n" +
                                    "\n".join(map(str, source_files(args.candidate))) + "\n")
    (out / "proof.ys").write_text(
        f"read_liberty -ignore_miss_func {LIBERTY}\n"
        "read_slang -F sources.f\n"
        f"rename {top} {top}_gold\n"
        f"read_verilog -sv {gate}\n"
        f"miter -equiv -make_assert {top}_gold {mapped_top} aes_sbox_miter\n"
        "hierarchy -check -top aes_sbox_miter\nproc\nflatten\nmemory_map\nopt\n"
        "sat -prove-asserts -verify -show-inputs -show-outputs\nstat\n")
    started = time.monotonic()
    try:
        proc = subprocess.run([str(TOOL_ROOT / "yosys"), "-Q", "-T", "-s", "proof.ys"],
                              cwd=out, capture_output=True, text=True, timeout=300)
        output, code, timed_out = proc.stdout + proc.stderr, proc.returncode, False
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or b"").decode() + (exc.stderr or b"").decode()
        code, timed_out = None, True
    (out / "yosys.log").write_text(output)
    status = "pass" if code == 0 and "SUCCESS!" in output else "timeout" if timed_out else "fail"
    receipt = {
        "schema_version": "monolith-opentitan-aes-sbox-source-to-map-v1",
        "candidate": args.candidate,
        "status": status,
        "returncode": code,
        "original_source_files": [ref(path) for path in source_files(args.candidate)],
        "mapped_netlist": ref(original),
        "mapped_proof_copy": ref(gate),
        "liberty": ref(LIBERTY),
        "synthesis": ref(base / "synthesis/result.json"),
        "proof_script": ref(out / "proof.ys"),
        "proof_filelist": ref(out / "sources.f"),
        "proof_log": ref(out / "yosys.log"),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "method": "Yosys Slang arbitrary-32-bit-input exact SAT miter between original unmodified OpenTitan RTL under the four-lane forward adapter and the final Nangate45 mapped netlist with imported Liberty cell functions.",
        "scope": "Exact forward four-byte combinational source-to-final-map behavior; no sequential, full AES-core, power, or physical-routing claim.",
        "log_tail": output[-1000:],
    }
    save(out / "result.json", receipt)
    print(json.dumps({"candidate": args.candidate, "status": status,
                      "elapsed_seconds": receipt["elapsed_seconds"]}, sort_keys=True))
    if status != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
