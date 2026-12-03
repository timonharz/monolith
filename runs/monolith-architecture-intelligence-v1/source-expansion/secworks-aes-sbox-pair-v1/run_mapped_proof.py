#!/usr/bin/env python3
"""Prove exact combinational fidelity of both Nangate45 AES S-box maps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import time

from run_source_proof import CMT, MASTER, ROOT, RUN, TOOL_ROOT, check_sources, ref, save


LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
SOURCES = {"rom": MASTER, "cmt": CMT}


def rename_top(source: Path, destination: Path, new_name: str) -> None:
    body = source.read_text()
    changed, count = re.subn(r"(?m)^(\s*module\s+)aes_sbox(?=\s*[\(#])",
                             r"\g<1>" + new_name, body, count=1)
    if count != 1:
        raise ValueError(f"Expected exactly one top aes_sbox: {source}")
    destination.write_text(changed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(SOURCES))
    args = parser.parse_args()
    check_sources()
    source_result = json.loads((RUN / "source-proof-v1/result.json").read_text())
    if source_result["status"] != "pass":
        raise ValueError("Source oracle proof did not pass")
    base = RUN / "candidates" / args.candidate
    synthesis = json.loads((base / "synthesis/result.json").read_text())
    if synthesis["status"] != "complete" or synthesis["unmapped_cell_types"] or \
       synthesis["metrics"]["cell_area_library_units"] is None:
        raise ValueError("Exact mapped netlist is not qualified for proof")
    original = SOURCES[args.candidate]
    mapped = base / "synthesis/mapped.v"
    out = base / "source-to-final-map-v1"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite mapped proof: {out}")
    out.mkdir()
    gold, gate = out / "gold.v", out / "gate.v"
    rename_top(original, gold, "aes_sbox_gold")
    rename_top(mapped, gate, "aes_sbox_gate")
    script = out / "proof.ys"
    script.write_text(
        f"read_liberty -ignore_miss_func {LIBERTY}\n"
        f"read_verilog -sv {gold} {gate}\n"
        "miter -equiv -make_assert aes_sbox_gold aes_sbox_gate aes_sbox_miter\n"
        "hierarchy -check -top aes_sbox_miter\nproc\nflatten\nmemory_map\nopt\n"
        "sat -prove-asserts -verify -show-inputs -show-outputs\nstat\n")
    started = time.monotonic()
    try:
        proc = subprocess.run([str(TOOL_ROOT / "yosys"), "-Q", "-T", "-s", str(script)],
                              cwd=out, capture_output=True, text=True, timeout=180)
        stdout, stderr, code = proc.stdout, proc.stderr, proc.returncode
        status = "pass" if code == 0 and "SUCCESS!" in stdout else "fail"
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        code, status = None, "timeout"
    (out / "yosys.log").write_text(stdout + stderr)
    receipt = {"schema_version": "monolith-secworks-aes-sbox-source-to-map-v1",
               "candidate": args.candidate, "status": status, "returncode": code,
               "original_source": ref(original), "mapped_netlist": ref(mapped),
               "liberty": ref(LIBERTY), "synthesis": ref(base / "synthesis/result.json"),
               "proof_script": ref(script), "proof_log": ref(out / "yosys.log"),
               "elapsed_seconds": round(time.monotonic() - started, 3),
               "method": "Yosys combinational arbitrary-32-bit-input output miter with pinned Nangate45 Liberty cell functions; no sequential unroll or initial-state assumption.",
               "scope": "Exact source-to-final-mapped S-box functionality; no physical routing, power, side-channel or complete AES-core claim.",
               "log_tail": (stdout + stderr)[-1000:]}
    save(out / "result.json", receipt)
    print(json.dumps({"candidate": args.candidate, "status": status,
                      "elapsed_seconds": receipt["elapsed_seconds"]}, sort_keys=True))
    if status != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
