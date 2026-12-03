#!/usr/bin/env python3
"""Boundedly prove each authentic FIFO source against its Nangate45 mapping."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
TREE = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/upstream/cva6-v5.3.0"
YOSYS = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/yosys"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
DESIGNS = {
    "generic": ("pulp_generic_fifo_32x8", TREE / "vendor/pulp-platform/common_cells/src/deprecated/generic_fifo.sv", RUN / "generic_wrapper.sv"),
    "v3": ("pulp_fifo_v3_32x8", TREE / "vendor/pulp-platform/common_cells/src/fifo_v3.sv", RUN / "v3_wrapper.sv"),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(DESIGNS))
    args = parser.parse_args()
    top, source, wrapper = DESIGNS[args.candidate]
    out = RUN / "candidates" / args.candidate / "source-to-map-v1"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    synthesis_path = RUN / "candidates" / args.candidate / "synthesis/result.json"
    synthesis = json.loads(synthesis_path.read_text())
    assert synthesis["status"] == "complete"
    mapped = Path(synthesis["mapped_verilog"])
    if not mapped.is_absolute():
        mapped = ROOT / mapped
    out.mkdir(parents=True)
    (out / "sources.f").write_text(f'"{source}"\n"{wrapper}"\n')
    script = out / "proof.ys"
    script.write_text("\n".join([
        "design -reset",
        "read_slang -top " + top + " -D PULP_FPGA_EMUL=1 -D SYNTHESIS=1 -F sources.f",
        "hierarchy -check -top " + top,
        "flatten", "proc", "opt", "memory_map", "opt",
        "rename " + top + " monolith_gold", "design -stash gold",
        "design -reset", f'read_liberty -ignore_miss_func "{LIBERTY}"',
        f'read_verilog "{mapped}"', "hierarchy -check -top " + top,
        "flatten", "proc", "opt", "rename " + top + " monolith_gate",
        "design -stash gate", "design -reset",
        "design -copy-from gold monolith_gold", "design -copy-from gate monolith_gate",
        "miter -equiv -make_assert monolith_gold monolith_gate monolith_equiv",
        "hierarchy -check -top monolith_equiv", "flatten", "proc", "opt",
        "async2sync", "opt", "sat -seq 3 -prove-asserts -set-init-zero -verify",
        "stat", "",
    ]))
    started = time.monotonic()
    try:
        done = subprocess.run([str(YOSYS), "-Q", "-T", "-l", "yosys.log", "-s", "proof.ys"],
                              cwd=out, capture_output=True, text=True, timeout=180)
        (out / "stdout.log").write_text(done.stdout)
        (out / "stderr.log").write_text(done.stderr)
        returncode = done.returncode
        status = "pass" if returncode == 0 and "SAT proof finished - no model found" in done.stdout else "fail_or_error"
    except subprocess.TimeoutExpired as exc:
        (out / "stdout.log").write_bytes(exc.stdout or b"")
        (out / "stderr.log").write_bytes(exc.stderr or b"")
        returncode, status = None, "timeout"
    receipt = {"protocol": "monolith-pulp-fifo-source-to-nangate45-bounded-v1",
               "candidate": args.candidate, "status": status, "returncode": returncode,
               "elapsed_seconds": round(time.monotonic() - started, 3),
               "proof_scope": "Three-cycle source-to-original-mapped output miter with zero initial state and arbitrary inputs. This bounded mapping-fidelity check covers a push and subsequent visible read but not unbounded FIFO behavior.",
               "source_files": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for p in (source, wrapper)],
               "mapped_netlist": {"path": mapped.relative_to(ROOT).as_posix(), "sha256": sha(mapped)},
               "liberty_sha256": sha(LIBERTY), "proof_script_sha256": sha(script),
               "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_mapping_proof.py " + args.candidate}
    (out / "result.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("candidate", "status", "elapsed_seconds", "returncode")}, sort_keys=True))


if __name__ == "__main__":
    main()
