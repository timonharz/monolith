#!/usr/bin/env python3
"""Cross-check authentic N=4 TMS and Bgordeev matmuls on one shared workload."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
TMS = ROOT / "runs/monolith-v0.3/sources/audit-tms"
BG = ROOT / "runs/monolith-v0.3/sources/audit-bgordeev/rtl"
TB = TRACK / "source-expansion/tms-bgordeev-cross-pair-v1/tb_tms_bgordeev_n4_match.sv"
OUT = TRACK / "source-expansion/tms-bgordeev-cross-pair-v1/shared-workload-simulation-v1"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
SOURCES = [
    TMS / "rtl/topSystolicArray.sv", TMS / "rtl/systolicArray.sv", TMS / "rtl/pe.sv",
    BG / "matmul_pkg.sv", BG / "matmul_controller.sv", BG / "systolic_array.sv",
    BG / "systolic_pe.sv", BG / "pe_mac.sv",
]
sys.path.insert(0, str(ROOT))
from monolith.real_eda import discover_toolchain  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite previous cross-design run: {OUT}")
    OUT.mkdir(parents=True)
    verilator = discover_toolchain()["tools"].get("verilator")
    if not verilator:
        raise RuntimeError("Pinned Verilator is unavailable")
    version = subprocess.run([verilator, "--version"], check=True, text=True,
                             capture_output=True, timeout=15).stdout.strip()
    build_dir = OUT / "obj_dir"
    command = [verilator, "--binary", "--timing", "-Wno-fatal", "--top-module",
               "tb_tms_bgordeev_n4_match", "--Mdir", str(build_dir),
               *map(str, SOURCES), str(TB)]
    started = time.perf_counter()
    build = subprocess.run(command, cwd=OUT, text=True, capture_output=True, timeout=300)
    (OUT / "verilator.stdout").write_text(build.stdout)
    (OUT / "verilator.stderr").write_text(build.stderr)
    sim = None
    if build.returncode == 0:
        sim = subprocess.run([str(build_dir / "Vtb_tms_bgordeev_n4_match")], cwd=OUT,
                             text=True, capture_output=True, timeout=60)
        (OUT / "simulation.stdout").write_text(sim.stdout)
        (OUT / "simulation.stderr").write_text(sim.stderr)
    stdout = sim.stdout if sim else ""
    parse = lambda tag: [tuple(map(int, x)) for x in re.findall(
        rf"{tag}_RESULT tx=(\d+) start=(\d+) cycle=(\d+) latency=(\d+)", stdout)]
    tms, bg = parse("TMS"), parse("BG")
    passed = bool(sim and sim.returncode == 0 and len(tms) == 8 and len(bg) == 8
                  and "PASS matched N=4 matrices=8 interval_cycles=12 domain=0..127" in stdout
                  and all(r[3] == 10 for r in tms) and all(r[3] == 11 for r in bg)
                  and [r[1] for r in tms] == [r[1] for r in bg])
    timing_tms = TRACK / "source-expansion/tms-systolic-array-source-outcomes-v2/tms_systolic_array__topSystolicArray__N4/architecture-outcome.json"
    timing_bg = TRACK / "source-expansion/bgordeev-int8-matmul-source-outcomes-v2/bgordeev_int8_matmul__matmul_controller__N4/architecture-outcome.json"
    result = {
        "schema_version": "monolith-cross-source-matmul-functional-comparison-v1",
        "status": "passed" if passed else "failed",
        "comparison_id": "tms_n4_systolic_vs_bgordeev_n4_systolic__nonnegative_int8",
        "provenance_tier": "A_authentic_open_source_RTL",
        "functional_contract": {
            "matrix_size": 4,
            "input_domain": "Each matrix element is an integer in [0,127]. On this restricted domain, TMS unsigned 8-bit inputs and Bgordeev signed 8-bit inputs have identical values.",
            "operation": "C=A*B with 32-bit output accumulation; row-major output matrix.",
            "transaction_boundary": "One complete pair of input matrices produces one complete result matrix.",
            "TMS_protocol": "One-cycle i_validInput pulse; no ready signal. The campaign tests a 12-cycle input interval.",
            "Bgordeev_protocol": "Single start/done transaction. The campaign asserts start for one cycle at the same 12-cycle interval.",
        },
        "shared_workload_simulation": {
            "transactions": 8,
            "operand_patterns": "Deterministic, distinct matrices; all operands lie in [0,127].",
            "independent_golden_model": "SystemVerilog 32-bit matrix dot-product accumulation checked against both candidates.",
            "tms_outputs_verified": len(tms),
            "bgordeev_outputs_verified": len(bg),
            "tms_latency_cycles": [r[3] for r in tms],
            "bgordeev_latency_cycles": [r[3] for r in bg],
            "input_interval_cycles": [tms[i][1] - tms[i-1][1] for i in range(1, len(tms))],
            "output_order_and_same_input_cycles": bool(tms and bg and [r[1] for r in tms] == [r[1] for r in bg]),
        },
        "candidate_outcome_records": {
            "tms": {"path": str(timing_tms.relative_to(ROOT)), "sha256": sha(timing_tms),
                    "source_family": "tms_systolic_array", "license": "MIT", "commit": "d2eac0638b61c5f8bf4062bc636e774c61a38d8c"},
            "bgordeev": {"path": str(timing_bg.relative_to(ROOT)), "sha256": sha(timing_bg),
                         "source_family": "bgordeev_int8_matmul", "license": "MIT", "commit": "2c157ccab1daa885d7b173046803f3239d2fb53a"},
        },
        "source_files": [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for p in SOURCES],
        "testbench": {"path": str(TB.relative_to(ROOT)), "sha256": sha(TB)},
        "technology_library": {"path": str(LIBERTY.relative_to(ROOT)), "sha256": sha(LIBERTY)},
        "tool": {"verilator": version, "command": command,
                 "build_return_code": build.returncode,
                 "simulation_return_code": sim.returncode if sim else None,
                 "elapsed_seconds": time.perf_counter() - started},
        "proof_scope": "Finite 8-transaction simulation against an independent matrix multiply oracle, in addition to each source candidate's separate source-to-map and mapped-timing receipts. This is not an all-input proof of either architecture against the external specification.",
        "limitations": [
            "The shared functional contract is deliberately restricted to 7-bit nonnegative operands because the upstream input signedness differs.",
            "TMS has no input-ready signal; 12 cycles is the minimum interval tested successfully, while 11 cycles failed in the separate interval sweep. This is not an exhaustive proof of every possible valid-input schedule.",
            "Timing is Nangate45 pre-layout with no placement, routed parasitics, power, or silicon evidence.",
        ],
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/qualify_tms_bgordeev_n4_cross_pair_v1.py",
    }
    write_json(OUT / "result.json", result)
    print(json.dumps({"status": result["status"], "comparison_id": result["comparison_id"],
                      "transactions": result["shared_workload_simulation"],
                      "result": str((OUT / "result.json").relative_to(ROOT))}, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
