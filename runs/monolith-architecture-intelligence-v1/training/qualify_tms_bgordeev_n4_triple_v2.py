#!/usr/bin/env python3
"""Re-run the N=4 three-design workload check with a full sequential-result drain."""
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
TEMPLATE = TRACK / "source-expansion/tms-bgordeev-cross-pair-v1/tb_tms_bgordeev_n4_triple_match.sv"
OUT = TRACK / "source-expansion/tms-bgordeev-cross-pair-v1/shared-workload-triple-simulation-v2"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
SOURCES = [
    TMS / "rtl/topSystolicArray.sv", TMS / "rtl/systolicArray.sv", TMS / "rtl/pe.sv",
    BG / "matmul_pkg.sv", BG / "sequential_matmul.sv", BG / "matmul_controller.sv",
    BG / "systolic_array.sv", BG / "systolic_pe.sv", BG / "pe_mac.sv",
]
BG_II = TRACK / "source-expansion/bgordeev-int8-matmul-ii-outcomes-v1/result.json"
TMS_II = TRACK / "source-expansion/tms-bgordeev-cross-pair-v1/qualification-ii-sweep-v1/summary.json"
sys.path.insert(0, str(ROOT))
from monolith.real_eda import discover_toolchain  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")


def parse(tag: str, stdout: str) -> list[tuple[int, int, int, int]]:
    return [tuple(map(int, row)) for row in re.findall(
        rf"{tag}_RESULT tx=(\d+) start=(\d+) cycle=(\d+) latency=(\d+)", stdout)]


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite previous triple simulation: {OUT}")
    if json.loads(BG_II.read_text()).get("status") != "passed" or json.loads(TMS_II.read_text()).get("status") != "passed":
        raise ValueError("The independently measured safe transaction intervals must pass first")
    source_text = TEMPLATE.read_text()
    old = "repeat (3*N + 6) @(negedge clk);"
    new = "repeat (SEQ_II_CYCLES + 3*N + 6) @(negedge clk);"
    if source_text.count(old) != 1:
        raise ValueError("Triple testbench drain point changed; derive a reviewed v3 bench")
    OUT.mkdir(parents=True)
    derived_tb = OUT / "tb_tms_bgordeev_n4_triple_match_drain.sv"
    derived_tb.write_text(source_text.replace(old, new))
    verilator = discover_toolchain()["tools"].get("verilator")
    if not verilator:
        raise RuntimeError("Pinned Verilator is unavailable")
    version = subprocess.run([verilator, "--version"], check=True, text=True,
                             capture_output=True, timeout=15).stdout.strip()
    build_dir = OUT / "obj_dir"
    command = [verilator, "--binary", "--timing", "-Wno-fatal", "--top-module",
               "tb_tms_bgordeev_n4_triple_match", "--Mdir", str(build_dir),
               *map(str, SOURCES), str(derived_tb)]
    started = time.perf_counter()
    build = subprocess.run(command, cwd=OUT, text=True, capture_output=True, timeout=300)
    (OUT / "verilator.stdout").write_text(build.stdout)
    (OUT / "verilator.stderr").write_text(build.stderr)
    sim = None
    if build.returncode == 0:
        sim = subprocess.run([str(build_dir / "Vtb_tms_bgordeev_n4_triple_match")],
                             cwd=OUT, text=True, capture_output=True, timeout=90)
        (OUT / "simulation.stdout").write_text(sim.stdout)
        (OUT / "simulation.stderr").write_text(sim.stderr)
    stdout = sim.stdout if sim else ""
    results = {tag.lower(): parse(tag, stdout) for tag in ("TMS", "BG", "SEQ")}
    passed = bool(sim and sim.returncode == 0 and all(len(rows) == 8 for rows in results.values())
                  and "PASS matched triple N=4 matrices=8 input_domain=0..127" in stdout
                  and all(r[3] == 10 for r in results["tms"])
                  and all(r[3] == 11 for r in results["bg"])
                  and all(r[3] == 81 for r in results["seq"]))
    result = {
        "schema_version": "monolith-cross-source-matmul-triple-functional-comparison-v1",
        "status": "passed" if passed else "failed",
        "functional_contract": {"matrix_size": 4,
            "input_domain": "Every input element is an integer in [0,127], so TMS unsigned and Bgordeev signed 8-bit values are identical.",
            "operation": "C=A*B, 32-bit output accumulation, row-major output matrix.",
            "transaction_count": 8,
            "independent_golden_model": "One SystemVerilog 32-bit dot-product result per output cell, checked against all three candidate outputs."},
        "candidates": {
            "tms_systolic": {"candidate_id": "tms_systolic_array__topSystolicArray__N4", "transactions_verified": len(results["tms"]), "latency_cycles": [r[3] for r in results["tms"]], "input_interval_cycles": [results["tms"][i][1]-results["tms"][i-1][1] for i in range(1,len(results["tms"]))]},
            "bgordeev_systolic": {"candidate_id": "bgordeev_int8_matmul__matmul_controller__N4", "transactions_verified": len(results["bg"]), "latency_cycles": [r[3] for r in results["bg"]], "input_interval_cycles": [results["bg"][i][1]-results["bg"][i-1][1] for i in range(1,len(results["bg"]))]},
            "bgordeev_sequential": {"candidate_id": "bgordeev_int8_matmul__sequential_matmul__N4", "transactions_verified": len(results["seq"]), "latency_cycles": [r[3] for r in results["seq"]], "input_interval_cycles": [results["seq"][i][1]-results["seq"][i-1][1] for i in range(1,len(results["seq"]))]},
        },
        "schedule_basis": {"tms_systolic_cycles": 12, "bgordeev_systolic_cycles": 12,
            "bgordeev_sequential_cycles": 82,
            "safe_intervals_reference": [str(TMS_II.relative_to(ROOT)), str(BG_II.relative_to(ROOT))]},
        "source_files": [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for p in SOURCES],
        "testbench_template": {"path": str(TEMPLATE.relative_to(ROOT)), "sha256": sha(TEMPLATE)},
        "derived_testbench": {"path": str(derived_tb.relative_to(ROOT)), "sha256": sha(derived_tb),
            "change": "Drain for the measured sequential interval plus 3N+6 cycles after the last input so all eight sequential results are checked."},
        "technology_library": {"path": str(LIBERTY.relative_to(ROOT)), "sha256": sha(LIBERTY)},
        "tool": {"verilator": version, "command": command, "build_return_code": build.returncode,
            "simulation_return_code": sim.returncode if sim else None,
            "elapsed_seconds": time.perf_counter() - started},
        "proof_scope": "Finite 8-transaction checks against an independent arithmetic oracle. Each candidate also has its own bounded source-to-map receipt and Nangate45 timing receipt. This is not an all-input formal proof of the matrix specification.",
        "limitations": ["TMS and Bgordeev safe intervals were independently qualified and are replayed here.",
            "TMS has no input-ready signal; its interval is empirically checked under the named schedule.",
            "Cross-design agreement is checked only on the shared nonnegative input domain, not full signed 8-bit behavior.",
            "Timing is pre-layout; no routing, parasitics, power, or silicon measurements are claimed."],
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/qualify_tms_bgordeev_n4_triple_v2.py",
    }
    write_json(OUT / "result.json", result)
    print(json.dumps({"status": result["status"], "candidates": result["candidates"],
                      "result": str((OUT / "result.json").relative_to(ROOT))}, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
