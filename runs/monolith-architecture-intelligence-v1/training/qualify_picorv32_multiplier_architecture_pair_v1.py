#!/usr/bin/env python3
"""Qualify the pinned PicoRV32 shared and fast PCPI multiplier alternatives.

The RTL remains untouched. The testbench compares both candidates against
Python-generated RV32M results while each candidate receives its own sustained
request stream. Existing mapping and Nangate45 receipts are referenced rather
than regenerated or overwritten.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
PAIR_ROOT = TRACK / "source-expansion/picorv32-mul-source-outcomes-v1"
OUTPUT = PAIR_ROOT / "qualification-v3"
RTL = ROOT / "runs/monolith-real-1/sources/picorv32/picorv32.v"
TESTBENCH = PAIR_ROOT / "tb/multiplier_pair_tb.sv"
OUTCOME_DATA = TRACK / "dataset/multi-family-verified-source-outcomes-v2/records.jsonl"
TIMING_QUAL = TRACK / "measurements/source-sequential-timing/qualification-v1/records"
SEED = 20261123
EXPECTED_VECTORS = 512
DESIGNS = {
    "shared": "picorv32__picorv32_pcpi_mul",
    "fast": "picorv32__picorv32_pcpi_fast_mul",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def immutable_json(path: Path, value: dict) -> None:
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != payload:
            raise FileExistsError(f"Refusing to overwrite a different artifact: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(payload)
    temp.replace(path)


def signed32(value: int) -> int:
    return value - (1 << 32) if value & (1 << 31) else value


def expected_result(funct3: int, a: int, b: int) -> int:
    if funct3 == 0:
        product = a * b
        return product & 0xFFFFFFFF
    if funct3 == 1:
        product = signed32(a) * signed32(b)
    elif funct3 == 2:
        product = signed32(a) * b
    elif funct3 == 3:
        product = a * b
    else:
        raise ValueError(f"Unsupported RV32M multiply funct3={funct3}")
    return (product >> 32) & 0xFFFFFFFF


def make_vectors() -> list[tuple[int, int, int, int]]:
    rng = random.Random(SEED)
    corners = [0, 1, 2, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE,
               0xFFFFFFFF, 0xAAAAAAAA]
    vectors = []
    for funct3 in range(4):
        for a in corners:
            for b in corners:
                vectors.append((funct3, a, b, expected_result(funct3, a, b)))
        for _ in range(64):
            a = rng.getrandbits(32)
            b = rng.getrandbits(32)
            vectors.append((funct3, a, b, expected_result(funct3, a, b)))
    if len(vectors) != EXPECTED_VECTORS:
        raise AssertionError(f"Expected {EXPECTED_VECTORS} vectors, generated {len(vectors)}")
    return vectors


def read_records() -> dict[str, dict]:
    rows = [json.loads(line) for line in OUTCOME_DATA.read_text().splitlines() if line.strip()]
    by_id = {row["design_id"]: row for row in rows}
    selected = {key: by_id[value] for key, value in DESIGNS.items()}
    return selected


def read_timing_record(design_id: str) -> tuple[dict, dict]:
    qualification_path = TIMING_QUAL / f"{design_id}.json"
    qualification = json.loads(qualification_path.read_text())
    final_pass = qualification["postmap_repair"]["passes"][-1]
    timing_path = ROOT / final_pass["recheck_timing_receipt"]
    timing = json.loads(timing_path.read_text())
    return qualification, timing


def parse_summary(text: str, candidate: str) -> dict:
    match = re.search(
        rf"SUMMARY {candidate.upper()} count=(\d+) latency_sum=(\d+) "
        rf"latency_min=(\d+) latency_max=(\d+) ii_sum=(\d+) "
        rf"ii_min=(\d+) ii_max=(\d+)", text)
    if not match:
        raise RuntimeError(f"Missing {candidate} summary in simulation output")
    count, latency_sum, latency_min, latency_max, ii_sum, ii_min, ii_max = map(int, match.groups())
    interval_count = count - 1
    return {
        "transaction_count": count,
        "latency_cycles": {
            "mean": latency_sum / count,
            "minimum": latency_min,
            "maximum": latency_max,
            "sum": latency_sum,
        },
        "initiation_interval_cycles": {
            "mean": ii_sum / interval_count,
            "minimum": ii_min,
            "maximum": ii_max,
            "interval_count": interval_count,
            "sum": ii_sum,
        },
    }


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite qualification artifacts: {OUTPUT}")
    tool_root = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin"
    iverilog = tool_root / "iverilog"
    vvp = tool_root / "vvp"
    for tool in (iverilog, vvp):
        if not tool.is_file():
            raise FileNotFoundError(f"Pinned simulation tool not found: {tool}")

    rows = read_records()
    source_hashes = {row["source_file_hashes"][0]["sha256"] for row in rows.values()}
    library_hashes = {row["synthesis"]["technology_library_sha256"] for row in rows.values()}
    constraints = {key: row["timing"]["constraints"] for key, row in rows.items()}
    if len(source_hashes) != 1:
        raise ValueError("The candidate modules do not share one pinned RTL source file")
    if len(library_hashes) != 1:
        raise ValueError("The candidates use different technology libraries")
    if len({json.dumps(value, sort_keys=True) for value in constraints.values()}) != 1:
        raise ValueError("The candidates do not share identical STA constraints")
    for row in rows.values():
        if row["verification"]["status"] != "pass":
            raise ValueError(f"Mapping proof did not pass for {row['design_id']}")

    vectors = make_vectors()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    vector_path = OUTPUT / "vectors.tsv"
    vector_text = "".join(f"{op} {a:08x} {b:08x} {expected:08x}\n"
                         for op, a, b, expected in vectors)
    vector_path.write_text(vector_text)
    compile_cmd = [str(iverilog), "-g2012", "-s", "multiplier_pair_tb",
                   "-o", "multiplier_pair.vvp", str(TESTBENCH), str(RTL)]
    compile_result = subprocess.run(compile_cmd, cwd=OUTPUT, capture_output=True,
                                    text=True, timeout=120)
    (OUTPUT / "compile.stdout.log").write_text(compile_result.stdout)
    (OUTPUT / "compile.stderr.log").write_text(compile_result.stderr)
    if compile_result.returncode:
        raise RuntimeError(f"Icarus compile failed; see {OUTPUT / 'compile.stderr.log'}")
    sim_result = subprocess.run([str(vvp), "multiplier_pair.vvp"], cwd=OUTPUT,
                                capture_output=True, text=True, timeout=300)
    (OUTPUT / "simulation.stdout.log").write_text(sim_result.stdout)
    (OUTPUT / "simulation.stderr.log").write_text(sim_result.stderr)
    if sim_result.returncode or "PASS multiplier pair vectors=512" not in sim_result.stdout:
        raise RuntimeError(f"Multiplier pair simulation failed; see {OUTPUT / 'simulation.stdout.log'}")

    timing = {}
    outcomes = {}
    for key, row in rows.items():
        qualification, timing_result = read_timing_record(row["design_id"])
        if qualification.get("qualification_status") != "qualified":
            raise ValueError(f"Timing qualification missing for {row['design_id']}")
        if timing_result.get("measurement_status") != "measured":
            raise ValueError(f"Final OpenSTA measurement missing for {row['design_id']}")
        data = timing_result["verification"]["timing_data"]
        if any(float(data.get(name, 0)) != 0 for name in (
            "max_capacitance_violation_count", "max_slew_violation_count",
            "max_fanout_violation_count")):
            raise ValueError(f"Unresolved electrical timing DRC for {row['design_id']}")
        timing[key] = {
            "qualification_path": str((TIMING_QUAL / f"{row['design_id']}.json").relative_to(ROOT)),
            "qualification_sha256": sha(TIMING_QUAL / f"{row['design_id']}.json"),
            "timing_result_path": str(Path(
                qualification["postmap_repair"]["passes"][-1]["recheck_timing_receipt"]).relative_to(ROOT)),
            "constraints": timing_result["constraints"],
            "constraints_digest": timing_result["constraints_digest"],
            "library_sha256": row["synthesis"]["technology_library_sha256"],
            "minimum_period_ns": row["ppa_outcome"]["estimated_min_period_ns"],
            "operating_period_ns": row["timing"]["metrics"]["operating_period_ns"],
            "electrical_violations": {name: data.get(name) for name in (
                "max_capacitance_violation_count", "max_slew_violation_count",
                "max_fanout_violation_count")},
            "physical_parasitics": timing_result.get("constraints", {}).get("extracted_parasitics"),
        }
        outcomes[key] = {
            "design_id": row["design_id"],
            "source_family": row["source_family"],
            "source_commit": row["source_commit"],
            "license_spdx": row["license_spdx"],
            "source_file_hashes": row["source_file_hashes"],
            "graph_record_id": row["graph_record_id"],
            "architecture_fingerprint": row["graph_record_id"],
            "mapped_area_library_units_after_buffer_repair": row["ppa_outcome"]["area_library_units_after_buffer_repair"],
            "source_to_mapped_verification": row["verification"],
            "synthesis": row["synthesis"],
        }

    # Guard against an accidentally inconsistent source, mapping library, or SDC.
    if len({value["constraints_digest"] for value in timing.values()}) != 1:
        raise ValueError("Timing receipts do not share the same constraints digest")
    if len({value["library_sha256"] for value in timing.values()}) != 1:
        raise ValueError("Timing receipts do not share the same Nangate45 library")

    measured = {
        "shared": parse_summary(sim_result.stdout, "shared"),
        "fast": parse_summary(sim_result.stdout, "fast"),
    }
    for candidate in measured.values():
        if candidate["transaction_count"] != EXPECTED_VECTORS:
            raise ValueError("Simulation did not cover the expected vector count")

    with (OUTPUT / "toolchain.json").open("w") as f:
        from monolith.real_eda import discover_toolchain
        json.dump(discover_toolchain(), f, indent=2, sort_keys=True)
        f.write("\n")
    result = {
        "schema_version": "monolith-picorv32-multiplier-pair-qualification-v3",
        "status": "passed",
        "pair_id": "picorv32__pcpi_shared_vs_fast_multiplier",
        "created_on": "2026-11-23",
        "source_family": "picorv32",
        "functional_contract": {
            "contract_id": "riscv-rv32m-pcpi-mul-subset-v1",
            "description": "PCPI implementation of RV32M MUL, MULH, MULHSU, and MULHU; identical 32-bit operands and instruction encoding; exact 32-bit result semantics; valid and operands held stable until that implementation asserts ready; active-low reset applied at initialization.",
            "excluded_operations": ["DIV", "DIVU", "REM", "REMU"],
            "arithmetic_semantics": "MUL returns product[31:0]; MULH returns signed32(a)*signed32(b)[63:32]; MULHSU returns signed32(a)*unsigned32(b)[63:32]; MULHU returns unsigned32(a)*unsigned32(b)[63:32].",
            "contract_sha256": hashlib.sha256(json.dumps({
                "id": "riscv-rv32m-pcpi-mul-subset-v1",
                "operations": ["MUL", "MULH", "MULHSU", "MULHU"],
                "operand_bits": 32,
                "result_bits": 32,
                "handshake": "hold_valid_and_operands_until_ready_per_candidate",
                "reset": "assert_resetn_low_then_release_high_before_requests",
            }, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        },
        "rtl_sha256": sha(RTL),
        "testbench_sha256": sha(TESTBENCH),
        "vector_seed": SEED,
        "vector_sha256": sha(vector_path),
        "vector_count": EXPECTED_VECTORS,
        "vector_counts_by_operation": {name: sum(1 for op, *_ in vectors if op == idx)
                                       for idx, name in enumerate(("MUL", "MULH", "MULHSU", "MULHU"))},
        "simulation": {
            "engine": str(vvp),
            "compile_command": compile_cmd,
            "compile_returncode": compile_result.returncode,
            "simulation_returncode": sim_result.returncode,
            "stdout_sha256": sha(OUTPUT / "simulation.stdout.log"),
            "stderr_sha256": sha(OUTPUT / "simulation.stderr.log"),
            "claim_limit": "Finite 512-vector deterministic simulation with an independent Python RV32M oracle. Reset is exercised at initialization; this is not an unbounded formal proof of the ISA or PCPI protocol.",
        },
        "candidates": outcomes,
        "timing": timing,
        "measured_transaction_behavior": measured,
        "measurement_derivations": {
            key: {
                "mean_latency_ns": measured[key]["latency_cycles"]["mean"] * timing[key]["operating_period_ns"],
                "mean_sustained_operations_per_second": 1.0 / (
                    measured[key]["initiation_interval_cycles"]["mean"]
                    * timing[key]["operating_period_ns"] * 1e-9),
                "throughput_scope": "Derived from the measured mean start-to-start interval over 511 consecutive vector transitions and the qualified steady-state Nangate45 operating period; pre-layout estimate, not routed or silicon throughput.",
            } for key in ("shared", "fast")
        },
        "reproduction_command": "python3 runs/monolith-architecture-intelligence-v1/training/qualify_picorv32_multiplier_architecture_pair_v1.py",
        "no_rtl_or_sta_constraints_modified": True,
    }
    immutable_json(OUTPUT / "result.json", result)
    print(json.dumps({
        "status": result["status"],
        "result": str(OUTPUT / "result.json"),
        "measurements": result["measurement_derivations"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
