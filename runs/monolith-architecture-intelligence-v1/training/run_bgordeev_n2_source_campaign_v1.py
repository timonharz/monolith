#!/usr/bin/env python3
"""Run an additive N=2 same-spec campaign on pinned, unmodified Bgordeev RTL."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "runs/monolith-v0.3/sources/audit-bgordeev"
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
OUT = TRACK / "source-expansion/bgordeev-int8-matmul-n2-source-pair-v1"
UPSTREAM_TB = SOURCE / "tb/tb_matmul_top.sv"
RTL = tuple(sorted((SOURCE / "rtl").glob("*.sv")))
PINNED_COMMIT = "2c157ccab1daa885d7b173046803f3239d2fb53a"

sys.path.insert(0, str(ROOT))
from monolith.real_eda import discover_toolchain  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def signed(byte: int) -> int:
    return byte if byte < 128 else byte - 256


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite an existing campaign: {OUT}")
    manifest_path = SOURCE / "audit-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("repository") != "https://github.com/bgordeev/int8-systolic-matmul-fpga"
            or manifest.get("commit") != PINNED_COMMIT or manifest.get("license") != "MIT"
            or manifest.get("augmentation") is not False):
        raise ValueError("Pinned upstream source manifest differs")
    entries = {item["relative_path"]: item["sha256"] for item in manifest["source_files"]}
    pinned = [*RTL, UPSTREAM_TB, SOURCE / "LICENSE"]
    for path in pinned:
        relative = path.relative_to(SOURCE).as_posix()
        if entries.get(relative) != sha(path):
            raise ValueError(f"Pinned source hash differs: {relative}")

    original = UPSTREAM_TB.read_text()
    count_change = "localparam int N          = 4;"
    declaration = "  int seq_cycles, sys_cycles;"
    start = "  initial begin\n    // Waveform dump."
    if any(original.count(marker) != 1 for marker in (count_change, declaration, start)):
        raise ValueError("Pinned testbench derivation markers differ")
    derived = original.replace(count_change, "localparam int N          = 2;", 1)
    derived = derived.replace(
        declaration,
        declaration + "\n  int unsigned deterministic_seed, random_seed_sink;", 1)
    derived = derived.replace(
        start,
        "  initial begin\n"
        "    deterministic_seed = 32'h4d4f4e4f;\n"
        "    random_seed_sink = $urandom(deterministic_seed);\n"
        "    // Waveform dump.", 1)

    OUT.mkdir(parents=True)
    tb = OUT / "tb_matmul_top_n2_deterministic.sv"
    tb.write_text(derived)
    vectors = OUT / "vectors"
    vectors.mkdir()
    a_bytes = [0x80, 0x07, 0x17, 0xF7]
    b_bytes = [0x05, 0xFD, 0xF4, 0x7F]
    expected = [
        sum(signed(a_bytes[i * 2 + k]) * signed(b_bytes[k * 2 + j]) for k in range(2))
        for i in range(2) for j in range(2)
    ]
    (vectors / "A_matrix.hex").write_text("".join(f"{v:02x}\n" for v in a_bytes))
    (vectors / "B_matrix.hex").write_text("".join(f"{v:02x}\n" for v in b_bytes))
    (vectors / "C_expected.hex").write_text("".join(f"{v & 0xFFFFFFFF:08x}\n" for v in expected))

    tools = discover_toolchain()["tools"]
    binary = OUT / "sim.vvp"
    build_cmd = [tools["iverilog"], "-g2012", "-s", "tb_matmul_top", "-o", str(binary),
                 *map(str, RTL), str(tb)]
    started = time.monotonic()
    build = subprocess.run(build_cmd, cwd=OUT, capture_output=True, text=True, timeout=120)
    (OUT / "iverilog.stdout").write_text(build.stdout)
    (OUT / "iverilog.stderr").write_text(build.stderr)
    if build.returncode:
        raise RuntimeError(f"Icarus build failed: {build.stderr[-1500:]}")
    run = subprocess.run([tools["vvp"], str(binary)], cwd=OUT,
                         capture_output=True, text=True, timeout=120)
    (OUT / "simulation.stdout").write_text(run.stdout)
    (OUT / "simulation.stderr").write_text(run.stderr)
    tally = re.search(r"tb_matmul_top: (\d+) passed, (\d+) failed", run.stdout)
    latencies = re.search(
        r"Latency, hex test: sequential = (\d+) cycles, systolic = (\d+) cycles", run.stdout)
    hw = vectors / "C_hw_out.hex"
    hw_values = [int(line, 16) for line in hw.read_text().splitlines()] if hw.exists() else []
    oracle_pass = hw_values == [value & 0xFFFFFFFF for value in expected]
    passed = (run.returncode == 0 and tally is not None and tally.groups() == ("14", "0")
              and latencies is not None and oracle_pass and "ALL TESTS PASS" in run.stdout)
    receipt = {
        "schema_version": "monolith-bgordeev-n2-source-campaign-v1",
        "status": "passed" if passed else "failed",
        "source": {"repository": manifest["repository"], "commit": PINNED_COMMIT,
                   "license": "MIT", "manifest": ref(manifest_path),
                   "rtl": [ref(path) for path in RTL], "upstream_testbench": ref(UPSTREAM_TB)},
        "derivation": {"testbench": ref(tb),
                       "changes": ["MATRIX_SIZE test parameter 4 -> 2", "deterministic RNG seed"],
                       "vectors": {name: ref(vectors / name)
                                   for name in ("A_matrix.hex", "B_matrix.hex", "C_expected.hex")},
                       "operands": {"A_row_major_signed": list(map(signed, a_bytes)),
                                    "B_row_major_signed": list(map(signed, b_bytes))},
                       "expected_C_row_major_signed": expected},
        "functional_contract": "Two by two signed INT8 matrix multiplication with INT32 accumulation, single start/done, row-major result; both original RTL engines must agree with the independent oracle.",
        "build_command": build_cmd,
        "simulator_command": [tools["vvp"], str(binary)],
        "simulation_test_count": int(tally.group(1)) if tally else None,
        "simulation_failed_count": int(tally.group(2)) if tally else None,
        "latency_cycles": {"sequential": int(latencies.group(1)) if latencies else None,
                           "systolic": int(latencies.group(2)) if latencies else None},
        "independent_hex_oracle_pass": oracle_pass,
        "hex_actual_C_row_major_signed": [v if v < 2**31 else v - 2**32 for v in hw_values],
        "simulation_log": ref(OUT / "simulation.stdout"),
        "elapsed_seconds": time.monotonic() - started,
        "limitations": ["Finite upstream-derived simulation and four-element hex oracle; no formal source specification proof in this receipt.",
                        "N=2 is a separate task from the frozen N=4 campaign and must remain in the same family leakage group."],
    }
    (OUT / "source-campaign.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("status", "simulation_test_count", "simulation_failed_count", "latency_cycles", "independent_hex_oracle_pass", "elapsed_seconds")}, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
