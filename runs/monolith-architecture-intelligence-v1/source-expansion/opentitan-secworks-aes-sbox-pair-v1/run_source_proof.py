#!/usr/bin/env python3
"""Pin and prove two unmodified OpenTitan AES S-box architectures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
UPSTREAM = RUN / "upstream-opentitan"
TOOL_ROOT = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin"
OUT = RUN / "source-proof-v1"
COMMIT = "acab18c95641d226623d19aae7102238fdc04d9f"
ORACLE = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/secworks-aes-sbox-pair-v1/source-proof-v1/aes_sbox_oracle.v"
ORACLE_TABLE = ORACLE.parent / "oracle-table.hex"

PINNED = {
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "hw/ip/prim/rtl/prim_util_pkg.sv": "12ec73502dc8115cf1e6051f10cba6fc73259f066581722d9d895d1e634676b2",
    "hw/ip/aes/rtl/aes_reg_pkg.sv": "8ce3d7a143b66dea08dae7a58ca0bfa77f508b1c325034cb9aa1986813630bc0",
    "hw/ip/aes/rtl/aes_pkg.sv": "6eb2b0450eb3def9064146425f38d56e4953484ad09853d2bf148ce2472010df",
    "hw/ip/aes/rtl/aes_sbox_canright_pkg.sv": "d219ccc068f6b5082a08bd49e744e1ad7b0f0b6732226280afa325fdd051cd8e",
    "hw/ip/aes/rtl/aes_sbox_canright.sv": "547672776957389bed22fba0db2ae83fb5652080db05d7a12f030ef0570aa02c",
    "hw/ip/aes/rtl/aes_sbox_lut.sv": "f13d9aee88a8bce94221a5efd9b8a4f08feaac6a674ba8ef97cba1f9fdecba81",
}
PACKAGE_FILES = [
    "hw/ip/prim/rtl/prim_util_pkg.sv",
    "hw/ip/aes/rtl/aes_reg_pkg.sv",
    "hw/ip/aes/rtl/aes_pkg.sv",
    "hw/ip/aes/rtl/aes_sbox_canright_pkg.sv",
]
SBOX_FILES = {
    "canright": "hw/ip/aes/rtl/aes_sbox_canright.sv",
    "lut": "hw/ip/aes/rtl/aes_sbox_lut.sv",
}
TOPS = {name: f"opentitan_aes_sbox_{name}32" for name in SBOX_FILES}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def save(path: Path, payload: dict) -> None:
    body = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != body:
            raise FileExistsError(f"Refusing changed receipt: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)


def check_sources() -> dict:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=UPSTREAM,
                          capture_output=True, text=True, check=True).stdout.strip()
    if head != COMMIT:
        raise ValueError(f"OpenTitan checkout moved: {head}")
    status = subprocess.run(["git", "status", "--porcelain"], cwd=UPSTREAM,
                            capture_output=True, text=True, check=True).stdout.strip()
    if status:
        raise ValueError("Pinned upstream checkout has local edits")
    for relative, expected in PINNED.items():
        if sha(UPSTREAM / relative) != expected:
            raise ValueError(f"Pinned upstream source changed: {relative}")
    if "Apache License" not in (UPSTREAM / "LICENSE").read_text():
        raise ValueError("OpenTitan Apache-2.0 license missing")
    if sha(ORACLE_TABLE) != "40f17fbbde65f832529d6096b0501bc603c838cc08a4cb5deeadfe28d74c092c":
        raise ValueError("Independent AES GF oracle table changed")
    if len(ORACLE_TABLE.read_text().splitlines()) != 256:
        raise ValueError("Independent AES GF oracle table is incomplete")
    return {
        "schema_version": "monolith-opentitan-aes-sbox-source-pins-v1",
        "repository": "https://github.com/lowRISC/opentitan",
        "commit": COMMIT,
        "license_spdx": "Apache-2.0",
        "source_files": [ref(UPSTREAM / relative) for relative in PINNED],
        "adapter": ref(RUN / "four_lane_adapters.sv"),
        "oracle": ref(ORACLE),
        "oracle_table": ref(ORACLE_TABLE),
        "contract": "Four parallel forward AES byte substitutions on all 32-bit input words; combinational, no clock or throughput metric.",
        "adapter_scope": "Research-only wiring: four unmodified OpenTitan 8-bit modules per candidate, each with CIPH_FWD fixed at the input. No RTL function or algorithm is changed.",
    }


def source_files(candidate: str) -> list[Path]:
    return [UPSTREAM / relative for relative in PACKAGE_FILES] + [
        UPSTREAM / SBOX_FILES[candidate], RUN / "four_lane_adapters.sv"]


def prove(candidate: str) -> dict:
    out = OUT / candidate
    out.mkdir()
    top = TOPS[candidate]
    (out / "sources.f").write_text("--top\n" + top + "\n" +
                                    "\n".join(map(str, source_files(candidate))) + "\n")
    (out / "proof.ys").write_text(
        f"read_slang -F sources.f\nread_verilog -sv {ORACLE}\n"
        f"miter -equiv -make_assert aes_sbox_oracle {top} aes_sbox_miter\n"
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
    result = {
        "schema_version": "monolith-opentitan-aes-sbox-source-to-oracle-v1",
        "candidate": candidate,
        "status": status,
        "source_files": [ref(path) for path in source_files(candidate)],
        "independent_oracle": ref(ORACLE),
        "script": ref(out / "proof.ys"),
        "filelist": ref(out / "sources.f"),
        "log": ref(out / "yosys.log"),
        "returncode": code,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "method": "Yosys Slang elaboration of unmodified upstream RTL plus four-lane CIPH_FWD adapter; exact SAT miter against an independently computed AES finite-field oracle for arbitrary 32-bit inputs.",
        "scope": "Forward four-byte combinational S-box only; no inverse operation, full core, sequential, power, or side-channel claim.",
        "log_tail": output[-1000:],
    }
    save(out / "result.json", result)
    return result


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite source proof campaign: {OUT}")
    pins = check_sources()
    OUT.mkdir()
    save(OUT / "source-pins.json", pins)
    results = {candidate: prove(candidate) for candidate in SBOX_FILES}
    status = "pass" if all(result["status"] == "pass" for result in results.values()) else "incomplete"
    save(OUT / "result.json", {
        "schema_version": "monolith-opentitan-aes-sbox-source-proof-campaign-v1",
        "status": status,
        "source_pins": ref(OUT / "source-pins.json"),
        "results": {candidate: result["status"] for candidate, result in results.items()},
        "proofs": {candidate: ref(OUT / candidate / "result.json") for candidate in results},
        "claim_limit": "Two unmodified OpenTitan 8-bit S-box modules proven under one explicit four-lane forward adapter. Mapping, electrical timing, and dataset admission require separate receipts.",
    })
    print(json.dumps({"status": status, "proofs": {k: v["status"] for k, v in results.items()}}, sort_keys=True))
    if status != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
