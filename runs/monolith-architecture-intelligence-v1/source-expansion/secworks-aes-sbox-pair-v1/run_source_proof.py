#!/usr/bin/env python3
"""Pin and formally compare two unedited Secworks AES S-box architectures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
TOOL_ROOT = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin"
MASTER = ROOT / "runs/monolith-real-1/sources/aes/src/rtl/aes_sbox.v"
MASTER_LICENSE = ROOT / "runs/monolith-real-1/sources/aes/LICENSE"
CMT_REPO = RUN / "upstream-cmt"
CMT = CMT_REPO / "src/rtl/aes_sbox.v"
CMT_LICENSE = CMT_REPO / "LICENSE"
OUT = RUN / "source-proof-v1"
MASTER_COMMIT = "80dc4718e1dcbbdb4b0dd1bdb393d8f7b98981dc"
CMT_COMMIT = "3269e993723a6e9567f8b082acba36e4c1f7de22"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def save(path: Path, payload: dict) -> None:
    body = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != body:
            raise FileExistsError(f"Refusing changed receipt: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)


def check_sources() -> dict:
    manifest = json.loads((ROOT / "runs/monolith-real-1/sources/manifest.json").read_text())
    source = next(item for item in manifest["sources"] if item["family"] == "aes")
    if source["commit"] != MASTER_COMMIT or source["license_spdx"] != "BSD-2-Clause":
        raise ValueError("Pinned AES master provenance changed")
    pinned = next(item for item in source["source_files"]
                  if item["relative_path"] == "src/rtl/aes_sbox.v")
    if pinned["sha256"] != sha(MASTER):
        raise ValueError("Pinned AES ROM S-box bytes changed")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=CMT_REPO,
                          capture_output=True, text=True, check=True).stdout.strip()
    if head != CMT_COMMIT:
        raise ValueError(f"CMT branch moved from its audited commit: {head}")
    changed = subprocess.run(["git", "status", "--porcelain"], cwd=CMT_REPO,
                             capture_output=True, text=True, check=True).stdout.strip()
    if changed:
        raise ValueError("CMT upstream checkout has local edits")
    if "BSD" not in source["license_spdx"] or "Redistribution and use" not in CMT_LICENSE.read_text():
        raise ValueError("CMT license cannot be established")
    return {"schema_version": "monolith-secworks-aes-sbox-source-pins-v1",
            "repository": "https://github.com/secworks/aes",
            "license_spdx": "BSD-2-Clause", "functional_contract": "AES forward S-box on each byte of a 32-bit word, all possible input words",
            "candidates": {
                "rom": {"commit": MASTER_COMMIT, "rtl": ref(MASTER), "license": ref(MASTER_LICENSE),
                        "upstream_url": f"https://github.com/secworks/aes/blob/{MASTER_COMMIT}/src/rtl/aes_sbox.v"},
                "cmt": {"commit": CMT_COMMIT, "rtl": ref(CMT), "license": ref(CMT_LICENSE),
                        "upstream_url": f"https://github.com/secworks/aes/blob/{CMT_COMMIT}/src/rtl/aes_sbox.v"}}}


def gf_mul(a: int, b: int) -> int:
    result = 0
    for _ in range(8):
        if b & 1:
            result ^= a
        a = ((a << 1) ^ (0x1B if a & 0x80 else 0)) & 255
        b >>= 1
    return result


def gf_pow(value: int, exponent: int) -> int:
    result = 1
    while exponent:
        if exponent & 1:
            result = gf_mul(result, value)
        value = gf_mul(value, value)
        exponent >>= 1
    return result


def sbox(value: int) -> int:
    inverse = gf_pow(value, 254) if value else 0
    affine = inverse ^ 0x63
    for shift in range(1, 5):
        affine ^= ((inverse << shift) | (inverse >> (8 - shift))) & 255
    return affine


def renamed(source: Path, new_name: str, target: Path) -> None:
    body = source.read_text()
    changed, count = re.subn(r"(?m)^module\s+aes_sbox\b", f"module {new_name}", body, count=1)
    if count != 1:
        raise ValueError(f"Expected exactly one AES S-box module: {source}")
    target.write_text(changed)


def oracle_module(path: Path) -> None:
    values = [sbox(value) for value in range(256)]
    if (values[0], values[0x53], values[0xFF]) != (0x63, 0xED, 0x16) or len(set(values)) != 256:
        raise ValueError("Independent GF(2^8) oracle failed AES known-answer checks")
    lines = ["module aes_sbox_oracle(input wire [31:0] sboxw, output wire [31:0] new_sboxw);",
             "  function [7:0] substitute;", "    input [7:0] value;", "    begin", "      case (value)"]
    lines += [f"        8'h{x:02x}: substitute = 8'h{y:02x};" for x, y in enumerate(values)]
    lines += ["        default: substitute = 8'hxx;", "      endcase", "    end", "  endfunction"]
    for high in (31, 23, 15, 7):
        lines.append(f"  assign new_sboxw[{high}:{high-7}] = substitute(sboxw[{high}:{high-7}]);")
    lines += ["endmodule", ""]
    path.write_text("\n".join(lines))
    (path.parent / "oracle-table.hex").write_text("".join(f"{value:02x}\n" for value in values))


def prove(name: str, gold: Path, gate: Path) -> dict:
    run = OUT / name
    run.mkdir()
    script = run / "proof.ys"
    script.write_text(
        f"read_verilog -sv {gold} {gate}\n"
        "miter -equiv -make_assert " +
        ("aes_sbox_oracle aes_sbox_rom" if name == "rom-to-oracle" else
         "aes_sbox_oracle aes_sbox_cmt" if name == "cmt-to-oracle" else
         "aes_sbox_rom aes_sbox_cmt") + " aes_sbox_miter\n"
        "hierarchy -check -top aes_sbox_miter\nproc\nflatten\nmemory_map\nopt\n"
        "sat -prove-asserts -verify -show-inputs -show-outputs\nstat\n")
    started = time.monotonic()
    try:
        proc = subprocess.run([str(TOOL_ROOT / "yosys"), "-Q", "-T", "-s", str(script)],
                              cwd=run, capture_output=True, text=True, timeout=180)
        stdout, stderr, code = proc.stdout, proc.stderr, proc.returncode
        status = "pass" if code == 0 and "SUCCESS!" in stdout else "fail"
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        code, status = None, "timeout"
    (run / "yosys.log").write_text(stdout + stderr)
    result = {"schema_version": "monolith-secworks-aes-sbox-combinational-proof-v1",
              "name": name, "status": status, "returncode": code,
              "source_files": [ref(gold), ref(gate)], "script": ref(script),
              "log": ref(run / "yosys.log"), "elapsed_seconds": round(time.monotonic() - started, 3),
              "method": "Yosys combinational 32-bit arbitrary-input output miter; source RTL compared to an independently computed AES GF inverse and affine-transform table or to the other pinned source. All four byte lanes checked symbolically.",
              "scope": "Exact combinational S-box equivalence, not a sequential AES-core or side-channel security claim.",
              "log_tail": (stdout + stderr)[-1000:]}
    save(run / "result.json", result)
    return result


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite source proof: {OUT}")
    pins = check_sources()
    OUT.mkdir()
    save(OUT / "source-pins.json", pins)
    rom, cmt, oracle = (OUT / name for name in ("aes_sbox_rom.v", "aes_sbox_cmt.v", "aes_sbox_oracle.v"))
    renamed(MASTER, "aes_sbox_rom", rom)
    renamed(CMT, "aes_sbox_cmt", cmt)
    oracle_module(oracle)
    results = [prove("rom-to-oracle", oracle, rom),
               prove("cmt-to-oracle", oracle, cmt),
               prove("rom-to-cmt", rom, cmt)]
    passed = all(result["status"] == "pass" for result in results)
    summary = {"schema_version": "monolith-secworks-aes-sbox-source-proof-campaign-v1",
               "status": "pass" if passed else "incomplete",
               "source_pins": ref(OUT / "source-pins.json"),
               "independent_oracle": ref(oracle),
               "oracle_table": ref(OUT / "oracle-table.hex"),
               "proofs": [ref(OUT / result["name"] / "result.json") for result in results],
               "results": {result["name"]: result["status"] for result in results},
               "claim_limit": "Two unedited branches of the same upstream AES project. No mapped hardware measurement or training admission follows from source correctness alone."}
    save(OUT / "result.json", summary)
    print(json.dumps({"status": summary["status"], "results": summary["results"]}, sort_keys=True))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
