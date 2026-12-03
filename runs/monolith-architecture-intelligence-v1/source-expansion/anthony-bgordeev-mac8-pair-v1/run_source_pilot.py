#!/usr/bin/env python3
"""Pin and qualify two authentic modulo-256 running MAC architectures."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
TOOL_ROOT = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin"
ANTHONY_BASE = ROOT / "runs/monolith-v0.3/sources/audit-anthony"
BGORDEEV_BASE = ROOT / "runs/monolith-v0.3/sources/audit-bgordeev"
DESIGNS = {
    "anthony": {"base": ANTHONY_BASE, "rtl": ANTHONY_BASE / "src/mac.sv",
                "wrapper": RUN / "anthony_wrapper.sv", "top": "anthony_mac8_spec"},
    "bgordeev": {"base": BGORDEEV_BASE, "rtl": BGORDEEV_BASE / "rtl/pe_mac.sv",
                 "wrapper": RUN / "bgordeev_wrapper.sv", "top": "bgordeev_mac8_spec"},
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def save(path: Path, payload: dict) -> None:
    body = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != body:
            raise FileExistsError(f"Refusing changed receipt: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)


def pin() -> dict:
    families = {}
    for name, spec in DESIGNS.items():
        upstream = spec["base"] / "audit-manifest.json"
        record = json.loads(upstream.read_text())
        by_path = {Path(item["path"]).resolve(): item for item in record["source_files"]}
        for path in (spec["rtl"], spec["base"] / "LICENSE"):
            entry = by_path[path.resolve()]
            if sha(path) != entry["sha256"]:
                raise ValueError(f"Pinned source changed: {path}")
        if record["license"] != "MIT" or "MIT License" not in (spec["base"] / "LICENSE").read_text():
            raise ValueError(f"License gate failed for {name}")
        families[name] = {"repository": record["repository"], "commit": record["commit"],
                          "license_spdx": "MIT", "original_rtl": ref(spec["rtl"]),
                          "license": ref(spec["base"] / "LICENSE"), "upstream_manifest": ref(upstream),
                          "adapter": ref(spec["wrapper"])}
    manifest = {"schema_version": "monolith-authentic-mac8-source-pins-v1",
                "status": "pinned_unqualified", "families": families,
                "functional_contract": {
                    "operation": "running sum of a*b modulo 256 after each accepted pair",
                    "operand_domain": "all 8-bit patterns; low product bits are signedness-independent",
                    "result_width_bits": 8,
                    "acceptance": "rising edge with req_valid_i and req_ready_o high",
                    "response": "one ordered resp_valid_o indication for each acceptance; latency may vary",
                    "reset": "active-low reset held through at least one rising edge; flushes pending work and sum"},
                "known_upstream_issue": "Anthony mac accum_valid_o is undriven; adapter uses the driven a_valid_o and b_valid_o completion outputs. Original RTL is unchanged.",
                "testbench": ref(RUN / "behavior_tb.sv"), "formal_spec": ref(RUN / "formal_spec.sv")}
    save(RUN / "source-manifest.json", manifest)
    return manifest


def source_sim() -> dict:
    pin()
    out = RUN / "source-sim-v2"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite simulation {out}")
    out.mkdir()
    files = [spec["rtl"] for spec in DESIGNS.values()] + [spec["wrapper"] for spec in DESIGNS.values()] + [RUN / "behavior_tb.sv"]
    obj = out / "obj_dir"
    cmd = [str(TOOL_ROOT / "verilator"), "--binary", "--timing", "-j", "4", "-Wno-fatal",
           "--top-module", "mac8_pair_tb", "--Mdir", str(obj), "-o", "sim.bin", *map(str, files)]
    env = os.environ.copy()
    env["PATH"] = str(ROOT / ".venv/bin") + os.pathsep + env.get("PATH", "")
    start = time.monotonic()
    comp = subprocess.run(cmd, cwd=out, env=env, capture_output=True, text=True, timeout=180)
    (out / "compile.log").write_text(comp.stdout + comp.stderr)
    sim = None
    if comp.returncode == 0:
        sim = subprocess.run([str(obj / "sim.bin")], cwd=out, capture_output=True, text=True, timeout=30)
    (out / "simulation.log").write_text((sim.stdout + sim.stderr) if sim else "compile failed\n")
    fields = dict(re.findall(r"(\w+)=(\d+)", sim.stdout.split("MAC8_RESULT", 1)[-1].split("\n", 1)[0])) if sim else {}
    metrics = {k: int(v) for k, v in fields.items()}
    passed = (sim is not None and sim.returncode == 0 and metrics.get("errors") == 0
              and metrics.get("anthony_accepted") == metrics.get("anthony_retired") == 128
              and metrics.get("bgordeev_accepted") == metrics.get("bgordeev_retired") == 128
              and metrics.get("pre_reset_accepts", 0) > 0 and metrics.get("reset_cycles") == 4
              and "Fatal" not in sim.stdout)
    receipt = {"schema_version": "monolith-authentic-mac8-source-sim-v2",
               "status": "pass" if passed else "fail", "metrics": metrics,
               "scope": "128 ordered transactions per candidate after an in-flight reset, plus pre-reset traffic; deterministic 8-bit operands including edge patterns; independent modulo-256 oracle; finite simulation only.",
               "source_files": [ref(p) for p in files], "compile_command": cmd,
               "compile_returncode": comp.returncode, "simulation_returncode": sim.returncode if sim else None,
               "compile_log": ref(out / "compile.log"), "simulation_log": ref(out / "simulation.log"),
               "elapsed_seconds": round(time.monotonic() - start, 3)}
    save(out / "result.json", receipt)
    return receipt


def formal(candidate: str) -> dict:
    pin()
    spec = DESIGNS[candidate]
    out = RUN / "candidates" / candidate / "source-to-spec-v1"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite proof attempt {out}")
    out.mkdir(parents=True)
    sources = [spec["rtl"], spec["wrapper"], RUN / "formal_spec.sv"]
    script = out / "proof.ys"
    script.write_text("\n".join([
        "read_slang -top " + spec["top"] + " " + " ".join(map(str, sources)),
        "hierarchy -check -top " + spec["top"],
        "prep -top " + spec["top"] + " -flatten", "memory_map", "async2sync", "opt", "chformal -lower",
        "sat -seq 16 -set-init-zero -set reset_n 1 -set-at 1 reset_n 0 -prove-asserts -verify",
        "stat", "",
    ]))
    start = time.monotonic()
    try:
        done = subprocess.run([str(TOOL_ROOT / "yosys"), "-Q", "-T", "-s", str(script)],
                              cwd=out, capture_output=True, text=True, timeout=180)
        stdout, stderr, code = done.stdout, done.stderr, done.returncode
        status = "pass" if code == 0 and "SUCCESS!" in stdout else "fail"
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        code, status = None, "timeout"
    (out / "yosys.log").write_text(stdout + stderr)
    receipt = {"schema_version": "monolith-authentic-mac8-source-to-spec-bmc-v1",
               "candidate": candidate, "status": status, "returncode": code,
               "scope": "Initialized 16-cycle bounded SAT of arbitrary 8-bit operands and request-valid patterns against an independent ordered running-sum monitor. One reset edge is forced at cycle one. This is not unbounded proof.",
               "source_files": [ref(p) for p in sources], "proof_script": ref(script),
               "proof_log": ref(out / "yosys.log"), "elapsed_seconds": round(time.monotonic() - start, 3),
               "log_tail": (stdout + stderr)[-1000:]}
    save(out / "result.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pin", "source-sim", "formal"))
    parser.add_argument("--candidate", choices=sorted(DESIGNS))
    args = parser.parse_args()
    if args.stage == "formal" and args.candidate is None:
        parser.error("--candidate required for formal")
    result = pin() if args.stage == "pin" else source_sim() if args.stage == "source-sim" else formal(args.candidate)
    print(json.dumps({k: result.get(k) for k in ("status", "candidate", "metrics", "elapsed_seconds", "log_tail") if k in result}, sort_keys=True))


if __name__ == "__main__":
    main()
