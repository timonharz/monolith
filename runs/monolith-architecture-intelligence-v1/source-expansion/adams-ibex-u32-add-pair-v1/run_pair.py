#!/usr/bin/env python3
"""Qualify an authentic cross-family 32-bit addition comparison.

The wrappers provide one shared registered request/response contract. The
upstream ADAMS Bridge adder and Ibex ALU are left unchanged. All jobs and
receipts are additive under this run directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from monolith.real_eda import elaborate_rtl, discover_toolchain  # noqa: E402
from monolith.architecture_eda import synthesize_architecture  # noqa: E402
from monolith.architecture_timing import run_sequential_timing  # noqa: E402
from monolith.nangate45_netlist_equivalence import prove_equivalent_async2sync  # noqa: E402

RUN = Path(__file__).resolve().parent
RECORDS = RUN / "records"
ADAMS_ROOT = ROOT / "runs/monolith-public-allocation-corpus-v2/sources/adams"
ADAMS_TREE = ROOT / "runs/monolith-public-allocation-corpus-v2/upstream-metadata/adams/tree.json"
IBEX_ROOT = ROOT / "runs/monolith-real-1/sources/ibex"
IBEX_TREE = ROOT / "runs/monolith-real-1/sources/ibex-upstream-tree.json"
IBEX_MANIFEST = ROOT / "runs/monolith-real-1/sources/manifest.json"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
TOP = "adder_top"

ADAMS_FILES = [ADAMS_ROOT / "src/abr_libs/rtl/abr_adder.sv"]
IBEX_FILES = [
    IBEX_ROOT / "rtl/ibex_pkg.sv",
    IBEX_ROOT / "rtl/ibex_cheriot_pkg.sv",
    IBEX_ROOT / "rtl/ibex_alu.sv",
]
WRAPPERS = {
    "adams": RUN / "candidate/adams/add32_top.sv",
    "ibex": RUN / "candidate/ibex/add32_top.sv",
}
FORMAL_OUT = RECORDS / "formal/arithmetic-equivalence-attempt-02"
INCLUDE_DIRS = [
    IBEX_ROOT / "vendor/lowrisc_ip/ip/prim/rtl",
    IBEX_ROOT / "vendor/lowrisc_ip/dv/sv/dv_utils",
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def artifact(path: Path) -> dict:
    return {"path": str(path.resolve().relative_to(ROOT)), "sha256": sha(path)}


def liberty_area(cell_name: str) -> float:
    text = LIBERTY.read_text(errors="replace")
    match = re.search(r"cell\s*\(\s*" + re.escape(cell_name) + r"\s*\)\s*\{(.*?)(?=\n\s*cell\s*\(|\Z)", text, re.S)
    if not match:
        raise ValueError(f"Liberty cell not found: {cell_name}")
    area = re.search(r"\barea\s*:\s*([0-9.]+)\s*;", match.group(1))
    if not area:
        raise ValueError(f"Liberty area not found for {cell_name}")
    return float(area.group(1))


def repair_input_hold_path(mapped: Path, timing: dict, output: Path, receipt_path: Path) -> dict:
    """Add two delay buffers only to the OpenSTA-reported input-to-register hold path."""
    log_path = Path(timing["reference"]["log_path"])
    log = log_path.read_text(errors="replace")
    pattern = re.compile(
        r"Startpoint:\s+(?P<source>[A-Za-z_][A-Za-z0-9_$]*)\s+\(input port[^\n]*\)\s*"
        r"Endpoint:\s+(?P<endpoint>_[A-Za-z0-9_$]+)[\s\S]*?Path Type:\s+min[\s\S]*?slack\s+\(VIOLATED\)",
        re.MULTILINE)
    violations = list(pattern.finditer(log))
    if not violations:
        raise ValueError("No explicit input-to-register hold violation was available for repair")
    text = mapped.read_text()
    names = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_$]*\b", text))
    additions = []
    repaired = text
    repair_rows = []
    for index, violation in enumerate(violations):
        source = violation.group("source")
        endpoint = violation.group("endpoint")
        cell_re = re.compile(r"(?m)^[ \t]*DFFR_X1[ \t]+" + re.escape(endpoint) + r"[ \t]*\((?P<body>.*?)\);", re.S)
        cell = cell_re.search(repaired)
        if not cell:
            raise ValueError(f"OpenSTA hold endpoint {endpoint} is not a mapped DFFR_X1")
        d_pin = re.search(r"(?P<prefix>\.D\s*\(\s*)(?P<net>[^()]+?)(?P<suffix>\s*\))", cell.group("body"))
        if not d_pin or d_pin.group("net").strip() != source:
            raise ValueError(f"Expected direct input {source} on {endpoint}/D; found {d_pin.group('net').strip() if d_pin else 'no D pin'}")
        buffer_names, buffer_nets = [], []
        for stage in range(2):
            base = f"_MONOLITH_HOLD_{index}_{stage}_"
            inst, net = base + "BUF", base + "NET"
            if inst in names or net in names:
                raise ValueError(f"Hold-repair names already exist: {inst}/{net}")
            names.update((inst, net))
            buffer_names.append(inst)
            buffer_nets.append(net)
        new_body = (cell.group("body")[:d_pin.start()] + d_pin.group("prefix") + buffer_nets[-1] +
                    d_pin.group("suffix") + cell.group("body")[d_pin.end():])
        repaired = repaired[:cell.start("body")] + new_body + repaired[cell.end("body"):]
        additions.append(f"  wire {buffer_nets[0]};\n  wire {buffer_nets[1]};\n"
                         f"  BUF_X1 {buffer_names[0]} (.A({source}), .Z({buffer_nets[0]}));\n"
                         f"  BUF_X1 {buffer_names[1]} (.A({buffer_nets[0]}), .Z({buffer_nets[1]}));")
        repair_rows.append({"startpoint": source, "endpoint_instance": endpoint, "endpoint_pin": "D",
                            "buffer_cell": "BUF_X1", "buffer_count": 2,
                            "buffer_instances": buffer_names, "buffer_nets": buffer_nets,
                            "reported_violation_block_sha256": hashlib.sha256(violation.group(0).encode()).hexdigest()})
    end = repaired.rfind("endmodule")
    if end < 0:
        raise ValueError("Mapped Verilog has no endmodule")
    repaired = repaired[:end] + "\n" + "\n".join(additions) + "\n" + repaired[end:]
    if output.exists() or receipt_path.exists():
        raise FileExistsError(f"Refusing to overwrite hold-repair artifacts: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(repaired)
    receipt = {"schema_version": "monolith-nangate45-equivalence-checked-hold-delay-repair-v1",
               "status": "requires_equivalence_and_opensta_recheck", "input_netlist": artifact(mapped),
               "timing_log": artifact(log_path), "output_netlist": artifact(output),
               "repair_rows": repair_rows, "buffer_count": sum(row["buffer_count"] for row in repair_rows),
               "buffer_area_library_units": liberty_area("BUF_X1"),
               "timing_constraints_modified": False,
               "selection_basis": "Only D-inputs on explicit OpenSTA-reported min-path input-to-register hold violations receive buffers.",
               "claim_limit": "No timing credit is admitted until mapped-netlist equivalence and the unchanged-constraint OpenSTA recheck pass."}
    save(receipt_path, receipt)
    return receipt


def json_artifact(path: Path, value) -> None:
    save(path, value)


def upstream_tree(tree_path: Path, expected_commit: str) -> dict:
    tree = json.loads(tree_path.read_text())
    if tree.get("sha") != expected_commit:
        raise ValueError(f"Pinned upstream tree commit changed: {tree_path}")
    return {row["path"]: row for row in tree["tree"] if row.get("type") == "blob"}


def git_blob_sha(path: Path) -> str:
    content = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()


def verify_sources() -> dict:
    adams_commit = "e5797e9a94ba11c3a88aa34d045298860ef40a20"
    ibex_commit = "f4515520c0045bb8ef1e72d46ed82499a6ac5f18"
    adams_tree = upstream_tree(ADAMS_TREE, adams_commit)
    ibex_tree = upstream_tree(IBEX_TREE, ibex_commit)
    rows = []
    for family, paths, root, tree in (
        ("adams_bridge_ntt", ADAMS_FILES, ADAMS_ROOT, adams_tree),
        ("ibex", IBEX_FILES, IBEX_ROOT, ibex_tree),
    ):
        for path in paths:
            rel = path.relative_to(root).as_posix()
            expected = tree[rel]["sha"]
            actual_git = git_blob_sha(path)
            if actual_git != expected:
                raise ValueError(f"Pinned upstream Git blob changed: {path}")
            rows.append({"family": family, "path": str(path.resolve().relative_to(ROOT)),
                         "sha256": sha(path), "git_blob_sha1": actual_git,
                         "upstream_commit": adams_commit if family.startswith("adams") else ibex_commit})
    manifest = json.loads(IBEX_MANIFEST.read_text())
    ibex_design = next(row for row in manifest["designs"] if row["design_id"] == "ibex__ibex_alu")
    if ibex_design["commit"] != ibex_commit or ibex_design["license"] != "Apache-2.0":
        raise ValueError("Ibex manifest no longer matches the pinned Apache-2.0 source")
    adams_license = ADAMS_ROOT / "LICENSE"
    if "Apache License" not in adams_license.read_text()[:300]:
        raise ValueError("ADAMS Bridge license evidence missing")
    return {"schema_version": "monolith-source-manifest-v1", "status": "verified",
            "sources": rows,
            "upstream_repositories": {
                "adams_bridge_ntt": {"url": "https://github.com/chipsalliance/adams-bridge", "commit": adams_commit, "license_spdx": "Apache-2.0", "tree": artifact(ADAMS_TREE)},
                "ibex": {"url": "https://github.com/lowRISC/ibex", "commit": ibex_commit, "license_spdx": "Apache-2.0", "tree": artifact(IBEX_TREE)},
            },
            "locally_authored_wrappers": {key: artifact(path) for key, path in WRAPPERS.items()},
            "technology_library": artifact(LIBERTY)}


def make_vectors() -> list[dict]:
    rng = random.Random(0xAD4D5)
    values = [0, 1, 2, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF]
    transactions = []
    # Initialization reset, then deterministic boundaries and randomized full-width inputs.
    transactions.extend({"reset_n": 0, "valid": 0, "a": 0, "b": 0, "expected": 0} for _ in range(3))
    transactions.append({"reset_n": 1, "valid": 0, "a": 0, "b": 0, "expected": 0})
    for a in values:
        for b in values:
            transactions.append({"reset_n": 1, "valid": 1, "a": a, "b": b, "expected": (a + b) & 0xFFFFFFFF})
    for index in range(640):
        # Exercise continuous issue as well as bubbles. Keep long runs for II=1.
        valid = 0 if (index % 13 in (5, 6)) else 1
        if index % 97 == 61:
            transactions.extend([
                {"reset_n": 0, "valid": 0, "a": 0, "b": 0, "expected": 0},
                {"reset_n": 1, "valid": 0, "a": 0, "b": 0, "expected": 0},
            ])
        a = rng.getrandbits(32)
        b = rng.getrandbits(32)
        transactions.append({"reset_n": 1, "valid": valid, "a": a, "b": b,
                             "expected": (a + b) & 0xFFFFFFFF})
    transactions.extend({"reset_n": 1, "valid": 0, "a": 0, "b": 0, "expected": 0} for _ in range(4))
    if sum(row["valid"] and row["reset_n"] for row in transactions) < 500:
        raise ValueError("Functional vector set is too small")
    return transactions


def write_vectors(rows: list[dict]) -> Path:
    path = RUN / "vectors.mem"
    body = "".join(f"{(r['reset_n'] << 97) | (r['valid'] << 96) | (r['a'] << 64) | (r['b'] << 32) | r['expected']:025x}\n" for r in rows)
    if path.exists() and path.read_text() != body:
        raise RuntimeError(f"Refusing to overwrite changed vectors: {path}")
    path.write_text(body)
    tb = RUN / "functional_tb.sv"
    text = tb.read_text().replace("__VECTOR_COUNT__", str(len(rows)))
    instantiated = RUN / "records/functional_tb.sv"
    if instantiated.exists() and instantiated.read_text() != text:
        raise RuntimeError(f"Refusing to overwrite changed testbench: {instantiated}")
    instantiated.write_text(text)
    return path


def run_functional(name: str, sources: list[Path], include_dirs: list[Path], defines: list[str], toolchain: dict) -> dict:
    out = RECORDS / name / "functional"
    out.mkdir(parents=True, exist_ok=True)
    tb = RUN / "records/functional_tb.sv"
    binary = out / "simulation.vvp"
    iverilog = Path(toolchain["tools"]["iverilog"])
    vvp = Path(toolchain["tools"]["vvp"])
    compile_cmd = [str(iverilog), "-g2012", "-s", "tb", "-o", str(binary)]
    for directory in include_dirs:
        compile_cmd += ["-I", str(directory)]
    compile_cmd += [f"-D{define}" for define in defines]
    compile_cmd += [str(p) for p in sources + [tb]]
    compile = subprocess.run(compile_cmd, cwd=RUN, capture_output=True, text=True, timeout=120)
    (out / "compile.stdout.log").write_text(compile.stdout)
    (out / "compile.stderr.log").write_text(compile.stderr)
    if compile.returncode != 0:
        result = {"status": "compile_failed", "returncode": compile.returncode, "command": compile_cmd,
                  "stdout": artifact(out / "compile.stdout.log"), "stderr": artifact(out / "compile.stderr.log")}
        save(out / "result.json", result)
        raise RuntimeError(f"Functional compile failed for {name}: {out / 'compile.stderr.log'}")
    started = time.monotonic()
    simulation = subprocess.run([str(vvp), str(binary)], cwd=RUN, capture_output=True, text=True, timeout=120)
    elapsed = time.monotonic() - started
    (out / "simulation.stdout.log").write_text(simulation.stdout)
    (out / "simulation.stderr.log").write_text(simulation.stderr)
    match = re.search(r"FUNCTIONAL_RESULT cycles=(\d+) accepted=(\d+) responses=(\d+) errors=(\d+) latency_cycles=(\d+) minimum_ii_cycles=(\d+) back_to_back=(\d+)", simulation.stdout)
    passed = simulation.returncode == 0 and match is not None and int(match.group(4)) == 0
    result = {"schema_version": "monolith-finite-transaction-verification-v1",
              "status": "passed" if passed else "failed", "method": "Icarus RTL simulation against independent modulo-2^32 integer oracle",
              "scope": "Reset initialized and reset during operation; 640 seeded randomized cycles plus all 49 selected boundary operand pairs; valid bubbles; continuous issue; output valid/data/hold and order checked.",
              "oracle": "result=(a+b) mod 2^32; all 32-bit operands are legal",
              "returncode": simulation.returncode, "elapsed_seconds": elapsed,
              "metrics": ({"cycles": int(match.group(1)), "accepted_transactions": int(match.group(2)),
                           "responses": int(match.group(3)), "errors": int(match.group(4)),
                           "measured_latency_cycles": int(match.group(5)),
                           "minimum_observed_initiation_interval_cycles": int(match.group(6)),
                           "back_to_back_pairs": int(match.group(7))} if match else None),
              "vector_file": artifact(RUN / "vectors.mem"), "testbench": artifact(tb),
              "stdout": artifact(out / "simulation.stdout.log"), "stderr": artifact(out / "simulation.stderr.log"),
              "binary_sha256": sha(binary)}
    save(out / "result.json", result)
    if not passed:
        raise RuntimeError(f"Functional simulation failed for {name}: {out / 'simulation.stdout.log'}")
    return result


def run_functional_verilator(name: str, sources: list[Path], include_dirs: list[Path],
                             defines: list[str], toolchain: dict, out: Path) -> dict:
    """Run the same finite RTL contract test with Verilator when Icarus cannot parse upstream SV."""
    out.mkdir(parents=True, exist_ok=False)
    tb = RUN / "records/functional_tb.sv"
    verilator = Path(toolchain["tools"]["verilator"])
    obj_dir = out / "obj_dir"
    obj_dir.mkdir()
    compile_cmd = [str(verilator), "--binary", "--timing", "--top-module", "tb",
                   "-Wno-fatal", "-Wno-TIMESCALEMOD"]
    for directory in include_dirs:
        compile_cmd += [f"-I{directory}"]
    compile_cmd += [f"-D{define}" for define in defines]
    compile_cmd += ["--Mdir", str(obj_dir), "-o", "simulation.bin"]
    compile_cmd += [str(path) for path in sources + [tb]]
    env = os.environ.copy()
    env["PATH"] = str(ROOT / ".venv/bin") + os.pathsep + env.get("PATH", "")
    compile = subprocess.run(compile_cmd, cwd=RUN, env=env, capture_output=True, text=True, timeout=180)
    (out / "compile.stdout.log").write_text(compile.stdout)
    (out / "compile.stderr.log").write_text(compile.stderr)
    if compile.returncode != 0:
        result = {"status": "compile_failed", "returncode": compile.returncode, "command": compile_cmd,
                  "stdout": artifact(out / "compile.stdout.log"), "stderr": artifact(out / "compile.stderr.log")}
        save(out / "result.json", result)
        raise RuntimeError(f"Verilator functional compile failed for {name}: {out / 'compile.stderr.log'}")
    binary = obj_dir / "simulation.bin"
    started = time.monotonic()
    simulation = subprocess.run([str(binary)], cwd=RUN, capture_output=True, text=True, timeout=120)
    elapsed = time.monotonic() - started
    (out / "simulation.stdout.log").write_text(simulation.stdout)
    (out / "simulation.stderr.log").write_text(simulation.stderr)
    match = re.search(r"FUNCTIONAL_RESULT cycles=(\d+) accepted=(\d+) responses=(\d+) errors=(\d+) latency_cycles=(\d+) minimum_ii_cycles=(\d+) back_to_back=(\d+)", simulation.stdout)
    passed = simulation.returncode == 0 and match is not None and int(match.group(4)) == 0
    result = {"schema_version": "monolith-finite-transaction-verification-v1",
              "status": "passed" if passed else "failed",
              "method": "Verilator timed RTL simulation against independent modulo-2^32 integer oracle",
              "scope": "Reset initialized and reset during operation; 640 seeded randomized cycles plus all 49 selected boundary operand pairs; valid bubbles; continuous issue; output valid/data/hold and order checked.",
              "oracle": "result=(a+b) mod 2^32; all 32-bit operands are legal",
              "simulator": {"path": str(verilator), "version": toolchain.get("verilator_version")},
              "returncode": simulation.returncode, "elapsed_seconds": elapsed,
              "metrics": ({"cycles": int(match.group(1)), "accepted_transactions": int(match.group(2)),
                           "responses": int(match.group(3)), "errors": int(match.group(4)),
                           "measured_latency_cycles": int(match.group(5)),
                           "minimum_observed_initiation_interval_cycles": int(match.group(6)),
                           "back_to_back_pairs": int(match.group(7))} if match else None),
              "vector_file": artifact(RUN / "vectors.mem"), "testbench": artifact(tb),
              "command": compile_cmd,
              "compile_stdout": artifact(out / "compile.stdout.log"), "compile_stderr": artifact(out / "compile.stderr.log"),
              "stdout": artifact(out / "simulation.stdout.log"), "stderr": artifact(out / "simulation.stderr.log"),
              "binary_sha256": sha(binary)}
    save(out / "result.json", result)
    if not passed:
        raise RuntimeError(f"Verilator functional simulation failed for {name}: {out / 'simulation.stdout.log'}")
    return result


def formal_pair_equivalence(toolchain: dict) -> dict:
    out = FORMAL_OUT
    out.mkdir(parents=True, exist_ok=True)
    yosys = Path(toolchain["tools"]["yosys"])
    script = out / "equivalence.ys"
    # Load the two independent source closures and the explicit two-unit miter.
    # The package is shared only where required by the upstream Ibex ALU.
    all_sources = [ADAMS_FILES[0], *IBEX_FILES, RUN / "arithmetic_equivalence.sv"]
    read_slang = ["read_slang", "-top", "add_pair_equivalence", "-D", "SYNTHESIS=1"]
    for directory in INCLUDE_DIRS:
        read_slang += ["-I", str(directory)]
    read_slang += [str(path) for path in all_sources]
    lines = [" ".join(read_slang)]
    lines += ["hierarchy -check -top add_pair_equivalence", "prep -top add_pair_equivalence -flatten",
              "sat -verify -prove mismatch 0 -show-inputs -show-outputs", "stat"]
    text = "\n".join(lines) + "\n"
    if script.exists() and script.read_text() != text:
        raise RuntimeError(f"Refusing to overwrite changed formal script: {script}")
    script.write_text(text)
    log = out / "yosys.log"
    started = time.monotonic()
    try:
        proc = subprocess.run([str(yosys), "-Q", "-T", "-s", str(script)], cwd=out,
                              capture_output=True, text=True, timeout=180)
        code, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        code = None
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    elapsed = time.monotonic() - started
    log.write_text(stdout + stderr)
    passed = code == 0 and "SUCCESS" in (stdout + stderr)
    result = {"schema_version": "monolith-combinational-equivalence-v1",
              "status": "pass" if passed else ("timeout" if code is None else "fail"),
              "method": "Yosys Slang elaboration and SAT proof of no mismatch for all 2^64 32-bit operand pairs",
              "scope": "Combinational ADAMS abr_adder(RADIX=32, cin=0) versus Ibex ibex_alu(ALU_ADD, RV32BNone, multdiv_sel=0); no input constraints.",
              "source_files": [artifact(path) for path in all_sources],
              "script": artifact(script), "log": artifact(log), "returncode": code,
              "elapsed_seconds": elapsed, "tool": {"path": str(yosys), "version": toolchain["yosys_version"]}}
    save(out / "result.json", result)
    if not passed:
        raise RuntimeError(f"Cross-family arithmetic proof failed; inspect {log}")
    return result


def cached_json(path: Path) -> dict | None:
    """Reuse an existing completed receipt without rewriting its evidence."""
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def main() -> None:
    RECORDS.mkdir(parents=True, exist_ok=True)
    toolchain = discover_toolchain()
    if not toolchain["available"] or not toolchain["tools"].get("iverilog"):
        raise RuntimeError("Pinned Yosys and Icarus tools are required")
    provenance = verify_sources()
    save(RUN / "source-manifest.json", provenance)
    vectors = make_vectors()
    write_vectors(vectors)
    contract = {
        "operation": "unsigned 32-bit addition modulo 2^32",
        "inputs": {"a": "any unsigned 32-bit value", "b": "any unsigned 32-bit value", "request_valid": "sampled on rising edge"},
        "outputs": {"result": "(a+b) mod 2^32 for each valid request", "response_valid": "asserted in the cycle after a valid request is sampled", "invalid_cycle_result": "holds prior result"},
        "protocol": {"clock": "single rising-edge clock", "reset": "asynchronous active-low reset; clears response_valid and result", "latency_cycles": 1, "initiation_interval_cycles": 1, "backpressure": "none; every req_valid_i high cycle is accepted"},
        "wrapper_policy": "Identical locally authored one-stage request/result shell around unchanged upstream compute RTL.",
    }
    wrapper_shells = {}
    for name, path in WRAPPERS.items():
        source = path.read_text()
        match = re.search(r"    always_ff @\(posedge clk or negedge reset_n\) begin[\s\S]*?    end\nendmodule", source)
        if not match:
            raise ValueError(f"Could not locate common registered protocol shell: {path}")
        wrapper_shells[name] = re.sub(r"result_o <= (?:sum|alu_result);",
                                      "result_o <= COMBINATIONAL_RESULT;", match.group(0))
    if wrapper_shells["adams"] != wrapper_shells["ibex"]:
        raise ValueError("Candidate wrappers do not share identical registered protocol logic")
    contract["protocol_shell_sha256"] = hashlib.sha256(wrapper_shells["adams"].encode()).hexdigest()
    contract_sha = digest(contract)
    save(RUN / "functional-contract.json", {"definition": contract, "sha256": contract_sha})

    if (RUN / "result.json").exists():
        raise FileExistsError(f"Refusing to overwrite completed pair result: {RUN / 'result.json'}")
    prior_formal = cached_json(FORMAL_OUT / "result.json")
    equivalence = prior_formal if prior_formal and prior_formal.get("status") == "pass" else formal_pair_equivalence(toolchain)
    candidate_results = {}
    source_specs = {
        "adams": {"files": [*ADAMS_FILES, WRAPPERS["adams"]], "include_dirs": [], "defines": [],
                  "family": "adams_bridge_ntt", "commit": "e5797e9a94ba11c3a88aa34d045298860ef40a20",
                  "repository": "https://github.com/chipsalliance/adams-bridge"},
        "ibex": {"files": [*IBEX_FILES, WRAPPERS["ibex"]], "include_dirs": INCLUDE_DIRS, "defines": ["SYNTHESIS=1"],
                 "family": "ibex", "commit": "f4515520c0045bb8ef1e72d46ed82499a6ac5f18",
                 "repository": "https://github.com/lowRISC/ibex"},
    }
    for name, spec in source_specs.items():
        out = RECORDS / name
        out.mkdir(parents=True, exist_ok=True)
        rtl_files = spec["files"]
        source_manifest = {"schema_version": "monolith-candidate-source-manifest-v1",
                           "candidate": name, "top": TOP, "source_family": spec["family"],
                           "source_commit": spec["commit"], "repository": spec["repository"],
                           "license_spdx": "Apache-2.0", "configuration": {"defines": spec["defines"], "parameters": {}},
                           "include_dirs": [str(p.resolve().relative_to(ROOT)) for p in spec["include_dirs"]],
                           "files": [artifact(path) for path in rtl_files]}
        source_manifest_path = out / "source-manifest.json"
        save(source_manifest_path, source_manifest)
        elaborate = cached_json(out / "elaboration/result.json")
        if elaborate is None:
            elaborate = elaborate_rtl(rtl_files, TOP, out / "elaboration", include_dirs=spec["include_dirs"],
                                      defines=spec["defines"], frontend="slang", timeout=180, tool_root=Path(toolchain["root"]))
        if elaborate.get("status") != "complete":
            raise RuntimeError(f"Elaboration failed for {name}: {elaborate}")
        synthesis = cached_json(out / "synthesis/result.json")
        if synthesis is None:
            synthesis = synthesize_architecture(rtl_files, TOP, out / "synthesis", include_dirs=spec["include_dirs"],
                                                 defines=spec["defines"], frontend="slang", liberty=LIBERTY,
                                                 driving_cell="BUF_X1", output_load_ff=5.0,
                                                 timeout=240, tool_root=Path(toolchain["root"]))
        if synthesis.get("status") != "complete":
            raise RuntimeError(f"Nangate45 synthesis failed for {name}: {synthesis}")
        timing_original = cached_json(out / "timing-original/result.json")
        if timing_original is None:
            timing_original = run_sequential_timing(synthesis["mapped_verilog"], TOP, LIBERTY, out / "timing-original",
                                           clock_port="clk", reset_port="reset_n", reset_inactive_value=1,
                                           clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
                                           output_delay_ns=0.2, output_min_delay_ns=0.0, input_slew_ns=0.05,
                                           clock_slew_ns=0.05, output_load_ff=5.0, setup_uncertainty_ns=0.1,
                                           hold_uncertainty_ns=0.02, wire_load_model="5K_hvratio_1_1",
                                           timeout=180)
        final_netlist = Path(synthesis["mapped_verilog"])
        timing = timing_original
        repair = None
        repair_equivalence = None
        repair_dir = None
        if timing_original.get("measurement_status") == "timing_violations":
            original_hold = timing_original.get("reference", {}).get("timing_data", {}).get("worst_hold_slack_ns")
            original_data = timing_original.get("reference", {}).get("timing_data", {})
            electrical_clean = all(float(original_data.get(key, 1)) == 0 for key in (
                "max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count"))
            if original_hold is not None and float(original_hold) < 0 and electrical_clean:
                repair_dirs = sorted(out.glob("hold-repair-pass-[0-9][0-9]"), reverse=True)
                for existing_dir in repair_dirs:
                    existing_pass = int(existing_dir.name.rsplit("-", 1)[-1])
                    existing_repair = cached_json(existing_dir / "repair.json")
                    existing_proof = cached_json(existing_dir / "mapped-equivalence-async2sync/result.json")
                    existing_timing = cached_json(out / f"timing-repaired-pass-{existing_pass:02d}/result.json")
                    if (existing_repair and existing_proof and existing_proof.get("status") == "pass"
                            and existing_timing and existing_timing.get("measurement_status") == "measured"):
                        repair_dir = existing_dir
                        repair = existing_repair
                        repair_equivalence = existing_proof
                        final_netlist = repair_dir / "mapped-hold-repaired.v"
                        timing = existing_timing
                        break
                if repair is None:
                    repair_pass = 2
                    while (out / f"hold-repair-pass-{repair_pass:02d}").exists():
                        repair_pass += 1
                    repair_dir = out / f"hold-repair-pass-{repair_pass:02d}"
                    repair_netlist = repair_dir / "mapped-hold-repaired.v"
                    repair = repair_input_hold_path(final_netlist, timing_original, repair_netlist,
                                                    repair_dir / "repair.json")
                    repair_equivalence = prove_equivalent_async2sync(final_netlist, repair_netlist, LIBERTY,
                                                                     repair_dir / "mapped-equivalence-async2sync",
                                                                     top=TOP, timeout=240)
                    if repair_equivalence.get("status") != "pass":
                        raise RuntimeError(f"Hold repair changed mapped behavior for {name}")
                    repair["equivalence_receipt"] = artifact(repair_dir / "mapped-equivalence-async2sync/result.json")
                    repair["equivalence_status"] = repair_equivalence["status"]
                    save(repair_dir / "repair.json", repair)
                    final_netlist = repair_netlist
                    timing = run_sequential_timing(final_netlist, TOP, LIBERTY, out / f"timing-repaired-pass-{repair_pass:02d}",
                                                   clock_port="clk", reset_port="reset_n", reset_inactive_value=1,
                                                   clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
                                                   output_delay_ns=0.2, output_min_delay_ns=0.0, input_slew_ns=0.05,
                                                   clock_slew_ns=0.05, output_load_ff=5.0, setup_uncertainty_ns=0.1,
                                                   hold_uncertainty_ns=0.02, wire_load_model="5K_hvratio_1_1",
                                                   timeout=180)
        functional = cached_json(out / "functional/result.json")
        functional_path = out / "functional/result.json"
        if functional is None:
            try:
                functional = run_functional(name, rtl_files, spec["include_dirs"], spec["defines"], toolchain)
            except RuntimeError:
                functional = cached_json(out / "functional/result.json")
                if functional is None or functional.get("status") != "compile_failed":
                    raise
        if functional.get("status") == "compile_failed":
            attempt = 1
            while (out / f"functional-verilator-attempt-{attempt:02d}").exists():
                attempt += 1
            functional_path = out / f"functional-verilator-attempt-{attempt:02d}/result.json"
            functional = cached_json(functional_path)
            if functional is None:
                functional = run_functional_verilator(name, rtl_files, spec["include_dirs"], spec["defines"],
                                                      toolchain, functional_path.parent)
        if functional.get("status") != "passed":
            raise RuntimeError(f"No passing finite RTL simulation for {name}")
        source_proof_dir = out / "source-to-mapped-async2sync-v1"
        source_to_map = cached_json(source_proof_dir / "result.json")
        if source_to_map is None:
            source_to_map = prove_equivalent_async2sync(Path(elaborate["rtl_path"]), final_netlist,
                                                       LIBERTY, source_proof_dir, top=TOP, timeout=240,
                                                       protocol="monolith-source-to-mapped-async2sync-equivalence-v1")
        if source_to_map.get("status") != "pass":
            raise RuntimeError(f"Source-to-map proof failed for {name}")
        metrics = synthesis.get("metrics", {})
        timing_metrics = timing.get("metrics", {})
        timing_data = timing.get("reference", {}).get("timing_data", {})
        if timing.get("measurement_status") != "measured":
            raise RuntimeError(f"Nangate45 sequential timing did not close for {name}: {timing.get('measurement_status')}")
        if any(float(timing_data.get(key, -1)) != 0 for key in (
            "max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count")):
            raise RuntimeError(f"Electrical violations remain for {name}")
        candidate_results[name] = {
            "source_manifest": artifact(source_manifest_path), "source_manifest_data": source_manifest,
            "elaboration": {"result": artifact(out / "elaboration/result.json"),
                            "hierarchical_graph": artifact(Path(elaborate["hierarchical_json"]))},
            "synthesis": {"result": artifact(out / "synthesis/result.json"),
                          "original_mapped_verilog": artifact(Path(synthesis["mapped_verilog"])),
                          "final_mapped_verilog": artifact(final_netlist),
                          "mapped_json": artifact(Path(synthesis["mapped_json"])),
                          "original_mapped_area_library_units": metrics["cell_area_library_units"],
                          "postmap_repair_area_library_units": (repair["buffer_count"] * repair["buffer_area_library_units"] if repair else 0.0),
                          "mapped_area_library_units": (metrics["cell_area_library_units"] + repair["buffer_count"] * repair["buffer_area_library_units"] if repair else metrics["cell_area_library_units"]),
                          "mapped_cell_count": metrics["cell_count"] + (repair["buffer_count"] if repair else 0)},
            "functional": {"receipt": artifact(functional_path), "metrics": functional["metrics"]},
            "source_to_mapped": {"receipt": artifact(source_proof_dir / "result.json"), "status": "pass",
                                  "method": "Yosys Nangate45 Liberty-cell output miter; async2sync normalization and 2-cycle SAT with zero initial state"},
            "timing_original": {"receipt": artifact(out / "timing-original/result.json"),
                                 "status": timing_original.get("measurement_status")},
            "postmap_hold_repair": ({"receipt": artifact(repair_dir / "repair.json"),
                                     "equivalence_receipt": artifact(repair_dir / "mapped-equivalence-async2sync/result.json"),
                                     "status": repair_equivalence.get("status")} if repair else None),
            "timing": {"receipt": artifact(Path(timing["run_dir"]) / "result.json"), "status": timing["measurement_status"],
                       "metrics": timing_metrics, "timing_data": timing_data,
                       "constraints": timing["constraints"], "protocol": timing["protocol"]},
            "source_file_hashes": source_manifest["files"],
            "family": spec["family"], "commit": spec["commit"], "repository": spec["repository"],
        }

    # The source-level adder proof is unbounded over operands. The wrapper RTL
    # uses the same byte-identical control shell, so the common one-cycle
    # transaction contract follows by composition; each mapped endpoint also
    # has its own bounded source-to-map receipt and finite protocol simulation.
    result = {
        "schema_version": "monolith-authentic-cross-family-architecture-pair-v1",
        "campaign_id": "adams-ibex-u32-add-pair-v1",
        "status": "qualified",
        "comparison_id": "adams_bridge_ntt__ibex__u32_addition",
        "functional_contract": {"id": "u32-add-mod-2^32-one-stage-valid-v1", "sha256": contract_sha,
                                "path": str((RUN / "functional-contract.json").resolve().relative_to(ROOT))},
        "functional_contract_receipt": artifact(RUN / "functional-contract.json"),
        "source_manifest": artifact(RUN / "source-manifest.json"),
        "source_manifest_data": provenance,
        "arithmetic_equivalence": {"receipt": artifact(FORMAL_OUT / "result.json"),
                                   "status": equivalence["status"], "scope": equivalence["scope"]},
        "identical_protocol_shell_sha256": contract["protocol_shell_sha256"],
        "technology": {"library": artifact(LIBERTY), "library_sha256": sha(LIBERTY),
                       "mapping_policy": "monolith-v03-constrained-abc-v1",
                       "mapping_constraints": {"driving_cell": "BUF_X1", "output_load_ff": 5.0}},
        "timing_policy": {"protocol": "monolith-v0.3-sequential-sta-v3", "reference_clock_period_ns": 100.0,
                          "clock_port": "clk", "reset_port": "reset_n", "reset_inactive_value": 1,
                          "input_delay_ns": 0.2, "output_delay_ns": 0.2, "input_slew_ns": 0.05,
                          "clock_slew_ns": 0.05, "output_load_ff": 5.0, "setup_uncertainty_ns": 0.1,
                          "hold_uncertainty_ns": 0.02, "wire_load_model": "5K_hvratio_1_1",
                          "physical_parasitics": False},
        "candidates": candidate_results,
        "claim_limits": ["Nangate45 values are pre-layout estimates without extracted parasitics, routing, power, or silicon evidence.",
                         "The source-level arithmetic SAT proof is exhaustive over all 32-bit operands; transaction protocol evidence is finite simulation and exact shared wrapper code.",
                         "Source-to-mapped SAT is bounded to two cycles and establishes mapping fidelity, not the upstream processors' complete functional correctness.",
                         "The Ibex candidate is the complete Ibex ALU with its operator statically selected to ALU_ADD; other ALU operations are outside this functional contract."],
        "toolchain": toolchain,
    }
    save(RUN / "result.json", result)
    print(json.dumps({"status": result["status"], "comparison_id": result["comparison_id"],
                      "candidates": {key: {"area": value["synthesis"]["mapped_area_library_units"],
                                           "minimum_period_ns": value["timing"]["metrics"].get("estimated_min_period_ns"),
                                           "operating_period_ns": value["timing"]["metrics"].get("operating_period_ns"),
                                           "latency_cycles": value["functional"]["metrics"]["measured_latency_cycles"],
                                           "ii_cycles": value["functional"]["metrics"]["minimum_observed_initiation_interval_cycles"]}
                                     for key, value in candidate_results.items()}}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
