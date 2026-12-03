#!/usr/bin/env python3
"""Qualify authentic SERV serial and Ibex parallel adders under a shared contract."""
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
PREVIOUS_RUN = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/adams-ibex-u32-add-pair-v1"
sys.path.insert(0, str(PREVIOUS_RUN))
import run_pair as shared  # noqa: E402
from monolith.real_eda import elaborate_rtl, discover_toolchain  # noqa: E402
from monolith.architecture_eda import synthesize_architecture  # noqa: E402
from monolith.architecture_timing import run_sequential_timing  # noqa: E402
from monolith.nangate45_netlist_equivalence import prove_equivalent_async2sync  # noqa: E402

RUN = Path(__file__).resolve().parent
RECORDS = RUN / "records"
SOURCES = ROOT / "runs/monolith-real-1/sources"
SERV_ROOT = SOURCES / "serv"
SERV_TREE = SOURCES / "serv-upstream-tree.json"
IBEX_ROOT = SOURCES / "ibex"
IBEX_TREE = SOURCES / "ibex-upstream-tree.json"
MANIFEST = SOURCES / "manifest.json"
SERV_RTL = SERV_ROOT / "rtl/serv_alu.v"
IBEX_FILES = [IBEX_ROOT / "rtl/ibex_pkg.sv", IBEX_ROOT / "rtl/ibex_cheriot_pkg.sv", IBEX_ROOT / "rtl/ibex_alu.sv"]
SERV_WRAPPER = RUN / "candidate/serv/add_stream.sv"
IBEX_WRAPPER = RUN / "candidate/ibex/add_stream.sv"
FORMAL_HARNESS = RUN / "arithmetic_formal.sv"
TB = RUN / "functional_tb.sv"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
INCLUDE_DIRS = [IBEX_ROOT / "vendor/lowrisc_ip/ip/prim/rtl", IBEX_ROOT / "vendor/lowrisc_ip/dv/sv/dv_utils"]
TOPS = {"ibex": "ibex_add_stream", "serv": "serv_add_stream"}
DESIGNS = {
    "ibex": {"rtl": [*IBEX_FILES, IBEX_WRAPPER], "upstream": IBEX_FILES,
             "top": TOPS["ibex"], "family": "ibex", "commit": "f4515520c0045bb8ef1e72d46ed82499a6ac5f18",
             "repo": "https://github.com/lowRISC/ibex", "license": "Apache-2.0", "includes": INCLUDE_DIRS,
             "defines": ["SYNTHESIS=1"]},
    "serv": {"rtl": [SERV_RTL, SERV_WRAPPER], "upstream": [SERV_RTL],
             "top": TOPS["serv"], "family": "serv", "commit": "f200eb2ed7b69ac1c6b8eddd47654522aeee5ce8",
             "repo": "https://github.com/olofk/serv", "license": "ISC", "includes": [], "defines": []},
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def artifact(path: Path) -> dict:
    return {"path": str(path.resolve().relative_to(ROOT)), "sha256": sha(path)}


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def git_blob(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def verify_source_provenance() -> dict:
    trees = {}
    for family, tree_path, commit in (("serv", SERV_TREE, DESIGNS["serv"]["commit"]),
                                       ("ibex", IBEX_TREE, DESIGNS["ibex"]["commit"])):
        tree = json.loads(tree_path.read_text())
        if tree.get("sha") != commit:
            raise ValueError(f"Pinned {family} source tree commit changed")
        root = SERV_ROOT if family == "serv" else IBEX_ROOT
        trees[family] = {row["path"]: row for row in tree["tree"] if row.get("type") == "blob"}
        for path in DESIGNS[family]["upstream"]:
            relative = path.relative_to(root).as_posix()
            if git_blob(path) != trees[family][relative]["sha"]:
                raise ValueError(f"Pinned upstream Git blob changed: {path}")
    manifest = json.loads(MANIFEST.read_text())
    for design_id, expected in (("serv__serv_alu", "ISC"), ("ibex__ibex_alu", "Apache-2.0")):
        row = next(item for item in manifest["designs"] if item["design_id"] == design_id)
        spec = DESIGNS["serv" if design_id.startswith("serv") else "ibex"]
        if row["commit"] != spec["commit"] or row["license_spdx"] != expected:
            raise ValueError(f"Source registry mismatch for {design_id}")
    return {
        "schema_version": "monolith-source-manifest-v1",
        "status": "verified",
        "sources": {name: {"commit": spec["commit"], "repository": spec["repo"], "license_spdx": spec["license"],
                            "upstream_files": [artifact(path) for path in spec["upstream"]],
                            "wrapper": artifact(SERV_WRAPPER if name == "serv" else IBEX_WRAPPER)}
                    for name, spec in DESIGNS.items()},
        "tree_manifests": {"serv": artifact(SERV_TREE), "ibex": artifact(IBEX_TREE)},
        "technology_library": artifact(LIBERTY),
    }


def write_vectors(count: int = 256) -> list[dict]:
    rng = random.Random(0x5E12B32)
    boundaries = [0, 1, 2, 0x7fffffff, 0x80000000, 0xfffffffe, 0xffffffff]
    rows = []
    for index in range(count):
        a = boundaries[index % len(boundaries)] if index < len(boundaries) else rng.getrandbits(32)
        b = boundaries[(index * 3 + 1) % len(boundaries)] if index < len(boundaries) else rng.getrandbits(32)
        rows.append({"a": a, "b": b, "expected": (a + b) & 0xffffffff})
    body = "".join(f"{row['a']:08x}{row['b']:08x}\n" for row in rows)
    path = RUN / "vectors.mem"
    if path.exists() and path.read_text() != body:
        raise FileExistsError(f"Refusing to overwrite changed vector file: {path}")
    path.write_text(body)
    return rows


def formal_pair(toolchain: dict) -> dict:
    attempts = sorted((RECORDS / "formal").glob("transaction-equivalence-attempt-[0-9][0-9]")) if (RECORDS / "formal").exists() else []
    for attempt in reversed(attempts):
        receipt = attempt / "result.json"
        if receipt.is_file():
            row = json.loads(receipt.read_text())
            if row.get("status") == "pass":
                return row
    next_attempt = len(attempts) + 1
    out = RECORDS / "formal" / f"transaction-equivalence-attempt-{next_attempt:02d}"
    out.mkdir(parents=True)
    source_files = [*IBEX_FILES, IBEX_WRAPPER, SERV_RTL, SERV_WRAPPER, FORMAL_HARNESS]
    yosys = Path(toolchain["tools"]["yosys"])
    read = ["read_slang", "-top", "add_pair_formal", "-D", "SYNTHESIS=1"]
    for directory in INCLUDE_DIRS:
        read += ["-I", str(directory)]
    read += [str(path) for path in source_files]
    lines = [" ".join(read), "hierarchy -check -top add_pair_formal",
             "prep -top add_pair_formal -flatten", "async2sync", "opt",
             "sat -seq 40 -prove-asserts -set-init-zero -verify", "stat"]
    script = out / "equivalence.ys"
    script.write_text("\n".join(lines) + "\n")
    started = time.monotonic()
    proc = subprocess.run([str(yosys), "-Q", "-T", "-s", str(script)], cwd=out,
                          capture_output=True, text=True, timeout=300)
    elapsed = time.monotonic() - started
    (out / "stdout.log").write_text(proc.stdout)
    (out / "stderr.log").write_text(proc.stderr)
    log = out / "yosys.log"
    log.write_text(proc.stdout + proc.stderr)
    success = proc.returncode == 0 and "SUCCESS" in (proc.stdout + proc.stderr)
    receipt = {"schema_version": "monolith-transaction-level-bounded-equivalence-v1",
               "status": "pass" if success else "fail", "sequence_depth_cycles": 40,
               "returncode": proc.returncode, "elapsed_seconds": elapsed,
               "method": "Yosys Slang and sequential SAT on a shared symbolic 32-bit operand pair. Assertions check ready timing, candidate-specific response latency, and modulo-2^32 result for both architectures.",
               "claim_limit": "Bounded single-transaction proof from zero-initialized state; reset transition, repeated transactions, and ordering are checked separately in the finite transaction simulation.",
               "source_files": [artifact(path) for path in source_files],
               "script": artifact(script), "log": artifact(log), "tool": {"path": str(yosys), "version": toolchain["yosys_version"]}}
    save(out / "result.json", receipt)
    if not success:
        raise RuntimeError(f"Transaction-level SAT proof did not pass; inspect {log}")
    return receipt


def prove_source_to_mapped(name: str, rtl_files: list[Path], top: str, includes: list[Path],
                          defines: list[str], mapped: Path, toolchain: dict) -> dict:
    out = RECORDS / name / "source-to-mapped-slang-async2sync-depth40-v1"
    prior = out / "result.json"
    if prior.is_file():
        result = json.loads(prior.read_text())
        if result.get("status") == "pass":
            return result
        raise FileExistsError(f"Prior source-to-mapped proof did not pass; preserving it at {prior}")
    out.mkdir(parents=True, exist_ok=False)
    read = ["read_slang", "-top", top]
    for define in defines:
        read += ["-D", define]
    for directory in includes:
        read += ["-I", str(directory)]
    read += [str(path) for path in rtl_files]
    lines = [" ".join(read), f"hierarchy -check -top {top}", f"rename {top} monolith_gold",
             f"read_liberty -ignore_miss_func {json.dumps(str(LIBERTY.resolve()))}",
             f"read_verilog {json.dumps(str(mapped.resolve()))}",
             f"rename {top} monolith_gate",
             "miter -equiv -make_assert monolith_gold monolith_gate monolith_equiv",
             "hierarchy -check -top monolith_equiv", "flatten", "proc", "opt", "async2sync", "opt",
             "sat -seq 40 -prove-asserts -set-init-zero -verify", "stat"]
    script = out / "equivalence.ys"
    script.write_text("\n".join(lines) + "\n")
    yosys = Path(toolchain["tools"]["yosys"])
    started = time.monotonic()
    try:
        proc = subprocess.run([str(yosys), "-Q", "-T", "-s", str(script)], cwd=out,
                              capture_output=True, text=True, timeout=360)
        code, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        code = None
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    elapsed = time.monotonic() - started
    (out / "stdout.log").write_text(stdout)
    (out / "stderr.log").write_text(stderr)
    log = out / "yosys.log"
    log.write_text(stdout + stderr)
    passed = code == 0 and "SUCCESS" in stdout + stderr
    result = {"schema_version": "monolith-source-to-mapped-sequential-equivalence-v1",
              "status": "pass" if passed else "timeout" if code is None else "fail",
              "top": top, "sequence_depth_cycles": 40, "returncode": code, "elapsed_seconds": elapsed,
              "method": "Read original SystemVerilog source through Yosys Slang, pair it with the Nangate45 mapped netlist, normalize asynchronous flops with async2sync, and prove matching outputs for 40 cycles from zero state.",
              "claim_limit": "Bounded mapping-fidelity proof; transaction-level correctness is separately checked by pair-level SAT and finite simulation.",
              "source_files": [artifact(path) for path in rtl_files], "mapped_netlist": artifact(mapped),
              "liberty": artifact(LIBERTY), "script": artifact(script), "log": artifact(log)}
    save(out / "result.json", result)
    if not passed:
        raise RuntimeError(f"Source-to-mapped proof failed for {name}; inspect {log}")
    return result


def run_joint_simulation(toolchain: dict) -> dict:
    out = RECORDS / "functional-simulation-v1"
    if out.exists():
        receipt = out / "result.json"
        if receipt.exists():
            return json.loads(receipt.read_text())
        raise FileExistsError(f"Refusing to overwrite incomplete functional run: {out}")
    out.mkdir(parents=True)
    count = 256
    testbench = out / "functional_tb.sv"
    body = TB.read_text().replace("parameter integer N = 256;", f"parameter integer N = {count};")
    testbench.write_text(body)
    vectors = write_vectors(count)
    verilator = Path(toolchain["tools"]["verilator"])
    obj_dir = out / "obj_dir"
    obj_dir.mkdir()
    compile_cmd = [str(verilator), "--binary", "--timing", "--top-module", "tb", "-Wno-fatal", "-Wno-TIMESCALEMOD"]
    for directory in INCLUDE_DIRS:
        compile_cmd.append(f"-I{directory}")
    compile_cmd += ["-DSYNTHESIS=1", "--Mdir", str(obj_dir), "-o", "simulation.bin"]
    source_files = [*IBEX_FILES, IBEX_WRAPPER, SERV_RTL, SERV_WRAPPER, testbench]
    compile_cmd += [str(path) for path in source_files]
    env = os.environ.copy()
    env["PATH"] = str(ROOT / ".venv/bin") + os.pathsep + env.get("PATH", "")
    started = time.monotonic()
    compile_run = subprocess.run(compile_cmd, cwd=RUN, env=env, capture_output=True, text=True, timeout=180)
    (out / "compile.stdout.log").write_text(compile_run.stdout)
    (out / "compile.stderr.log").write_text(compile_run.stderr)
    if compile_run.returncode != 0:
        save(out / "result.json", {"status": "compile_failed", "command": compile_cmd,
                                   "stdout": artifact(out / "compile.stdout.log"), "stderr": artifact(out / "compile.stderr.log")})
        raise RuntimeError(f"Joint transaction simulation did not compile: {out / 'compile.stderr.log'}")
    compile_seconds = time.monotonic() - started
    sim_started = time.monotonic()
    simulation = subprocess.run([str(obj_dir / "simulation.bin")], cwd=RUN, capture_output=True, text=True, timeout=180)
    sim_seconds = time.monotonic() - sim_started
    (out / "simulation.stdout.log").write_text(simulation.stdout)
    (out / "simulation.stderr.log").write_text(simulation.stderr)
    match = re.search(r"FUNCTIONAL_RESULT cycles=(\d+) accepted_ibex=(\d+) responses_ibex=(\d+) latency_sum_ibex=(\d+) min_latency_ibex=(\d+) max_latency_ibex=(\d+) min_ii_ibex=(\d+) ii_sum_ibex=(\d+) ii_pairs_ibex=(\d+) accepted_serv=(\d+) responses_serv=(\d+) latency_sum_serv=(\d+) min_latency_serv=(\d+) max_latency_serv=(\d+) min_ii_serv=(\d+) ii_sum_serv=(\d+) ii_pairs_serv=(\d+) errors=(\d+)", simulation.stdout)
    if not match:
        raise RuntimeError(f"Functional result line missing; inspect {out / 'simulation.stdout.log'}")
    groups = list(map(int, match.groups()))
    passed = (simulation.returncode == 0 and groups[-1] == 0 and groups[1] == count and groups[2] == count
              and groups[9] == count and groups[10] == count and groups[6] == 1 and groups[14] == 32)
    def metrics(prefix: str, accepted: int, responses: int, lat_sum: int, min_lat: int, max_lat: int,
                min_ii: int, ii_sum: int, ii_pairs: int) -> dict:
        return {"accepted_transactions": accepted, "responses": responses,
                "mean_latency_cycles": lat_sum / max(responses, 1), "minimum_latency_cycles": min_lat,
                "maximum_latency_cycles": max_lat, "minimum_initiation_interval_cycles": min_ii,
                "mean_initiation_interval_cycles": ii_sum / max(ii_pairs, 1), "transaction_count": count}
    receipt = {"schema_version": "monolith-transaction-level-finite-verification-v1",
               "status": "passed" if passed else "failed",
               "contract": "unsigned 32-bit addition modulo 2^32 over independent valid/ready streams; ordered responses, no response backpressure",
               "scope": "Two real source ALUs receive the same ordered 256-operand sequence independently. The run resets before work, aborts one in-flight SERV transaction with reset, then checks data, ready/valid handshakes, output hold, ordering, latency and sustained initiation interval.",
               "metrics": {"cycles": groups[0], "ibex": metrics("ibex", groups[1], groups[2], groups[3], groups[4], groups[5], groups[6], groups[7], groups[8]),
                           "serv": metrics("serv", groups[9], groups[10], groups[11], groups[12], groups[13], groups[14], groups[15], groups[16]),
                           "errors": groups[17]},
               "vectors": {"path": str((RUN / "vectors.mem").resolve().relative_to(ROOT)), "sha256": sha(RUN / "vectors.mem"), "count": len(vectors), "seed": "0x5E12B32"},
               "testbench": artifact(testbench), "compile_command": compile_cmd,
               "compile_seconds": compile_seconds, "simulation_seconds": sim_seconds,
               "compile_stdout": artifact(out / "compile.stdout.log"), "compile_stderr": artifact(out / "compile.stderr.log"),
               "stdout": artifact(out / "simulation.stdout.log"), "stderr": artifact(out / "simulation.stderr.log"),
               "simulator": {"path": str(verilator), "returncode": simulation.returncode},
               "claim_limit": "Finite deterministic transactions do not establish correctness for all input traces; bounded SAT checks one arbitrary operation, and complete mathematical function follows from the source-level bit-serial recurrence only if the wrapped cycle controller is correct."}
    save(out / "result.json", receipt)
    if not passed:
        raise RuntimeError(f"Transaction-level simulation failed; inspect {out / 'simulation.stdout.log'}")
    return receipt


def qualify_candidate(name: str, toolchain: dict) -> dict:
    spec = DESIGNS[name]
    out = RECORDS / name
    out.mkdir(parents=True, exist_ok=True)
    source_manifest = {"schema_version": "monolith-candidate-source-manifest-v1", "candidate": name,
                      "top": spec["top"], "source_family": spec["family"], "source_commit": spec["commit"],
                      "repository": spec["repo"], "license_spdx": spec["license"],
                      "configuration": {"defines": spec["defines"], "parameters": {"SERV_W": 1} if name == "serv" else {}},
                      "include_dirs": [str(path.resolve().relative_to(ROOT)) for path in spec["includes"]],
                      "files": [artifact(path) for path in spec["rtl"]]}
    source_manifest_path = out / "source-manifest.json"
    save(source_manifest_path, source_manifest)
    elaborate = elaborate_rtl(spec["rtl"], spec["top"], out / "elaboration", include_dirs=spec["includes"],
                              defines=spec["defines"], frontend="slang", timeout=180, tool_root=Path(toolchain["root"]))
    if elaborate.get("status") != "complete":
        raise RuntimeError(f"Elaboration failed for {name}: {elaborate}")
    synthesis = synthesize_architecture(spec["rtl"], spec["top"], out / "synthesis", include_dirs=spec["includes"],
                                         defines=spec["defines"], frontend="slang", liberty=LIBERTY,
                                         driving_cell="BUF_X1", output_load_ff=5.0, timeout=240,
                                         tool_root=Path(toolchain["root"]))
    if synthesis.get("status") != "complete":
        raise RuntimeError(f"Synthesis failed for {name}: {synthesis}")
    original_netlist = Path(synthesis["mapped_verilog"])
    timing_original = run_sequential_timing(original_netlist, spec["top"], LIBERTY, out / "timing-original",
                                            clock_port="clk", reset_port="reset_n", reset_inactive_value=1,
                                            clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
                                            output_delay_ns=0.2, output_min_delay_ns=0.0, input_slew_ns=0.05,
                                            clock_slew_ns=0.05, output_load_ff=5.0, setup_uncertainty_ns=0.1,
                                            hold_uncertainty_ns=0.02, wire_load_model="5K_hvratio_1_1", timeout=180)
    timing = timing_original
    final_netlist = original_netlist
    repair = None
    if timing_original.get("measurement_status") == "timing_violations":
        data = timing_original.get("reference", {}).get("timing_data", {})
        if (float(data.get("worst_hold_slack_ns", 0)) < 0
                and all(float(data.get(key, 1)) == 0 for key in ("max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count"))):
            repair_dir = out / "hold-repair-pass-01"
            final_netlist = repair_dir / "mapped-hold-repaired.v"
            repair = shared.repair_input_hold_path(original_netlist, timing_original, final_netlist,
                                                   repair_dir / "repair.json")
            equivalence = prove_equivalent_async2sync(original_netlist, final_netlist, LIBERTY,
                                                       repair_dir / "mapped-equivalence-depth40",
                                                       top=spec["top"], timeout=300, seq_depth=40)
            repair["equivalence_receipt"] = artifact(repair_dir / "mapped-equivalence-depth40/result.json")
            repair["equivalence_status"] = equivalence["status"]
            save(repair_dir / "repair.json", repair)
            timing = run_sequential_timing(final_netlist, spec["top"], LIBERTY, out / "timing-repaired-pass-01",
                                           clock_port="clk", reset_port="reset_n", reset_inactive_value=1,
                                           clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
                                           output_delay_ns=0.2, output_min_delay_ns=0.0, input_slew_ns=0.05,
                                           clock_slew_ns=0.05, output_load_ff=5.0, setup_uncertainty_ns=0.1,
                                           hold_uncertainty_ns=0.02, wire_load_model="5K_hvratio_1_1", timeout=180)
    if timing.get("measurement_status") != "measured":
        raise RuntimeError(f"Timing failed to qualify for {name}: {timing.get('measurement_status')}")
    timing_data = timing["reference"]["timing_data"]
    if any(float(timing_data.get(key, -1)) != 0 for key in ("max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count")):
        raise RuntimeError(f"Electrical checks failed for {name}")
    source_proof_dir = out / "source-to-mapped-slang-async2sync-depth40-v1"
    source_to_map = prove_source_to_mapped(name, spec["rtl"], spec["top"], spec["includes"],
                                           spec["defines"], final_netlist, toolchain)
    source_proof_dir = Path(source_to_map["script"]["path"]).parent
    return {"source_manifest": artifact(source_manifest_path), "source_manifest_data": source_manifest,
            "elaboration": {"result": artifact(out / "elaboration/result.json"),
                            "hierarchical_graph": artifact(Path(elaborate["hierarchical_json"]))},
            "synthesis": {"result": artifact(out / "synthesis/result.json"),
                          "original_mapped_verilog": artifact(original_netlist), "final_mapped_verilog": artifact(final_netlist),
                          "mapped_json": artifact(Path(synthesis["mapped_json"])),
                          "original_mapped_area_library_units": synthesis["metrics"]["cell_area_library_units"],
                          "postmap_repair_area_library_units": repair["buffer_count"] * repair["buffer_area_library_units"] if repair else 0.0,
                          "mapped_area_library_units": synthesis["metrics"]["cell_area_library_units"] + (repair["buffer_count"] * repair["buffer_area_library_units"] if repair else 0.0),
                          "mapped_cell_count": synthesis["metrics"]["cell_count"] + (repair["buffer_count"] if repair else 0)},
            "source_to_mapped": {"status": source_to_map["status"], "receipt": artifact(source_proof_dir / "result.json"),
                                 "sequence_depth_cycles": 40, "claim_limit": source_to_map["claim_limit"]},
            "timing_original": {"status": timing_original.get("measurement_status"), "receipt": artifact(out / "timing-original/result.json")},
            "postmap_hold_repair": ({"status": "pass", "receipt": artifact(repair_dir / "repair.json"),
                                     "equivalence_receipt": artifact(repair_dir / "mapped-equivalence-depth40/result.json")} if repair else None),
            "timing": {"status": timing["measurement_status"], "receipt": artifact(Path(timing["run_dir"]) / "result.json"),
                       "metrics": timing["metrics"], "timing_data": timing_data, "constraints": timing["constraints"],
                       "protocol": timing["protocol"]},
            "source_file_hashes": source_manifest["files"], "family": spec["family"], "commit": spec["commit"],
            "repository": spec["repo"], "license_spdx": spec["license"]}


def main() -> None:
    if (RUN / "result.json").exists():
        raise FileExistsError(f"Refusing to overwrite pair result: {RUN / 'result.json'}")
    RECORDS.mkdir(parents=True, exist_ok=True)
    toolchain = discover_toolchain()
    if not toolchain["available"] or not toolchain["tools"].get("verilator"):
        raise RuntimeError("Pinned Yosys, Slang, Nangate45 and Verilator are required")
    provenance = verify_source_provenance()
    save(RUN / "source-manifest.json", provenance)
    vectors = write_vectors()
    contract = {"operation": "unsigned 32-bit addition modulo 2^32", "operand_width_bits": 32,
                "result_width_bits": 32, "all_operand_values_legal": True,
                "protocol": {"request": "valid/ready sampled on rising edge", "response": "one-cycle response valid pulse; no response backpressure",
                             "reset": "asynchronous active-low; clears wrapper state; SERV carry is cleared while idle over the reset clock edges",
                             "ibex_latency_cycles": 1, "serv_latency_cycles": 32,
                             "ibex_initiation_interval_cycles": 1, "serv_initiation_interval_cycles": 32},
                "shell_policy": "Candidate-specific latency/ready logic wraps unchanged source ALU blocks; each candidate sees the same ordered operand sequence.",
                "serial_bit_order": "SERV processes the least-significant bit first for 32 active cycles."}
    contract["sha256"] = digest(contract)
    save(RUN / "functional-contract.json", contract)
    formal = formal_pair(toolchain)
    simulation = run_joint_simulation(toolchain)
    candidates = {name: qualify_candidate(name, toolchain) for name in ("ibex", "serv")}
    sim_metrics = simulation["metrics"]
    for name, metrics_key in (("ibex", "ibex"), ("serv", "serv")):
        measured = sim_metrics[metrics_key]
        if measured["accepted_transactions"] != len(vectors) or measured["responses"] != len(vectors):
            raise ValueError(f"Transaction count mismatch for {name}")
        candidates[name]["functional"] = {"receipt": artifact(RECORDS / "functional-simulation-v1/result.json"),
                                           "metrics": measured}
    result = {"schema_version": "monolith-authentic-cross-family-architecture-pair-v1",
              "campaign_id": "serv-ibex-u32-add-pair-v2", "status": "qualified",
              "comparison_id": "serv__ibex__u32_add_serial_vs_parallel_v2",
              "functional_contract": {"id": "u32-add-mod-2^32-valid-ready-serial-parallel-v2", "sha256": contract["sha256"],
                                      "path": str((RUN / "functional-contract.json").resolve().relative_to(ROOT))},
              "functional_contract_receipt": artifact(RUN / "functional-contract.json"),
              "source_manifest": artifact(RUN / "source-manifest.json"), "source_manifest_data": provenance,
              "pair_formal_equivalence": {"status": formal["status"], "scope": formal["claim_limit"],
                                          "receipt": artifact(Path(formal["script"]["path"]).parent / "result.json")},
              "functional_simulation": {"status": simulation["status"], "scope": simulation["scope"],
                                       "metrics": simulation["metrics"], "receipt": artifact(RECORDS / "functional-simulation-v1/result.json")},
              "technology": {"library": artifact(LIBERTY), "library_sha256": sha(LIBERTY), "mapping_policy": "monolith-v03-constrained-abc-v1",
                             "mapping_constraints": {"driving_cell": "BUF_X1", "output_load_ff": 5.0}},
              "timing_policy": {"protocol": "monolith-v0.3-sequential-sta-v3", "reference_clock_period_ns": 100.0,
                                "clock_port": "clk", "reset_port": "reset_n", "reset_inactive_value": 1,
                                "input_delay_ns": 0.2, "input_min_delay_ns": 0.05, "output_delay_ns": 0.2,
                                "output_min_delay_ns": 0.0, "input_slew_ns": 0.05, "clock_slew_ns": 0.05,
                                "output_load_ff": 5.0, "setup_uncertainty_ns": 0.1, "hold_uncertainty_ns": 0.02,
                                "wire_load_model": "5K_hvratio_1_1", "physical_parasitics": False},
              "candidates": candidates,
              "claim_limits": ["Timing and area are Nangate45 pre-layout generic-library estimates without extracted parasitics, routing, power, or silicon evidence.",
                               "Candidate-to-mapped proofs are bounded to 40 cycles with async reset normalized for SAT; the pair-level SAT assertion checks one arbitrary transaction. Repeated transactions and reset-abort behavior are finite simulation.",
                               "The SERV candidate wraps the authentic SERV W=1 ALU in a local serial transaction controller; this is an explicitly authored integration shell, not the full SERV processor.",
                               "The Ibex candidate is the complete authentic Ibex ALU with ALU_ADD statically selected; other operators are outside this contract."],
              "toolchain": toolchain}
    save(RUN / "result.json", result)
    print(json.dumps({"status": result["status"], "comparison_id": result["comparison_id"],
                      "candidates": {name: {"area": value["synthesis"]["mapped_area_library_units"],
                                            "minimum_period_ns": value["timing"]["metrics"]["estimated_min_period_ns"],
                                            "operating_period_ns": value["timing"]["metrics"]["operating_period_ns"],
                                            "latency_cycles": value["functional"]["metrics"]["mean_latency_cycles"],
                                            "ii_cycles": value["functional"]["metrics"]["mean_initiation_interval_cycles"]}
                                     for name, value in candidates.items()}}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
