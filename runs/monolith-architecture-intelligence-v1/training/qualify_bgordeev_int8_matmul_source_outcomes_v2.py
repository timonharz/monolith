#!/usr/bin/env python3
"""Qualify a pinned same-spec sequential/systolic INT8 matrix-multiply pair.

All records are additive. The upstream RTL and frozen experiment directories
are read-only; simulation outputs, mapped netlists, timing runs, and proofs are
written under a new source-expansion directory.
"""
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
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
SOURCE_ROOT = ROOT / "runs/monolith-v0.3/sources/audit-bgordeev"
MANIFEST = SOURCE_ROOT / "audit-manifest.json"
OUT = TRACK / "source-expansion/bgordeev-int8-matmul-source-outcomes-v2"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
PARAMETERS = {"DATA_WIDTH": 8, "ACC_WIDTH": 32, "MATRIX_SIZE": 4}
TESTBENCH = SOURCE_ROOT / "tb/tb_matmul_top.sv"
RTL_ALL = tuple(sorted((SOURCE_ROOT / "rtl").glob("*.sv")))
VARIANTS = (
    {"top": "sequential_matmul", "files": ("rtl/sequential_matmul.sv",),
     "record_id": "bgordeev_int8_matmul__sequential_matmul__N4"},
    {"top": "matmul_controller", "files": ("rtl/matmul_controller.sv", "rtl/systolic_array.sv", "rtl/systolic_pe.sv"),
     "record_id": "bgordeev_int8_matmul__matmul_controller__N4"},
)
PAIR_ID = "bgordeev_int8_matmul__sequential_vs_systolic__N4"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TRACK / "training"))

from monolith.architecture_timing import run_sequential_timing  # noqa: E402
from monolith.nangate45_capacitance_repair import repair_netlist  # noqa: E402
from monolith.real_eda import _finish, _quote, _read, _run_yosys, _sources, discover_toolchain  # noqa: E402
from measure_sequential_source_timing import prove_postmap_equivalence  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != payload:
            raise FileExistsError(f"Refusing to overwrite a different receipt: {path}")
        return
    path.write_text(payload)


def liberty_buf_area() -> float:
    text = LIBERTY.read_text()
    cell = re.search(r"cell\s*\(BUF_X1\)\s*\{(?P<body>.*?)\n\s*\}", text, re.S)
    area = re.search(r"\barea\s*:\s*([0-9.]+)\s*;", cell.group("body")) if cell else None
    if not area:
        raise ValueError("Pinned Nangate45 Liberty does not define BUF_X1 area")
    return float(area.group(1))


def pinned_inputs() -> tuple[dict, list[Path]]:
    manifest = json.loads(MANIFEST.read_text())
    if (manifest.get("repository") != "https://github.com/bgordeev/int8-systolic-matmul-fpga"
            or manifest.get("commit") != "2c157ccab1daa885d7b173046803f3239d2fb53a"
            or manifest.get("license") != "MIT" or manifest.get("augmentation") is not False):
        raise ValueError("Pinned source manifest does not match the qualified MIT source")
    entries = {item["relative_path"]: item for item in manifest["source_files"]}
    selected = [SOURCE_ROOT / variant_path for variant in VARIANTS for variant_path in variant["files"]]
    required = [*selected, *RTL_ALL, TESTBENCH, SOURCE_ROOT / "LICENSE",
                SOURCE_ROOT / "scripts/verify_results.py",
                SOURCE_ROOT / "vectors/A_matrix.hex", SOURCE_ROOT / "vectors/B_matrix.hex",
                SOURCE_ROOT / "vectors/C_expected.hex"]
    for path in required:
        relative = path.relative_to(SOURCE_ROOT).as_posix()
        item = entries.get(relative)
        if item is None or not path.is_file() or sha(path) != item["sha256"]:
            raise ValueError(f"Pinned source or test input hash mismatch: {relative}")
    return manifest, selected


def run_behavioral_test(out: Path, manifest: dict, timeout: float) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    original = TESTBENCH.read_text()
    decl_old = "  int seq_cycles, sys_cycles;"
    decl_new = decl_old + "\n  int unsigned deterministic_seed, random_seed_sink;"
    start_old = "  initial begin\n    // Waveform dump."
    start_new = ("  initial begin\n"
                 "    deterministic_seed = 32'h4d4f4e4f;\n"
                 "    random_seed_sink = $urandom(deterministic_seed);\n"
                 "    // Waveform dump.")
    if original.count(decl_old) != 1 or original.count(start_old) != 1:
        raise ValueError("Pinned upstream testbench changed at the deterministic seed insertion points")
    derived = original.replace(decl_old, decl_new, 1).replace(start_old, start_new, 1)
    derived_tb = out / "tb_matmul_top_deterministic.sv"
    derived_tb.write_text(derived)
    write_json(out / "testbench-derivation.json", {
        "upstream_testbench": rel(TESTBENCH), "upstream_sha256": sha(TESTBENCH),
        "derived_testbench": rel(derived_tb), "derived_sha256": sha(derived_tb),
        "change": "Seed the testbench process RNG with 0x4d4f4e4f; no RTL, oracle, assertions, or test cases changed.",
        "seed_hex": "0x4d4f4e4f"})
    vectors = out / "vectors"
    vectors.mkdir()
    for name in ("A_matrix.hex", "B_matrix.hex", "C_expected.hex"):
        shutil.copy2(SOURCE_ROOT / "vectors" / name, vectors / name)
    scripts = out / "scripts"
    scripts.mkdir()
    shutil.copy2(SOURCE_ROOT / "scripts/verify_results.py", scripts / "verify_results.py")

    toolchain = discover_toolchain()
    tools = toolchain["tools"]
    iv = subprocess.run([tools["iverilog"], "-V"], text=True, capture_output=True, timeout=15)
    vv = subprocess.run([tools["vvp"], "-V"], text=True, capture_output=True, timeout=15)
    sim_path = out / "sim.vvp"
    command = [tools["iverilog"], "-g2012", "-s", "tb_matmul_top", "-o", str(sim_path),
               *[str(path) for path in RTL_ALL], str(derived_tb)]
    started = time.monotonic()
    build = subprocess.run(command, cwd=out, text=True, capture_output=True, timeout=timeout)
    (out / "iverilog.stdout").write_text(build.stdout)
    (out / "iverilog.stderr").write_text(build.stderr)
    if build.returncode:
        raise RuntimeError(f"Icarus compile failed ({build.returncode}): {build.stderr[-1200:]}")
    sim = subprocess.run([tools["vvp"], str(sim_path)], cwd=out,
                         text=True, capture_output=True, timeout=timeout)
    (out / "simulation.stdout").write_text(sim.stdout)
    (out / "simulation.stderr").write_text(sim.stderr)
    python = subprocess.run([sys.executable, str(scripts / "verify_results.py")], cwd=out,
                            text=True, capture_output=True, timeout=timeout)
    (out / "python-oracle.stdout").write_text(python.stdout)
    (out / "python-oracle.stderr").write_text(python.stderr)
    counts = re.search(r"tb_matmul_top: (\d+) passed, (\d+) failed", sim.stdout)
    latencies = re.search(r"Latency, hex test: sequential = (\d+) cycles, systolic = (\d+) cycles", sim.stdout)
    passed = (sim.returncode == 0 and python.returncode == 0 and counts is not None
              and counts.groups() == ("14", "0") and latencies is not None
              and "ALL TESTS PASS" in sim.stdout and "PASS: all 16 elements" in python.stdout)
    result = {
        "status": "passed" if passed else "failed",
        "repository": manifest["repository"], "commit": manifest["commit"],
        "upstream_testbench": rel(TESTBENCH), "upstream_testbench_sha256": sha(TESTBENCH),
        "derived_testbench": rel(derived_tb), "derived_testbench_sha256": sha(derived_tb),
        "testbench_change": "Only deterministic test RNG initialization; the 14 upstream checks and golden models are unchanged.",
        "iverilog_version": iv.stdout.strip().splitlines()[0] if iv.stdout else iv.stderr.strip().splitlines()[0],
        "vvp_version": vv.stdout.strip().splitlines()[0] if vv.stdout else vv.stderr.strip().splitlines()[0],
        "iverilog_command": command, "iverilog_return_code": build.returncode,
        "simulation_return_code": sim.returncode, "python_oracle_return_code": python.returncode,
        "test_count": int(counts.group(1)) if counts else None,
        "failed_test_count": int(counts.group(2)) if counts else None,
        "latency_cycles": {"sequential_matmul": int(latencies.group(1)) if latencies else None,
                           "matmul_controller": int(latencies.group(2)) if latencies else None},
        "throughput_basis": "One matrix-multiply transaction per measured testbench latency; both variants use N=4, signed INT8 inputs, INT32 accumulation.",
        "simulation_stdout_sha256": sha(out / "simulation.stdout"),
        "python_oracle_stdout_sha256": sha(out / "python-oracle.stdout"),
        "elapsed_seconds": time.monotonic() - started,
    }
    write_json(out / "result.json", result)
    if not passed:
        raise RuntimeError("The upstream-derived same-spec behavioral campaign failed; see result.json and logs")
    return result


def read_script(files: list[Path], top: str, filelists: dict) -> str:
    script = _read(files, top, parameters=PARAMETERS, frontend="slang", filelists=filelists)
    return script.replace("read_slang -F ", "read_slang --allow-use-before-declare -F ", 1)


def elaborate(files: list[Path], top: str, out: Path, timeout: float) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    filelists = {}
    script = read_script(files, top, filelists)
    script += (f"hierarchy -check -top {top}\nproc\nflatten\nopt_clean\ncheck -assert\n"
               "write_json hierarchy.json\nwrite_verilog -noattr elaborated.v\n")
    spec = {"kind": "elaboration", "source": _sources(files), "top": top,
            "parameters": PARAMETERS, "frontend": "Slang exact upstream RTL",
            "toolchain": discover_toolchain(),
            "interpretation": "Flattened hierarchy graph for the standalone engine top."}
    result = _run_yosys(out, spec, script, ["hierarchy.json", "elaborated.v"],
                        timeout, True, discover_toolchain(), filelists)
    base = Path(result["run_dir"])
    return _finish(result, hierarchical_json=str(base / "hierarchy.json"),
                   netlist_json=str(base / "hierarchy.json"), rtl_path=str(base / "elaborated.v"))


def synthesize(files: list[Path], top: str, out: Path, timeout: float) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    filelists = {}
    read = read_script(files, top, filelists)
    lib = _quote(LIBERTY.resolve())
    script = (read + f"hierarchy -check -top {top}\nsynth -top {top} -flatten -noabc\n"
              f"delete t:$scopeinfo\ndfflibmap -liberty {lib}\nabc -liberty {lib}\nclean\n"
              f"tee -o statistics.json stat -json -liberty {lib}\n"
              "write_verilog -noattr mapped.v\nwrite_json mapped.json\n")
    spec = {"kind": "synthesis", "source": _sources([*files, LIBERTY]), "top": top,
            "parameters": PARAMETERS, "frontend": "Slang exact upstream RTL",
            "liberty": str(LIBERTY.resolve()), "toolchain": discover_toolchain(),
            "constraints": "Yosys/ABC Nangate45 typical technology map; pre-layout; no source changes"}
    result = _run_yosys(out, spec, script, ["statistics.json", "mapped.v", "mapped.json"],
                        timeout, True, discover_toolchain(), filelists)
    base = Path(result["run_dir"])
    metrics = {"cell_count": None, "wire_bits": None, "cell_area_library_units": None, "cell_types": {}}
    if result["status"] == "complete":
        stats = json.loads((base / "statistics.json").read_text())
        design = stats.get("design") or stats.get("modules", {}).get("\\" + top) or stats.get("modules", {}).get(top) or {}
        metrics = {"cell_count": design.get("num_cells"), "wire_bits": design.get("num_wire_bits"),
                   "cell_area_library_units": design.get("area"),
                   "cell_types": design.get("num_cells_by_type", {})}
    return _finish(result, metrics=metrics, mapped_verilog=str(base / "mapped.v"),
                   mapped_json=str(base / "mapped.json"), stats_json=str(base / "statistics.json"),
                   label_quality_tier="eda_synthesis_estimate",
                   limitations=["Nangate45 mapped area is pre-layout cell area; no placement or route.",
                                 "No extracted parasitics, power, or silicon result is measured."])


def prove_source_to_final(files: list[Path], top: str, mapped: Path, synthesis_dir: Path,
                          out: Path, timeout: float) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    filelists = {}
    source_read = read_script(files, top, filelists)
    proof = out / "equivalence.ys"
    proof.write_text(
        f"design -reset\nread_liberty -ignore_miss_func {_quote(LIBERTY.resolve())}\n"
        + source_read +
        f"hierarchy -check -top {top}\nflatten\nproc\nmemory_map\nopt\nrename {top} source_gold\ndesign -stash gold\n"
        f"design -reset\nread_liberty -ignore_miss_func {_quote(LIBERTY.resolve())}\n"
        f"read_verilog {_quote(mapped.resolve())}\nhierarchy -check -top {top}\nflatten\nproc\nmemory_map\nopt\n"
        f"rename {top} mapped_gate\ndesign -stash gate\ndesign -reset\n"
        "design -copy-from gold source_gold\ndesign -copy-from gate mapped_gate\n"
        "miter -equiv -make_assert source_gold mapped_gate source_miter\n"
        "hierarchy -check -top source_miter\nflatten\nproc\nmemory_map\nopt\nasync2sync\nopt\n"
        "sat -seq 2 -prove-asserts -set-init-zero -set-at 1 in_rst_n 0 -set-at 2 in_rst_n 1 -verify\nstat\n")
    for name, contents in filelists.items():
        (out / name).write_text(contents)
    log = out / "yosys.log"
    tool = discover_toolchain()["tools"]["yosys"]
    try:
        run = subprocess.run([tool, "-ql", str(log), str(proof)], cwd=out,
                             capture_output=True, text=True, timeout=timeout)
        rc, stdout, stderr = run.returncode, run.stdout, run.stderr
    except subprocess.TimeoutExpired as exc:
        rc, stdout = None, ""
        stderr = str(exc)
    log_text = log.read_text(errors="replace") if log.exists() else ""
    result = {"status": "pass" if rc == 0 and "SAT proof finished - no model found" in log_text else "not_proven",
              "protocol": "source-to-final-postmap-reset-initialized-sequential-mapping-fidelity-v1",
              "top": top, "parameters": PARAMETERS, "source_files": [rel(path) for path in files],
              "source_sha256": {rel(path): sha(path) for path in files},
              "mapped_netlist": rel(mapped), "mapped_netlist_sha256": sha(mapped),
              "scope": "Exact source-to-final Nangate45 mapped top; two-cycle SAT after async2sync and zero initial state; step 1 asserts active-low rst_n and step 2 deasserts it to align source binary idle state with mapped one-hot FSM state. Mapping fidelity only; not an unbounded functional proof.",
              "script": rel(proof), "script_sha256": sha(proof),
              "log": rel(log) if log.exists() else None, "log_sha256": sha(log) if log.exists() else None,
              "yosys_stdout": stdout, "yosys_stderr": stderr, "yosys_return_code": rc}
    write_json(out / "result.json", result)
    return result


def run_timing(netlist: Path, top: str, out: Path, timeout: float) -> dict:
    return run_sequential_timing(
        netlist, top, LIBERTY, out, clock_port="clk", reset_port="rst_n",
        reset_inactive_value=1, clock_period_ns=100.0, input_delay_ns=0.2,
        input_min_delay_ns=0.05, output_delay_ns=0.2, output_min_delay_ns=0.0,
        input_slew_ns=0.05, clock_slew_ns=0.05, output_load_ff=5.0,
        setup_uncertainty_ns=0.1, hold_uncertainty_ns=0.02,
        wire_load_model="5K_hvratio_1_1", timeout=timeout, resume=True)


def qualify_variant(variant: dict, simulation: dict, timeout: float, max_passes: int) -> dict:
    started = time.monotonic()
    top, record_id = variant["top"], variant["record_id"]
    files = [SOURCE_ROOT / path for path in variant["files"]]
    root = OUT / record_id
    root.mkdir(parents=True, exist_ok=False)
    elaboration = elaborate(files, top, root / "elaboration", timeout)
    synthesis = synthesize(files, top, root / "synthesis", timeout)
    if elaboration.get("status") != "complete" or synthesis.get("status") != "complete":
        raise RuntimeError(f"Elaboration/synthesis did not complete for {record_id}")
    original = Path(synthesis["mapped_verilog"])
    area_before = float(synthesis["metrics"]["cell_area_library_units"])
    current_netlist = original
    timing = run_timing(original, top, root / "timing-original", timeout)
    repairs = []
    for index in range(1, max_passes + 1):
        if timing["measurement_status"] == "measured":
            break
        if timing["measurement_status"] != "design_rule_violations":
            break
        repair_dir = root / "repair" / f"pass-{index:02d}"
        repaired = repair_dir / "mapped-buffered.v"
        repair = repair_netlist(current_netlist, Path(timing["log_path"]), repaired,
                                max_loads_per_buffer=3)
        eq = prove_postmap_equivalence(original, repaired, LIBERTY, top,
                                       repair_dir / "postmap-equivalence", timeout=int(timeout))
        timing_after = run_timing(repaired, top, root / f"timing-repaired-pass-{index:02d}", timeout)
        repairs.append({"pass": index, "input_netlist_sha256": sha(current_netlist),
                        "buffered_netlist": rel(repaired), "buffered_netlist_sha256": sha(repaired),
                        "buffer_count": repair["buffer_count"],
                        "repair_receipt": rel(repaired.with_suffix(repaired.suffix + ".repair.json")),
                        "repair_receipt_sha256": sha(repaired.with_suffix(repaired.suffix + ".repair.json")),
                        "postmap_equivalence": eq,
                        "timing_receipt": rel(root / f"timing-repaired-pass-{index:02d}" / "result.json"),
                        "timing_status": timing_after["measurement_status"],
                        "timing_metrics": timing_after["metrics"]})
        if eq["status"] != "pass":
            break
        current_netlist, timing = repaired, timing_after
    proof = prove_source_to_final(files, top, current_netlist, Path(synthesis["run_dir"]),
                                  root / "source-to-final-mapped-proof", int(timeout))
    buffers = sum(int(item["buffer_count"]) for item in repairs)
    area_after = area_before + buffers * liberty_buf_area()
    sim_variant = "sequential_matmul" if top == "sequential_matmul" else "matmul_controller"
    cycles = simulation["latency_cycles"][sim_variant]
    qualified = (simulation["status"] == "passed" and timing["measurement_status"] == "measured"
                 and proof["status"] == "pass" and all(r["postmap_equivalence"]["status"] == "pass" for r in repairs))
    min_period = timing["metrics"].get("estimated_min_period_ns")
    derived_tx_s = (1e9 / (cycles * min_period)) if qualified and min_period and cycles else None
    record = {
        "schema_version": "monolith-authentic-source-outcome-v1",
        "record_id": record_id,
        "provenance_tier": "A_authentic_open_source_same_spec_architecture_pair",
        "source": {"family": "bgordeev_int8_matmul", "design_id": record_id, "top": top,
                   "repository": "https://github.com/bgordeev/int8-systolic-matmul-fpga",
                   "commit": "2c157ccab1daa885d7b173046803f3239d2fb53a", "license": "MIT",
                   "manifest_path": rel(MANIFEST), "manifest_sha256": sha(MANIFEST),
                   "source_files": [{"path": rel(path), "sha256": sha(path)} for path in files],
                   "parameters": PARAMETERS, "split_group": "bgordeev_int8_matmul", "split": "test",
                   "matched_specification_id": "int8-signed-matmul-N4-acc32-single-start-done"},
        "architecture_graph": {"path": rel(Path(elaboration["hierarchical_json"])),
                               "sha256": sha(Path(elaboration["hierarchical_json"])),
                               "elaboration_receipt": rel(root / "elaboration" / "result.json"),
                               "elaboration_receipt_sha256": sha(root / "elaboration" / "result.json")},
        "synthesis": {"receipt": rel(root / "synthesis" / "result.json"),
                      "receipt_sha256": sha(root / "synthesis" / "result.json"),
                      "mapped_netlist": rel(original), "mapped_netlist_sha256": sha(original),
                      "mapped_cell_count": synthesis["metrics"]["cell_count"],
                      "mapped_cell_area_library_units": area_before,
                      "technology": "Nangate45 typical", "stage": "Yosys/ABC pre-layout technology mapping"},
        "timing": {"receipt": rel(root / ("timing-original" if not repairs else f"timing-repaired-pass-{len(repairs):02d}") / "result.json"),
                   "status": timing["measurement_status"], "metrics": timing["metrics"],
                   "constraints": timing["constraints"],
                   "reset_treatment": "Asynchronous active-low rst_n is explicitly constrained inactive for steady-state timing; reset transitions and recovery/removal are outside this timing claim.",
                   "final_netlist_sha256": sha(current_netlist), "electrical_repairs": repairs},
        "verification": {"shared_upstream_behavioral_test": simulation,
                         "source_to_final_mapped_bounded_equivalence": proof,
        "proof_scope": "Finite upstream-derived arithmetic/transaction checks plus two-cycle mapping-fidelity SAT after an explicit active-low reset cycle and release; not an unbounded proof of the matrix-multiply specification."},
        "ppa_outcome": {"matched_specification_id": "int8-signed-matmul-N4-acc32-single-start-done",
                        "mapped_cell_area_library_units_before_repair": area_before,
                        "mapped_cell_area_library_units_after_repair": area_after,
                        "mapped_cell_count_before_repair": synthesis["metrics"]["cell_count"],
                        "inserted_buffer_count": buffers, "timing_status": timing["measurement_status"],
                        "estimated_min_period_ns": min_period,
                        "operating_period_ns": timing["metrics"].get("operating_period_ns"),
                        "estimated_frequency_hz": timing["metrics"].get("estimated_frequency_hz"),
                        "critical_setup_path_data_delay_ns": timing["metrics"].get("critical_setup_path_data_delay_ns"),
                        "latency_cycles": cycles, "transaction_throughput_at_estimated_min_period_per_second": derived_tx_s,
                        "power_watts": None, "physical_parasitics": False,
                        "evaluation_runtime_seconds": time.monotonic() - started},
        "dataset_admission": {"eligible_for_real_source_baseline_catalog": qualified,
                              "eligible_for_same_spec_architecture_ranking": qualified,
                              "matched_pair_id": PAIR_ID,
                              "reason": "One of two authentic N=4 INT8/INT32 implementations; ranking eligibility requires both pair members to pass upstream-derived arithmetic checks, source-to-map proof, and clean Nangate45 timing."},
        "limitations": ["Behavior checks cover the pinned finite test set and repeated start/done transactions; they are not an unbounded functional proof.",
                        "Mapping SAT is bounded mapping fidelity, not proof of matrix-multiply semantics.",
                        "Nangate45 area/timing are pre-layout estimates without parasitics, routing, power, or silicon data.",
                        "Derived transaction rate combines finite-test cycle latency and pre-layout minimum-period estimate; it is not a silicon throughput result."],
        "status": "timing_qualified" if qualified else "not_timing_qualified",
    }
    write_json(root / "architecture-outcome.json", record)
    return {"record_id": record_id, "record_path": rel(root / "architecture-outcome.json"),
            "record_sha256": sha(root / "architecture-outcome.json"), "status": record["status"],
            "top": top, "timing_status": timing["measurement_status"], "proof_status": proof["status"],
            "latency_cycles": cycles, "area_before_repair": area_before,
            "area_after_repair": area_after, "buffer_count": buffers,
            "timing_metrics": timing["metrics"], "elapsed_seconds": time.monotonic() - started}


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--max-repair-passes", type=int, default=4)
    args = parser.parse_args()
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing attempt: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    failures = []
    rows = []
    try:
        manifest, _ = pinned_inputs()
        behavioral = run_behavioral_test(OUT / "shared-behavioral-test", manifest, args.timeout)
        for variant in VARIANTS:
            row = qualify_variant(variant, behavioral, args.timeout, args.max_repair_passes)
            rows.append(row)
            print(f"{row['record_id']}: {row['status']} timing={row['timing_status']} proof={row['proof_status']} area={row['area_after_repair']:.3f}", flush=True)
    except Exception as exc:
        failures.append({"error": f"{type(exc).__name__}: {exc}"})
        print(f"ERROR {type(exc).__name__}: {exc}", flush=True)
    pair = None
    if len(rows) == 2:
        by_top = {row["top"]: row for row in rows}
        same_spec = all(row["status"] == "timing_qualified" and row["proof_status"] == "pass" for row in rows)
        seq, systolic = by_top["sequential_matmul"], by_top["matmul_controller"]
        pair = {"schema_version": "monolith-matched-source-architecture-comparison-v1",
                "pair_id": PAIR_ID, "status": "qualified_same_spec_pair" if same_spec else "incomplete_pair",
                "repository": manifest["repository"], "commit": manifest["commit"], "license": manifest["license"],
                "specification": {"operation": "C=A*B signed INT8 matrix multiply", "matrix_size": 4,
                                  "accumulator_width": 32, "interface": "single start/done; row-major result"},
                "shared_behavioral_test": rel(OUT / "shared-behavioral-test" / "result.json"),
                "alternatives": {"sequential": seq, "systolic": systolic},
                "comparison": {"latency_speedup_systolic_over_sequential": seq["latency_cycles"] / systolic["latency_cycles"],
                               "area_ratio_systolic_over_sequential": systolic["area_after_repair"] / seq["area_after_repair"] if seq["area_after_repair"] else None,
                               "min_period_ratio_systolic_over_sequential": systolic["timing_metrics"].get("estimated_min_period_ns") / seq["timing_metrics"].get("estimated_min_period_ns") if seq["timing_metrics"].get("estimated_min_period_ns") and systolic["timing_metrics"].get("estimated_min_period_ns") else None,
                               "transaction_throughput_ratio_systolic_over_sequential": (seq["latency_cycles"] / systolic["latency_cycles"] * seq["timing_metrics"].get("estimated_min_period_ns") / systolic["timing_metrics"].get("estimated_min_period_ns")) if seq["timing_metrics"].get("estimated_min_period_ns") and systolic["timing_metrics"].get("estimated_min_period_ns") else None},
                "ranker_label_admission": same_spec,
                "limitations": ["Only one N=4 same-spec architecture pair from one source family is available; do not train or claim cross-family generalization from this pair.",
                                "Timing is a Nangate45 pre-layout estimate with standard steady-state inactive-reset case analysis.",
                                "The upstream finite simulation checks do not prove the full specification unboundedly."]}
        write_json(OUT / "matched-pair.json", pair)
    summary = {"schema_version": "monolith-authentic-source-family-addendum-v1",
               "dataset_id": "bgordeev-int8-matmul-source-outcomes-v2",
               "status": "complete" if len(rows) == 2 and not failures and pair and pair["status"] == "qualified_same_spec_pair" else "incomplete",
               "pinned_source": {"repository": "https://github.com/bgordeev/int8-systolic-matmul-fpga",
                                 "commit": "2c157ccab1daa885d7b173046803f3239d2fb53a", "license": "MIT",
                                 "manifest": rel(MANIFEST), "manifest_sha256": sha(MANIFEST)},
               "record_count": len(rows), "timing_qualified_count": sum(x["status"] == "timing_qualified" for x in rows),
               "source_to_final_mapping_proof_count": sum(x["proof_status"] == "pass" for x in rows),
               "functional_simulation_pass_count": 2 if rows and behavioral.get("status") == "passed" else 0,
               "same_spec_architecture_alternative_count": 1 if pair and pair["ranker_label_admission"] else 0,
               "ranker_admission_count": 1 if pair and pair["ranker_label_admission"] else 0,
               "split_policy": {"split_group": "bgordeev_int8_matmul", "split": "test", "historical_split_changed": False},
               "shared_behavioral_test": rel(OUT / "shared-behavioral-test" / "result.json") if (OUT / "shared-behavioral-test" / "result.json").exists() else None,
               "matched_pair": rel(OUT / "matched-pair.json") if pair else None,
               "records": rows, "failures": failures,
               "limitations": ["The upstream-derived bench checks 14 arithmetic/cross-engine assertions and repeated start/done transactions; reset is checked at initialization only.",
                               "Per-design SAT proves only two-cycle source-to-map fidelity, not unbounded matrix-multiply correctness.",
                               "OpenSTA uses a 100 ns reference clock, 0.2 ns input/output delays, 0.05 ns transition, 5 fF loads, 0.1/0.02 ns uncertainties, and the 5K_hvratio_1_1 wire-load model; constraints are identical for both variants.",
                               "Nangate45 results are pre-layout without routing, parasitics, power, or silicon data.",
                               "One matched pair is initial ranking data only; no training was started."],
               "qualification_script": rel(Path(__file__)), "qualification_script_sha256": sha(Path(__file__))}
    write_json(OUT / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("status", "record_count", "timing_qualified_count", "source_to_final_mapping_proof_count", "functional_simulation_pass_count", "same_spec_architecture_alternative_count", "ranker_admission_count", "failures")}, indent=2))
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
