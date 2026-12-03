#!/usr/bin/env python3
"""Measure one pinned TMS systolic-multiplier configuration additively.

The upstream C++ testbench is copied into the receipt and changed only to use a
fixed RNG seed. RTL and upstream files remain untouched. Results are source
baselines, not architecture-ranking pairs.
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
SOURCE_ROOT = ROOT / "runs/monolith-v0.3/sources/audit-tms"
MANIFEST = SOURCE_ROOT / "audit-manifest.json"
OUT = TRACK / "source-expansion/tms-systolic-array-source-outcomes-v2"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
RTL_REL = ("rtl/topSystolicArray.sv", "rtl/systolicArray.sv", "rtl/pe.sv")
TB_REL = "tb/tb_topSystolicArray.cpp"
TOP = "topSystolicArray"
PARAMETERS = {"N": 4}
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TRACK / "training"))

from monolith.architecture_timing import run_sequential_timing  # noqa: E402
from monolith.nangate45_capacitance_repair import repair_netlist  # noqa: E402
from monolith.real_eda import _finish, _quote, _read, _run_yosys, _sources, discover_toolchain  # noqa: E402
from measure_sequential_source_timing import prove_postmap_equivalence  # noqa: E402
from qualify_alexforencich_dsp_source_outcomes_v2 import buff_area, rel, sha, run_timing  # noqa: E402


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != payload:
        raise FileExistsError(f"Refusing to overwrite a different receipt: {path}")
    path.write_text(payload)


def get_inputs() -> tuple[list[Path], Path, dict]:
    manifest = json.loads(MANIFEST.read_text())
    if (manifest.get("repository") != "https://github.com/tms4517/2D-Systolic-Array-Multiplier"
            or manifest.get("commit") != "d2eac0638b61c5f8bf4062bc636e774c61a38d8c"
            or manifest.get("license") != "MIT" or manifest.get("augmentation") is not False):
        raise ValueError("Pinned source manifest does not match this qualification")
    entries = {item["relative_path"]: item for item in manifest["source_files"]}
    files = [SOURCE_ROOT / path for path in RTL_REL]
    tb = SOURCE_ROOT / TB_REL
    for path in [*files, tb, SOURCE_ROOT / "LICENSE"]:
        relative = path.relative_to(SOURCE_ROOT).as_posix()
        item = entries.get(relative)
        if item is None or not path.is_file() or sha(path) != item["sha256"]:
            raise ValueError(f"Pinned input hash mismatch: {relative}")
    return files, tb, manifest


def run_behavioral_test(tb: Path, run_dir: Path, timeout: float) -> dict:
    run_dir.mkdir(parents=True, exist_ok=False)
    upstream = tb.read_text()
    old = "srand(time(NULL));"
    if upstream.count(old) != 1:
        raise ValueError("Upstream testbench RNG-seed location changed")
    derived = upstream.replace(old, "srand(1);")
    derived_tb = run_dir / "tb_topSystolicArray_deterministic.cpp"
    derived_tb.write_text(derived)
    diff = run_dir / "testbench-change.txt"
    diff.write_text("Only testbench change: srand(time(NULL)); -> srand(1);\n")
    toolchain = discover_toolchain()
    verilator = toolchain["tools"].get("verilator")
    if not verilator:
        result = {"status": "not_run", "reason": "Pinned Verilator is unavailable."}
        write_json(run_dir / "result.json", result)
        return result
    version = subprocess.run([verilator, "--version"], text=True, capture_output=True, timeout=15)
    obj = run_dir / "obj_dir"
    cmd = [verilator, "-Wall", "--trace", "--x-assign", "unique", "--x-initial", "unique",
           "--cc", f"-GN={PARAMETERS['N']}", "-CFLAGS", f"-DMATRIX_N={PARAMETERS['N']}",
           "--top-module", TOP, "--Mdir", str(obj),
           *[str(p) for p in get_inputs()[0]], "--exe", str(derived_tb)]
    start = time.monotonic()
    try:
        build = subprocess.run(cmd, cwd=run_dir, text=True, capture_output=True, timeout=timeout)
        (run_dir / "verilator.stdout").write_text(build.stdout)
        (run_dir / "verilator.stderr").write_text(build.stderr)
        if build.returncode == 0:
            compiled = subprocess.run(["make", "-C", str(obj), "-f", f"V{TOP}.mk", f"V{TOP}"],
                                      cwd=run_dir, text=True, capture_output=True, timeout=timeout)
        else:
            compiled = None
        if compiled:
            (run_dir / "build.stdout").write_text(compiled.stdout)
            (run_dir / "build.stderr").write_text(compiled.stderr)
        if compiled and compiled.returncode == 0:
            sim = subprocess.run([str(obj / f"V{TOP}")], cwd=run_dir, text=True,
                                 capture_output=True, timeout=timeout)
            (run_dir / "simulation.stdout").write_text(sim.stdout)
            (run_dir / "simulation.stderr").write_text(sim.stderr)
        else:
            sim = None
    except subprocess.TimeoutExpired as exc:
        result = {"status": "timeout", "elapsed_seconds": time.monotonic() - start,
                  "error": str(exc)}
        write_json(run_dir / "result.json", result)
        return result
    verified = None
    if sim:
        match = re.search(r"Test PASS \((\d+) matrices verified\)", sim.stdout)
        verified = int(match.group(1)) if match else None
    result = {
        "status": "passed" if sim and sim.returncode == 0 and verified and verified >= 10 else "failed",
        "upstream_testbench": rel(tb),
        "upstream_testbench_sha256": sha(tb),
        "derived_testbench": rel(derived_tb),
        "derived_testbench_sha256": sha(derived_tb),
        "seed_change": "srand(time(NULL)) replaced with srand(1); no stimulus/model/assertion changes",
        "rtl_parameters": PARAMETERS,
        "verified_matrix_count": verified,
        "minimum_required_matrix_count": 10,
        "verilator_version": version.stdout.strip(),
        "verilator_command": cmd,
        "verilator_return_code": build.returncode,
        "build_return_code": compiled.returncode if compiled else None,
        "simulation_return_code": sim.returncode if sim else None,
        "simulation_stdout_sha256": sha(run_dir / "simulation.stdout") if sim else None,
        "elapsed_seconds": time.monotonic() - start,
    }
    write_json(run_dir / "result.json", result)
    return result


def _read_for_eda(files: list[Path], filelists: dict) -> str:
    script = _read(files, TOP, parameters=PARAMETERS, frontend="slang", filelists=filelists)
    return script.replace("read_slang -F ", "read_slang --allow-use-before-declare -F ", 1)


def elaborate(files: list[Path], out: Path, timeout: float) -> dict:
    toolchain, filelists = discover_toolchain(), {}
    script = _read_for_eda(files, filelists)
    script += (f"hierarchy -check -top {TOP}\nproc\nflatten\nopt_clean\ncheck -assert\n"
               "write_json hierarchy.json\nwrite_verilog -noattr elaborated.v\n")
    spec = {"kind": "elaboration", "source": _sources(files), "top": TOP,
            "parameters": PARAMETERS, "frontend": "Slang; allow-use-before-declare for upstream declaration order",
            "toolchain": toolchain,
            "semantics": "No RTL initial blocks are used; asynchronous active-high reset is preserved."}
    result = _run_yosys(out, spec, script, ["hierarchy.json", "elaborated.v"],
                        timeout, True, toolchain, filelists)
    base = Path(result["run_dir"])
    return _finish(result, hierarchical_json=str(base / "hierarchy.json"),
                   netlist_json=str(base / "hierarchy.json"), rtl_path=str(base / "elaborated.v"),
                   interpretation="Elaboration graph for exact upstream RTL at N=4.")


def synthesize(files: list[Path], out: Path, timeout: float) -> dict:
    toolchain, filelists = discover_toolchain(), {}
    read_script = _read_for_eda(files, filelists)
    lib = _quote(LIBERTY.resolve())
    script = (read_script + f"hierarchy -check -top {TOP}\nsynth -top {TOP} -flatten -noabc\n"
              f"delete t:$scopeinfo\ndfflibmap -liberty {lib}\nabc -liberty {lib}\nclean\n"
              f"tee -o statistics.json stat -json -liberty {lib}\n"
              "write_verilog -noattr mapped.v\nwrite_json mapped.json\n")
    spec = {"kind": "synthesis", "source": _sources([*files, LIBERTY]), "top": TOP,
            "parameters": PARAMETERS, "frontend": "Slang; allow-use-before-declare for upstream declaration order",
            "liberty": str(LIBERTY.resolve()), "toolchain": toolchain,
            "constraints": "Yosys/ABC technology map to Nangate45 typical Liberty; pre-layout; no routing",
            "semantics": "Asynchronous active-high reset preserved; no RTL source edits."}
    result = _run_yosys(out, spec, script, ["statistics.json", "mapped.v", "mapped.json"],
                        timeout, True, toolchain, filelists)
    base = Path(result["run_dir"])
    metrics = {"cell_count": None, "cell_area_library_units": None,
               "critical_path_ns": None, "power_watts": None}
    if result["status"] == "complete":
        stats = json.loads((base / "statistics.json").read_text())
        design = stats.get("design") or stats.get("modules", {}).get("\\" + TOP) or stats.get("modules", {}).get(TOP) or {}
        metrics.update(cell_count=design.get("num_cells"), wire_bits=design.get("num_wire_bits"),
                       cell_area_library_units=design.get("area"), cell_types=design.get("num_cells_by_type", {}))
    return _finish(result, metrics=metrics, mapped_verilog=str(base / "mapped.v"),
                   mapped_json=str(base / "mapped.json"), stats_json=str(base / "statistics.json"),
                   label_quality_tier="eda_synthesis_estimate",
                   limitations=["Area is generic pre-layout Nangate45 mapped cell area.",
                                 "No placement, routing, extracted parasitics, power, or silicon evidence."])


def prove_source_to_final(files: list[Path], mapped: Path, synthesis_dir: Path, out: Path,
                         timeout: float) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    yosys = discover_toolchain()["tools"]["yosys"]
    q = lambda p: '"' + str(p.resolve()).replace("\\", "\\\\").replace('"', '\\"') + '"'
    proof = out / "equivalence.ys"
    proof.write_text(
        f"design -reset\nread_liberty -ignore_miss_func {q(LIBERTY)}\n"
        "read_slang --allow-use-before-declare -F sources_0.f\n"
        f"hierarchy -check -top {TOP}\nflatten\nproc\nmemory_map\nopt\nrename {TOP} source_gold\ndesign -stash gold\n"
        f"design -reset\nread_liberty -ignore_miss_func {q(LIBERTY)}\nread_verilog {q(mapped)}\n"
        f"hierarchy -check -top {TOP}\nflatten\nproc\nmemory_map\nopt\nrename {TOP} mapped_gate\ndesign -stash gate\n"
        "design -reset\ndesign -copy-from gold source_gold\ndesign -copy-from gate mapped_gate\n"
        "miter -equiv -make_assert source_gold mapped_gate source_miter\nhierarchy -check -top source_miter\n"
        "flatten\nproc\nmemory_map\nopt\nasync2sync\nopt\nsat -seq 2 -prove-asserts -set-init-zero -verify\nstat\n")
    log = out / "yosys.log"
    try:
        run = subprocess.run([yosys, "-ql", str(log), str(proof)], cwd=synthesis_dir,
                             capture_output=True, text=True, timeout=timeout)
        rc, stdout, stderr = run.returncode, run.stdout, run.stderr
    except subprocess.TimeoutExpired as exc:
        rc, stdout, stderr = None, "", str(exc)
    (out / "stdout.log").write_text(stdout)
    (out / "stderr.log").write_text(stderr)
    log_text = log.read_text(errors="replace") if log.exists() else ""
    result = {"status": "pass" if rc == 0 and "SAT proof finished - no model found" in log_text else "not_proven",
              "protocol": "source-to-final-postmap-sequential-mapping-fidelity-v1",
              "top": TOP, "parameters": PARAMETERS, "source_files": [rel(x) for x in files],
              "source_sha256": {rel(x): sha(x) for x in files},
              "mapped_netlist": rel(mapped), "mapped_netlist_sha256": sha(mapped),
              "scope": "Exact N=4 upstream source and exact final Nangate45-mapped netlist; two-cycle SAT after async2sync, zero initial state; mapping fidelity only.",
              "script": rel(proof), "script_sha256": sha(proof), "log": rel(log) if log.exists() else None,
              "log_sha256": sha(log) if log.exists() else None, "yosys_return_code": rc}
    write_json(out / "result.json", result)
    return result


def run_timing(netlist: Path, out: Path, timeout: float) -> dict:
    return run_sequential_timing(
        netlist, TOP, LIBERTY, out, clock_port="i_clk", reset_port="i_arst",
        reset_inactive_value=0,
        clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
        output_delay_ns=0.2, output_min_delay_ns=0.0, input_slew_ns=0.05,
        clock_slew_ns=0.05, output_load_ff=5.0, setup_uncertainty_ns=0.1,
        hold_uncertainty_ns=0.02, wire_load_model="5K_hvratio_1_1",
        timeout=timeout, resume=True)


def qualify(timeout: float, max_passes: int) -> dict:
    started = time.monotonic()
    files, tb, manifest = get_inputs()
    root = OUT / "tms_systolic_array__topSystolicArray__N4"
    root.mkdir(parents=True, exist_ok=False)
    behavior = run_behavioral_test(tb, root / "behavioral-test", timeout)
    elaboration = elaborate(files, root / "elaboration", timeout)
    synthesis = synthesize(files, root / "synthesis", timeout)
    if elaboration.get("status") != "complete" or synthesis.get("status") != "complete":
        raise RuntimeError(f"Elaboration/synthesis failed: {elaboration.get('status')}/{synthesis.get('status')}")
    original = Path(synthesis["mapped_verilog"])
    area_before = float(synthesis["metrics"]["cell_area_library_units"])
    current_netlist, timing = original, run_timing(original, root / "timing-original", timeout)
    repairs = []
    for index in range(1, max_passes + 1):
        if timing["measurement_status"] == "measured":
            break
        if timing["measurement_status"] != "design_rule_violations":
            break
        pass_dir = root / "repair" / f"pass-{index:02d}"
        log = Path(timing["log_path"])
        repaired = pass_dir / "mapped-buffered.v"
        receipt = repair_netlist(current_netlist, log, repaired, max_loads_per_buffer=3)
        eq = prove_postmap_equivalence(original, repaired, LIBERTY, TOP, pass_dir / "postmap-equivalence",
                                       timeout=timeout)
        recheck = run_timing(repaired, root / f"timing-repaired-pass-{index:02d}", timeout)
        repair = {"pass": index, "input_netlist_sha256": sha(current_netlist),
                  "buffered_netlist": rel(repaired), "buffered_netlist_sha256": sha(repaired),
                  "buffer_count": receipt["buffer_count"],
                  "repair_receipt": rel(repaired.with_suffix(repaired.suffix + ".repair.json")),
                  "repair_receipt_sha256": sha(repaired.with_suffix(repaired.suffix + ".repair.json")),
                  "postmap_equivalence": eq,
                  "timing_receipt": rel(root / f"timing-repaired-pass-{index:02d}" / "result.json"),
                  "timing_status": recheck["measurement_status"], "timing_metrics": recheck["metrics"]}
        repairs.append(repair)
        if eq["status"] != "pass":
            break
        current_netlist, timing = repaired, recheck
    direct = prove_source_to_final(files, current_netlist, Path(synthesis["run_dir"]),
                                  root / "source-to-final-mapped-proof", timeout)
    area_after = area_before + sum(int(x["buffer_count"]) for x in repairs) * buff_area()
    status = "timing_qualified" if (behavior["status"] == "passed" and
                                   timing["measurement_status"] == "measured" and direct["status"] == "pass") else "not_timing_qualified"
    record = {
        "schema_version": "monolith-authentic-source-outcome-v1",
        "record_id": "tms_systolic_array__topSystolicArray__N4",
        "provenance_tier": "A_authentic_open_source_RTL_baseline_additive",
        "source": {"family": "tms_systolic_array", "design_id": "tms_systolic_array__topSystolicArray__N4",
                   "top": TOP, "repository": manifest["repository"], "commit": manifest["commit"],
                   "license": manifest["license"], "manifest_path": rel(MANIFEST),
                   "manifest_sha256": sha(MANIFEST), "source_files": [
                       {"path": rel(p), "sha256": sha(p)} for p in files], "parameters": PARAMETERS,
                   "split_group": "tms_systolic_array", "split": "test"},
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
                   "reset_treatment": "Asynchronous active-high i_arst is explicitly constrained inactive for steady-state timing; the timing claim excludes reset transitions and recovery/removal.",
                   "final_netlist_sha256": sha(current_netlist), "electrical_repairs": repairs},
        "verification": {"source_simulation": behavior,
                          "source_to_final_mapped_bounded_equivalence": direct,
                          "proof_scope": "Two-cycle bounded mapping fidelity, not unbounded matrix-multiplier specification verification."},
        "ppa_outcome": {"mapped_cell_area_library_units_before_repair": area_before,
                        "mapped_cell_area_library_units_after_repair": area_after,
                        "mapped_cell_count_before_repair": synthesis["metrics"]["cell_count"],
                        "inserted_buffer_count": sum(int(x["buffer_count"]) for x in repairs),
                        "timing_status": timing["measurement_status"],
                        "estimated_min_period_ns": timing["metrics"].get("estimated_min_period_ns"),
                        "operating_period_ns": timing["metrics"].get("operating_period_ns"),
                        "estimated_frequency_hz": timing["metrics"].get("estimated_frequency_hz"),
                        "critical_setup_path_data_delay_ns": timing["metrics"].get("critical_setup_path_data_delay_ns"),
                        "latency_cycles": None, "throughput": None, "power_watts": None,
                        "physical_parasitics": False, "evaluation_runtime_seconds": time.monotonic() - started},
        "dataset_admission": {"eligible_for_real_source_baseline_catalog": behavior["status"] == "passed" and direct["status"] == "pass",
                              "eligible_for_same_spec_architecture_ranking": False,
                              "reason": "One authentic N=4 source baseline; no verified same-spec architecture alternative."},
        "limitations": ["Finite upstream matrix simulation and bounded source-to-map proof are different evidence scopes.",
                        "Nangate45 pre-layout estimates omit parasitics, placement, routing, power, and silicon data.",
                        "No same-spec alternative, workload latency, or throughput record is available."],
        "status": status,
    }
    write_json(root / "architecture-outcome.json", record)
    return {"record_id": record["record_id"], "record_path": rel(root / "architecture-outcome.json"),
            "record_sha256": sha(root / "architecture-outcome.json"), "status": status,
            "source_simulation_status": behavior["status"], "verified_matrix_count": behavior["verified_matrix_count"],
            "source_to_final_proof_status": direct["status"], "timing_status": timing["measurement_status"],
            "timing_metrics": timing["metrics"], "area_before_repair": area_before,
            "area_after_repair": area_after, "buffer_count": sum(int(x["buffer_count"]) for x in repairs),
            "evaluation_runtime_seconds": time.monotonic() - started}


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--max-repair-passes", type=int, default=4)
    args = parser.parse_args()
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing attempt: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    results, failures = [], []
    try:
        row = qualify(args.timeout, args.max_repair_passes)
        results.append(row)
        print(f"{row['record_id']}: {row['status']} behavior={row['source_simulation_status']} timing={row['timing_status']} proof={row['source_to_final_proof_status']}", flush=True)
    except Exception as exc:
        failures.append({"error": f"{type(exc).__name__}: {exc}"})
        print(f"ERROR {type(exc).__name__}: {exc}", flush=True)
    _, _, manifest = get_inputs()
    summary = {"schema_version": "monolith-authentic-source-family-addendum-v1",
               "dataset_id": "tms-systolic-array-source-outcomes-v2",
               "status": "complete" if len(results) == 1 and not failures else "incomplete",
               "pinned_source": {"repository": manifest["repository"], "commit": manifest["commit"],
                                 "license": manifest["license"], "manifest": rel(MANIFEST),
                                 "manifest_sha256": sha(MANIFEST)},
               "record_count": len(results), "timing_qualified_count": sum(x["status"] == "timing_qualified" for x in results),
               "source_to_final_mapping_proof_count": sum(x["source_to_final_proof_status"] == "pass" for x in results),
               "functional_simulation_pass_count": sum(x["source_simulation_status"] == "passed" for x in results),
               "same_spec_architecture_alternative_count": 0, "ranker_admission_count": 0,
               "split_policy": {"split_group": "tms_systolic_array", "split": "test", "historical_split_changed": False},
               "failures": failures, "records": results,
               "limitations": ["No architecture alternatives are included; records are source baselines only.",
                               "The upstream C++ testbench was made deterministic only by fixing its RNG seed.",
                               "Bounded mapping equivalence and finite simulation do not establish full unbounded specification correctness.",
                               "Nangate45 estimates are pre-layout and not silicon measurements."],
               "timing_protocol": "monolith-v0.3-sequential-sta-v3 with explicit i_arst inactive case analysis; no reset-transition or recovery/removal claim",
               "qualification_script": rel(Path(__file__)), "qualification_script_sha256": sha(Path(__file__))}
    write_json(OUT / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("status", "record_count", "timing_qualified_count", "source_to_final_mapping_proof_count", "functional_simulation_pass_count", "ranker_admission_count", "failures")}, indent=2))
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
