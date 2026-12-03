#!/usr/bin/env python3
"""Create additive, provenance-linked Nangate45 outcomes for the pinned CIC RTL.

This v6 attempt extends the existing Alex Forencich DSP source family without
rewriting any earlier measurements or changing its historical family split.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
SOURCE_ROOT = ROOT / "runs/monolith-v0.3/sources/dsp"
INSPECTION = SOURCE_ROOT / "inspection-manifest.json"
OUT = TRACK / "source-expansion/alexforencich-dsp-source-outcomes-v6"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TRACK / "training"))

from monolith.architecture_timing import run_sequential_timing  # noqa: E402
from monolith.real_eda import (  # noqa: E402
    _finish,
    _quote,
    _read,
    _run_yosys,
    _sources,
    discover_toolchain,
)
from measure_sequential_source_timing import prove_postmap_equivalence  # noqa: E402
from qualify_alexforencich_dsp_source_outcomes_v2 import (  # noqa: E402
    buff_area,
    rel,
    run_timing,
    sha,
)


DESIGNS = (
    ("cic_decimator", "rtl/cic_decimator.v", "tb/test_cic_decimator.py",
     {"WIDTH": 16, "RMAX": 4, "M": 1, "N": 2, "REG_WIDTH": 20}),
    ("cic_interpolator", "rtl/cic_interpolator.v", "tb/test_cic_interpolator.py",
     {"WIDTH": 16, "RMAX": 4, "M": 1, "N": 2, "REG_WIDTH": 18}),
)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != payload:
        raise FileExistsError(f"Refusing to overwrite a different receipt: {path}")
    path.write_text(payload)


def run_initial_timing(netlist: Path, top: str, out: Path, timeout: float) -> dict:
    return run_sequential_timing(
        netlist, top, LIBERTY, out, clock_port="clk", reset_port=None,
        clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
        output_delay_ns=0.2, output_min_delay_ns=0.0, input_slew_ns=0.05,
        clock_slew_ns=0.05, output_load_ff=5.0, setup_uncertainty_ns=0.1,
        hold_uncertainty_ns=0.02, wire_load_model="5K_hvratio_1_1",
        timeout=timeout, resume=True,
    )


def map_proof_verilog(top: str, source: Path, mapped: Path, synthesis_dir: Path,
                      out: Path, timeout: float) -> dict:
    """Prove source-to-map fidelity with zero state and ignored RTL init blocks."""
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite proof: {out}")
    out.mkdir(parents=True, exist_ok=False)
    yosys = discover_toolchain()["tools"]["yosys"]
    q = lambda p: '"' + str(p.resolve()).replace("\\", "\\\\").replace('"', '\\"') + '"'
    script = out / "equivalence.ys"
    script.write_text(
        f"design -reset\nread_liberty -ignore_miss_func {q(LIBERTY)}\nread_slang --ignore-initial -F sources_0.f\n"
        f"hierarchy -check -top {top}\nflatten\nproc\nmemory_map\nopt\nrename {top} source_gold\ndesign -stash gold\n"
        f"design -reset\nread_liberty -ignore_miss_func {q(LIBERTY)}\nread_verilog {q(mapped)}\n"
        f"hierarchy -check -top {top}\nflatten\nproc\nmemory_map\nopt\nrename {top} mapped_gate\ndesign -stash gate\n"
        "design -reset\ndesign -copy-from gold source_gold\ndesign -copy-from gate mapped_gate\n"
        "miter -equiv -make_assert source_gold mapped_gate source_miter\n"
        "hierarchy -check -top source_miter\nflatten\nproc\nmemory_map\nopt\nasync2sync\nopt\n"
        "sat -seq 2 -prove-asserts -set-init-zero -verify\nstat\n"
    )
    log = out / "yosys.log"
    try:
        proc = subprocess.run([yosys, "-ql", str(log), str(script)], cwd=synthesis_dir,
                              capture_output=True, text=True, timeout=timeout)
        rc, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        rc = None
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    (out / "stdout.log").write_text(stdout)
    (out / "stderr.log").write_text(stderr)
    log_text = log.read_text(errors="replace") if log.exists() else ""
    result = {
        "protocol": "monolith-source-to-postmap-nangate45-sequential-equivalence-v1",
        "status": "pass" if rc == 0 and "SAT proof finished - no model found" in log_text else "not_proven",
        "top": top,
        "frontend": "slang with explicit upstream testbench parameters and --ignore-initial; SAT assumes zero state",
        "source": rel(source),
        "source_sha256": sha(source),
        "mapped_netlist": rel(mapped),
        "mapped_netlist_sha256": sha(mapped),
        "scope": "Exact parameterized source to exact mapped netlist; memories are expanded before two-cycle SAT; initial blocks ignored and zero initial state assumed; mapping fidelity only.",
        "script": rel(script),
        "script_sha256": sha(script),
        "log": rel(log) if log.exists() else None,
        "log_sha256": sha(log) if log.exists() else None,
        "yosys_return_code": rc,
    }
    write_json(out / "result.json", result)
    return result


def elaborate_asic_source(source: Path, top: str, run_dir: Path, timeout: float,
                          parameters: dict[str, int]) -> dict:
    """Elaborate with source initial blocks excluded from the ASIC view."""
    toolchain = discover_toolchain()
    filelists = {}
    script = _read([source], top, defines=("SYNTHESIS=1",), parameters=parameters,
                   frontend="slang", filelists=filelists)
    script = script.replace("read_slang -F ", "read_slang --ignore-initial -F ", 1)
    script += (f"hierarchy -check -top {top}\nproc\nopt_clean\ncheck -assert\n"
               "write_json hierarchy.json\nwrite_verilog -noattr elaborated.v\n")
    specification = {
        "kind": "elaboration",
        "source": _sources([source]),
        "top": top,
        "defines": ["SYNTHESIS=1"],
        "parameters": parameters,
        "frontend": "slang --ignore-initial",
        "toolchain": toolchain,
        "semantics": "ASIC view: ignore RTL initial blocks; all sequential state has an explicit synchronous rst branch in the pinned source.",
    }
    result = _run_yosys(run_dir, specification, script, ["hierarchy.json", "elaborated.v"],
                         timeout, True, toolchain, filelists)
    root = Path(result["run_dir"])
    return _finish(result, hierarchical_json=str(root / "hierarchy.json"),
                   netlist_json=str(root / "hierarchy.json"), rtl_path=str(root / "elaborated.v"),
                   interpretation="Elaboration only; RTL initial blocks ignored for ASIC mapping. Not functional or PPA evidence.")


def synthesize_asic_source(source: Path, top: str, run_dir: Path, timeout: float,
                           parameters: dict[str, int]) -> dict:
    """Map through the common Yosys/ABC recipe, ignoring non-ASIC init blocks."""
    toolchain = discover_toolchain()
    filelists = {}
    read_script = _read([source], top, defines=("SYNTHESIS=1",), parameters=parameters,
                        frontend="slang", filelists=filelists)
    read_script = read_script.replace("read_slang -F ", "read_slang --ignore-initial -F ", 1)
    lib = _quote(LIBERTY.resolve())
    script = (read_script + f"hierarchy -check -top {top}\nsynth -top {top} -flatten -noabc\n"
              f"delete t:$scopeinfo\ndfflibmap -liberty {lib}\nabc -liberty {lib}\nclean\n"
              f"tee -o statistics.json stat -json -liberty {lib}\n"
              "write_verilog -noattr mapped.v\nwrite_json mapped.json\n")
    specification = {
        "kind": "synthesis",
        "source": _sources([source, LIBERTY]),
        "top": top,
        "defines": ["SYNTHESIS=1"],
        "parameters": parameters,
        "frontend": "slang --ignore-initial",
        "liberty": str(LIBERTY.resolve()),
        "toolchain": toolchain,
        "constraints": "Yosys default synthesis; ABC mapping to pinned Nangate45 typical Liberty; no routing",
        "semantics": "ASIC view: ignore RTL initial blocks; all sequential state has an explicit synchronous rst branch in the pinned source.",
    }
    result = _run_yosys(run_dir, specification, script,
                        ["statistics.json", "mapped.v", "mapped.json"], timeout, True, toolchain, filelists)
    root = Path(result["run_dir"])
    metrics = {"cell_count": None, "cell_area_library_units": None, "critical_path_ns": None,
               "power_watts": None, "workload_latency_cycles": None}
    if result["status"] == "complete":
        stats = json.loads((root / "statistics.json").read_text())
        design = stats.get("design") or stats.get("modules", {}).get("\\" + top) or stats.get("modules", {}).get(top) or {}
        metrics.update(cell_count=design.get("num_cells"), wire_bits=design.get("num_wire_bits"),
                       cell_area_library_units=design.get("area"), cell_types=design.get("num_cells_by_type", {}))
    return _finish(result, metrics=metrics, mapped_verilog=str(root / "mapped.v"),
                   mapped_json=str(root / "mapped.json"), stats_json=str(root / "statistics.json"),
                   label_quality_tier="eda_synthesis_estimate",
                   limitations=["Cell area excludes physical implementation and parasitics.",
                                 "Initial blocks are ignored for the ASIC synthesis view.",
                                 "Timing, power, and workload latency are not inferred from area."])


def qualify(top: str, source_rel: str, test_rel: str, parameters: dict[str, int],
            timeout: float, max_passes: int) -> dict:
    design_id = f"alexforencich_dsp__{top}"
    source = SOURCE_ROOT / source_rel
    test = SOURCE_ROOT / test_rel
    source_manifest = json.loads(INSPECTION.read_text())
    entry_by_path = {x["relative_path"]: x for x in source_manifest["source_files"]}
    source_entry = entry_by_path.get(source_rel)
    test_entry = entry_by_path.get(test_rel)
    if source_manifest.get("repository") != "https://github.com/alexforencich/verilog-dsp":
        raise ValueError("Unexpected upstream repository")
    if source_manifest.get("commit") != "67c3ed7be5dc88c375780257caa0fffdd27a63dd":
        raise ValueError("Unexpected pinned upstream commit")
    for path, entry in ((source, source_entry), (test, test_entry), (LIBERTY, {"sha256": sha(LIBERTY)})):
        if entry is None or not path.is_file() or sha(path) != entry["sha256"]:
            raise ValueError(f"Pinned input hash mismatch: {path}")

    root = OUT / design_id
    root.mkdir(parents=True, exist_ok=True)
    elaboration = elaborate_asic_source(source, top, root / "elaboration", timeout, parameters)
    synthesis = synthesize_asic_source(source, top, root / "synthesis", timeout, parameters)
    if elaboration.get("status") != "complete" or synthesis.get("status") != "complete":
        raise RuntimeError(f"Elaboration/synthesis failed: {elaboration.get('status')}/{synthesis.get('status')}")

    original = Path(synthesis["mapped_verilog"])
    original_hash = sha(original)
    timing = run_initial_timing(original, top, root / "timing-original", timeout)
    current_netlist = original
    current_timing = timing
    repair_passes = []

    for index in range(1, max_passes + 1):
        if current_timing["measurement_status"] == "measured":
            break
        if current_timing["measurement_status"] != "design_rule_violations":
            break
        log_path = Path(current_timing["log_path"])
        pass_dir = root / "repair" / f"pass-{index:02d}"
        repaired = pass_dir / "mapped-buffered.v"
        from monolith.nangate45_capacitance_repair import repair_netlist

        repair = repair_netlist(current_netlist, log_path, repaired, max_loads_per_buffer=3)
        proof = prove_postmap_equivalence(original, repaired, LIBERTY, top,
                                          pass_dir / "postmap-equivalence", timeout=timeout)
        recheck = run_timing(repaired, top, root / f"timing-repaired-pass-{index:02d}", timeout)
        repair_passes.append({
            "pass": index,
            "input_netlist_sha256": sha(current_netlist),
            "buffered_netlist": rel(repaired),
            "buffered_netlist_sha256": sha(repaired),
            "buffer_count": repair["buffer_count"],
            "repair_receipt": rel(repaired.with_suffix(repaired.suffix + ".repair.json")),
            "repair_receipt_sha256": sha(repaired.with_suffix(repaired.suffix + ".repair.json")),
            "postmap_equivalence": proof,
            "timing_receipt": rel(root / f"timing-repaired-pass-{index:02d}" / "result.json"),
            "timing_status": recheck["measurement_status"],
            "timing_metrics": recheck["metrics"],
        })
        if proof["status"] != "pass":
            break
        current_netlist, current_timing = repaired, recheck

    direct = map_proof_verilog(top, source, current_netlist, Path(synthesis["run_dir"]),
                               root / "source-to-final-mapped-proof", timeout)
    if direct["source_sha256"] != sha(source) or direct["mapped_netlist_sha256"] != sha(current_netlist):
        raise ValueError("Final source/mapped proof does not match exact source and netlist bytes")

    area_before = float(synthesis["metrics"]["cell_area_library_units"])
    cell_count_before = int(synthesis["metrics"]["cell_count"])
    inserted = sum(int(x["buffer_count"]) for x in repair_passes)
    area_after = area_before + inserted * buff_area()
    timing_status = current_timing["measurement_status"]
    final_status = "timing_qualified" if timing_status == "measured" and direct["status"] == "pass" else "not_timing_qualified"
    record = {
        "schema_version": "monolith-authentic-source-outcome-v1",
        "record_id": design_id,
        "provenance_tier": "A_authentic_open_source_RTL_baseline_additive",
        "source": {
            "family": "alexforencich_dsp",
            "design_id": design_id,
            "top": top,
            "repository": source_manifest["repository"],
            "commit": source_manifest["commit"],
            "license": "MIT",
            "source_path": rel(source),
            "source_sha256": sha(source),
            "source_manifest_path": rel(INSPECTION),
            "source_manifest_sha256": sha(INSPECTION),
            "parameters": parameters,
            "defines": ["SYNTHESIS=1"],
            "split_group": "alexforencich_dsp",
            "split": "test",
        },
        "architecture_graph": {
            "path": rel(Path(elaboration["hierarchical_json"])),
            "sha256": sha(Path(elaboration["hierarchical_json"])),
            "elaboration_receipt": rel(root / "elaboration" / "result.json"),
            "elaboration_receipt_sha256": sha(root / "elaboration" / "result.json"),
            "exact_source_bytes_verified": True,
        },
        "synthesis": {
            "receipt": rel(root / "synthesis" / "result.json"),
            "receipt_sha256": sha(root / "synthesis" / "result.json"),
            "mapped_netlist": rel(original),
            "mapped_netlist_sha256": original_hash,
            "mapped_cell_count": cell_count_before,
            "mapped_cell_area_library_units": area_before,
            "technology": "Nangate45 typical; generic research library",
            "stage": "Yosys/ABC pre-layout technology mapping; no placement, routing, or extracted parasitics",
        },
        "timing": {
            "receipt": rel(root / ("timing-original" if not repair_passes else f"timing-repaired-pass-{len(repair_passes):02d}") / "result.json"),
            "status": timing_status,
            "metrics": current_timing["metrics"],
            "constraints": current_timing["constraints"],
            "reset_treatment": "Synchronous rst timed as a normal input; no reset case analysis",
            "final_netlist_sha256": sha(current_netlist),
            "electrical_repairs": repair_passes,
        },
        "verification": {
            "source_to_final_mapped_bounded_equivalence": direct,
            "proof_scope": "Exact parameterized source to exact final mapped netlist; memories expanded before two-cycle SAT after async2sync, zero initial state; mapping fidelity only, not protocol/specification correctness.",
            "upstream_behavioral_test": {
                "status": "not_run",
                "reason": "The upstream Python testbench requires MyHDL, which is unavailable in the current Python environment.",
                "test_path": rel(test),
                "test_sha256": sha(test),
                "parameters_in_upstream_test": parameters,
            },
        },
        "ppa_outcome": {
            "mapped_cell_area_library_units_before_repair": area_before,
            "mapped_cell_area_library_units_after_repair": area_after,
            "mapped_cell_count_before_repair": cell_count_before,
            "inserted_buffer_count": inserted,
            "timing_status": timing_status,
            "estimated_min_period_ns": current_timing["metrics"].get("estimated_min_period_ns"),
            "operating_period_ns": current_timing["metrics"].get("operating_period_ns"),
            "estimated_frequency_hz": current_timing["metrics"].get("estimated_frequency_hz"),
            "critical_setup_path_data_delay_ns": current_timing["metrics"].get("critical_setup_path_data_delay_ns"),
            "power_watts": None,
            "latency_cycles": None,
            "throughput": None,
            "physical_parasitics": False,
        },
        "dataset_admission": {
            "eligible_for_real_source_baseline_catalog": True,
            "eligible_for_same_spec_architecture_ranking": False,
            "reason": "Authentic source baselines with mapping-fidelity proof, but no independent upstream behavior pass and no same-spec architecture alternatives; preserve the DSP family held-out test split.",
        },
        "limitations": [
            "Bounded source-to-mapped equivalence is mapping-fidelity evidence only.",
            "The upstream MyHDL behavior test was not run.",
            "Nangate45 timing is a pre-layout estimate without placement, routing, parasitics, power, or silicon data.",
            "No workload latency or throughput is inferred.",
        ],
        "status": final_status,
    }
    write_json(root / "architecture-outcome.json", record)
    return {
        "record_id": design_id,
        "status": final_status,
        "source_sha256": sha(source),
        "source_graph_sha256": record["architecture_graph"]["sha256"],
        "synthesis_receipt": record["synthesis"]["receipt"],
        "synthesis_receipt_sha256": record["synthesis"]["receipt_sha256"],
        "timing_receipt": record["timing"]["receipt"],
        "timing_status": timing_status,
        "timing_metrics": current_timing["metrics"],
        "mapped_proof_status": direct["status"],
        "area_before_repair": area_before,
        "area_after_repair": area_after,
        "inserted_buffer_count": inserted,
        "repair_pass_count": len(repair_passes),
        "record_path": rel(root / "architecture-outcome.json"),
        "record_sha256": sha(root / "architecture-outcome.json"),
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-repair-passes", type=int, default=4)
    args = parser.parse_args()
    if (OUT / "summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite completed additive dataset: {OUT}")
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty attempt: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    results, failures = [], []
    for top, source_rel, test_rel, parameters in DESIGNS:
        try:
            row = qualify(top, source_rel, test_rel, parameters, args.timeout, args.max_repair_passes)
            results.append(row)
            print(f"{row['record_id']}: {row['status']} timing={row['timing_status']} area={row['area_after_repair']:.3f}", flush=True)
        except Exception as exc:  # Keep failed attempts visible and preserve any partial receipts.
            failures.append({"top": top, "error": f"{type(exc).__name__}: {exc}"})
            print(f"{top}: ERROR {type(exc).__name__}: {exc}", flush=True)
    summary = {
        "schema_version": "monolith-authentic-source-family-addendum-v1",
        "dataset_id": "alexforencich-dsp-source-outcomes-v6",
        "status": "complete" if len(results) == len(DESIGNS) and not failures else "incomplete",
        "pinned_source": {
            "repository": "https://github.com/alexforencich/verilog-dsp",
            "commit": "67c3ed7be5dc88c375780257caa0fffdd27a63dd",
            "license": "MIT",
            "inspection_manifest": rel(INSPECTION),
            "inspection_manifest_sha256": sha(INSPECTION),
        },
        "record_count": len(results),
        "timing_qualified_count": sum(r["status"] == "timing_qualified" for r in results),
        "source_to_final_mapping_proof_count": sum(r["mapped_proof_status"] == "pass" for r in results),
        "upstream_behavioral_test_count": 0,
        "same_spec_architecture_alternative_count": 0,
        "ranker_admission_count": 0,
        "historical_family_split": {"split_group": "alexforencich_dsp", "split": "test", "changed": False},
        "failures": failures,
        "records": results,
        "limitations": [
            "The upstream MyHDL behavior tests are preserved but not run because MyHDL is unavailable.",
            "Source-to-mapped SAT proves bounded mapping fidelity only; it is not protocol/specification verification.",
            "No same-spec alternatives exist, so these records are not ranking supervision.",
            "Nangate45 values are pre-layout generic-library estimates without parasitics, power, or silicon evidence.",
        ],
        "qualification_script": rel(Path(__file__)),
        "qualification_script_sha256": sha(Path(__file__)),
    }
    write_json(OUT / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("status", "record_count", "timing_qualified_count", "source_to_final_mapping_proof_count", "ranker_admission_count", "failures")}, indent=2))
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
