#!/usr/bin/env python3
"""Retry DSP source timing with synchronous reset timed and equivalent cap repair.

v1 preserved a diagnostic run that case-analyzed a synchronous reset. v2 keeps
that historical receipt, measures reset as an ordinary timed input, and only
accepts an operating period after unchanged-constraint OpenSTA checks pass.
Electrical repair is an opt-in post-map identity-buffer transformation with a
bounded equivalence proof per pass and a direct exact-source proof at the end.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
V1 = TRACK / "source-expansion/alexforencich-dsp-source-outcomes-v1"
OUT = TRACK / "source-expansion/alexforencich-dsp-source-outcomes-v2"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TRACK / "training"))
from monolith.architecture_timing import run_sequential_timing  # noqa: E402
from monolith.nangate45_capacitance_repair import repair_netlist  # noqa: E402
from monolith.real_eda import discover_toolchain  # noqa: E402
from monolith.real_timing import default_liberty  # noqa: E402
from measure_sequential_source_timing import prove_postmap_equivalence  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def map_proof(top: str, source: Path, mapped: Path, synthesis_dir: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite proof: {out}")
    out.mkdir(parents=True, exist_ok=False)
    yosys = discover_toolchain()["tools"]["yosys"]
    q = lambda p: '"' + str(p.resolve()).replace("\\", "\\\\").replace('"', '\\"') + '"'
    script = out / "equivalence.ys"
    script.write_text(
        f"design -reset\nread_liberty -ignore_miss_func {q(LIBERTY)}\nread_slang -F sources_0.f\n"
        f"hierarchy -check -top {top}\nflatten\nproc\nopt\nrename {top} source_gold\ndesign -stash gold\n"
        f"design -reset\nread_liberty -ignore_miss_func {q(LIBERTY)}\nread_verilog {q(mapped)}\n"
        f"hierarchy -check -top {top}\nflatten\nproc\nopt\nrename {top} mapped_gate\ndesign -stash gate\n"
        "design -reset\ndesign -copy-from gold source_gold\ndesign -copy-from gate mapped_gate\n"
        "miter -equiv -make_assert source_gold mapped_gate source_miter\n"
        "hierarchy -check -top source_miter\nflatten\nproc\nopt\nasync2sync\nopt\n"
        "sat -seq 2 -prove-asserts -set-init-zero -verify\nstat\n")
    log = out / "yosys.log"
    try:
        process = subprocess.run([yosys, "-ql", str(log), str(script)], cwd=synthesis_dir,
                                 capture_output=True, text=True, timeout=900)
        rc, stdout, stderr = process.returncode, process.stdout, process.stderr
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
        "top": top, "source": rel(source), "source_sha256": sha(source),
        "mapped_netlist": rel(mapped), "mapped_netlist_sha256": sha(mapped),
        "scope": "Exact source to exact repaired mapped netlist; two-cycle SAT after async2sync, zero initial state; mapping fidelity only.",
        "script": rel(script), "script_sha256": sha(script), "log": rel(log) if log.exists() else None,
        "log_sha256": sha(log) if log.exists() else None, "yosys_return_code": rc,
    }
    result_path = out / "result.json"
    result_path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    return result


def run_timing(netlist: Path, top: str, out: Path, timeout: float) -> dict:
    return run_sequential_timing(
        netlist, top, default_liberty(), out, clock_port="clk", reset_port=None,
        clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
        output_delay_ns=0.2, output_min_delay_ns=0.0, input_slew_ns=0.05,
        clock_slew_ns=0.05, output_load_ff=5.0, setup_uncertainty_ns=0.1,
        hold_uncertainty_ns=0.02, wire_load_model="5K_hvratio_1_1",
        timeout=timeout, resume=True)


def buff_area() -> float:
    text = LIBERTY.read_text()
    match = re.search(r"cell\s*\(BUF_X1\)\s*\{(?P<body>.*?)\n\s*\}", text, re.S)
    if not match:
        raise ValueError("BUF_X1 cell missing from pinned Nangate45 Liberty")
    area = re.search(r"\barea\s*:\s*([0-9.]+)\s*;", match.group("body"))
    if not area:
        raise ValueError("BUF_X1 area missing from pinned Liberty")
    return float(area.group(1))


def qualify(design_id: str, top: str, timeout: float, max_passes: int) -> dict:
    source_record_path = V1 / design_id / "record.json"
    original_timing_path = V1 / design_id / "timing-reset-timed-v2/result.json"
    synthesis_path = V1 / design_id / "synthesis/result.json"
    for path in (source_record_path, original_timing_path, synthesis_path, LIBERTY):
        if not path.is_file():
            raise FileNotFoundError(path)
    source_record = json.loads(source_record_path.read_text())
    source_path = ROOT / source_record["source"]["source_path"]
    synthesis = json.loads(synthesis_path.read_text())
    synthesis_dir = Path(synthesis["run_dir"])
    original = Path(synthesis["mapped_verilog"])
    if sha(original) != synthesis["output_sha256"]["mapped.v"]:
        raise ValueError("Original source-baseline mapped netlist hash changed")
    if source_record["source"]["source_sha256"] != sha(source_path):
        raise ValueError("Pinned upstream source hash changed")

    design_root = OUT / design_id
    design_root.mkdir(parents=True, exist_ok=True)
    current_netlist = original
    current_timing = json.loads(original_timing_path.read_text())
    passes = []
    for index in range(1, max_passes + 1):
        pass_dir = design_root / "repair" / f"pass-{index:02d}"
        repaired = pass_dir / "mapped-buffered.v"
        log_path = Path(current_timing["log_path"])
        repair_receipt = repair_netlist(current_netlist, log_path, repaired, max_loads_per_buffer=3)
        eq = prove_postmap_equivalence(original, repaired, LIBERTY, top,
                                       pass_dir / "postmap-equivalence", timeout=900)
        recheck = run_timing(repaired, top, design_root / f"timing-repaired-pass-{index:02d}", timeout)
        passes.append({
            "pass": index,
            "input_netlist_sha256": sha(current_netlist),
            "repair_receipt": rel(repaired.with_suffix(repaired.suffix + ".repair.json")),
            "repair_receipt_sha256": sha(repaired.with_suffix(repaired.suffix + ".repair.json")),
            "buffered_netlist": rel(repaired), "buffered_netlist_sha256": sha(repaired),
            "buffer_count": repair_receipt["buffer_count"],
            "postmap_equivalence": eq,
            "timing_receipt": rel(design_root / f"timing-repaired-pass-{index:02d}" / "result.json"),
            "timing_receipt_sha256": sha(design_root / f"timing-repaired-pass-{index:02d}" / "result.json"),
            "timing_status": recheck["measurement_status"],
            "timing_metrics": recheck["metrics"],
        })
        if eq["status"] != "pass":
            break
        if recheck["measurement_status"] == "measured":
            current_netlist, current_timing = repaired, recheck
            break
        current_netlist, current_timing = repaired, recheck
        reference_data = (current_timing.get("reference") or {}).get("timing_data", {})
        if float(reference_data.get("max_capacitance_violation_count") or 0) <= 0:
            break

    final_timing = current_timing
    direct = map_proof(top, source_path, current_netlist, synthesis_dir,
                       design_root / "source-to-final-mapped-proof")
    summary = {
        "record_id": design_id,
        "source_record_sha256": sha(source_record_path),
        "source_sha256": sha(source_path),
        "original_mapped_netlist_sha256": sha(original),
        "final_mapped_netlist": rel(current_netlist),
        "final_mapped_netlist_sha256": sha(current_netlist),
        "direct_source_to_final_proof": direct,
        "source_to_original_proof": source_record["verification"]["source_to_mapped_bounded_equivalence"],
        "repair_protocol": "Nangate45 BUF_X1 branches inserted only for OpenSTA max-cap loads, three loads per branch; same SDC recheck; bounded original-to-repaired proof after each pass.",
        "reset_protocol": "Synchronous rst is left timed as a normal input; no reset case analysis.",
        "repair_passes": passes,
        "final_timing_status": final_timing["measurement_status"],
        "final_timing_metrics": final_timing["metrics"],
        "area_before_repair_library_units": synthesis["metrics"]["cell_area_library_units"],
        "area_after_repair_library_units": synthesis["metrics"]["cell_area_library_units"] + sum(x["buffer_count"] for x in passes) * buff_area(),
        "BUF_X1_area_library_units": buff_area(),
        "area_derivation": "Original Yosys mapped area plus exact inserted BUF_X1 count times the pinned Liberty BUF_X1 area; repair preserves every original cell.",
        "status": "timing_qualified" if final_timing["measurement_status"] == "measured" and direct["status"] == "pass" else "not_timing_qualified",
    }
    summary_path = design_root / "qualification.json"
    summary_path.write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-repair-passes", type=int, default=4)
    args = parser.parse_args()
    if OUT.exists() and (OUT / "summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite frozen v2 dataset: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    results, failures = [], []
    for design_id, top in (("alexforencich_dsp__dsp_mult", "dsp_mult"),
                           ("alexforencich_dsp__dsp_iq_mult", "dsp_iq_mult")):
        try:
            row = qualify(design_id, top, args.timeout, args.max_repair_passes)
            results.append(row)
            print(f"{design_id}: {row['status']} timing={row['final_timing_status']} buffers={sum(p['buffer_count'] for p in row['repair_passes'])}", flush=True)
        except Exception as exc:
            failures.append({"design_id": design_id, "error": f"{type(exc).__name__}: {exc}"})
            print(f"{design_id}: ERROR {type(exc).__name__}: {exc}", flush=True)
    summary = {
        "schema_version": "monolith-dsp-source-outcomes-qualification-summary-v1",
        "dataset_id": "alexforencich-dsp-source-outcomes-v2",
        "status": "complete" if len(results) == 2 and not failures else "incomplete",
        "source_families": {"alexforencich_dsp": len(results)},
        "record_count": len(results),
        "timing_qualified_count": sum(row["status"] == "timing_qualified" for row in results),
        "direct_source_to_final_mapping_proof_count": sum(row["direct_source_to_final_proof"]["status"] == "pass" for row in results),
        "ranker_admission_count": 0,
        "failures": failures,
        "records": [rel(OUT / row["record_id"] / "qualification.json") for row in results],
        "limitations": [
            "Source-to-mapped SAT is bounded mapping-fidelity evidence, not an upstream protocol/specification proof.",
            "The upstream MyHDL behavioral testbench is not run because MyHDL is unavailable.",
            "Area and timing are pre-layout estimates with no physical parasitics, power, or silicon evidence.",
            "Source baselines are not same-spec architecture alternatives and remain excluded from architecture-ranking training.",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
