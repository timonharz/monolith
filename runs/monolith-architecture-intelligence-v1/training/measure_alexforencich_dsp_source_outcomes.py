#!/usr/bin/env python3
"""Add verified Nangate45 baseline measurements for two pinned DSP RTL tops.

The records join original upstream RTL, its exact observed graph, synthesis,
sequential OpenSTA, and bounded source-to-mapped equivalence. They deliberately
remain an additive source-outcome tier: the original MyHDL behavioral tests are
not available in this environment and the two modules are not same-spec
architecture alternatives.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
OUT = TRACK / "source-expansion/alexforencich-dsp-source-outcomes-v1"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
SOURCE_ROOT = ROOT / "runs/monolith-v0.3/sources/dsp"
ELAB_ROOT = ROOT / "runs/monolith-v0.3/sources/elaboration"
GRAPH_PATH = TRACK / "dataset/source-architecture/graphs.jsonl"
GRAPH_MANIFEST = TRACK / "dataset/source-architecture/manifest.json"
ARCHITECTURE_ROWS = ROOT / "runs/monolith-v0.3/corpus/architectures.jsonl"
SOURCE_MANIFEST = ROOT / "runs/monolith-v0.3/sources/manifest.json"
DESIGNS = {
    "alexforencich_dsp__dsp_mult": "dsp_mult",
    "alexforencich_dsp__dsp_iq_mult": "dsp_iq_mult",
}

sys.path.insert(0, str(ROOT))
from monolith.architecture_timing import run_sequential_timing  # noqa: E402
from monolith.real_eda import discover_toolchain, synthesize_rtl  # noqa: E402
from monolith.real_timing import default_liberty  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def canonical_sha(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()


def load_source_and_graph(top: str):
    manifest = json.loads(SOURCE_MANIFEST.read_text())
    source_entry = next((row for row in manifest["sources"] if row.get("family") == "alexforencich_dsp"), None)
    if not source_entry or source_entry.get("authentic_source") is not True or source_entry.get("augmentation") is not False:
        raise ValueError("Pinned Alex Forencich source family is absent or not authentic")
    source = SOURCE_ROOT / "rtl" / f"{top}.v"
    if not source.is_file():
        raise FileNotFoundError(source)
    graph_rows = [json.loads(line) for line in GRAPH_PATH.read_text().splitlines() if line.strip()]
    design_id = f"alexforencich_dsp__{top}"
    matches = [row for row in graph_rows if row.get("provenance", {}).get("design_id") == design_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one exact graph for {design_id}")
    graph = matches[0]
    graph_manifest = json.loads(GRAPH_MANIFEST.read_text())
    if sha(GRAPH_PATH) != graph_manifest["corpus_sha256"]:
        raise ValueError("Frozen architecture graph corpus hash mismatch")
    ref = graph["source_reference"]
    lines = ARCHITECTURE_ROWS.read_text().splitlines()
    if ref["line"] < 1 or ref["line"] > len(lines):
        raise ValueError("Architecture graph source row is out of range")
    source_record = json.loads(lines[ref["line"] - 1])
    if canonical_sha(source_record) != ref["record_sha256"]:
        raise ValueError("Graph source architecture canonical hash mismatch")
    hierarchy_path = ELAB_ROOT / design_id / "hierarchy.json"
    hierarchy_sha = sha(hierarchy_path)
    if source_record.get("provenance", {}).get("hierarchical_json_sha256") != hierarchy_sha:
        raise ValueError("Graph hierarchy is not the pinned elaboration hierarchy")
    elaboration = json.loads((ELAB_ROOT / design_id / "result.json").read_text())
    if elaboration["specification"]["source"]["dependency_sha256"].get(str(source.resolve())) != sha(source):
        raise ValueError("Pinned elaboration does not cover exact RTL source bytes")
    return manifest, source_entry, source, graph, source_record, hierarchy_path, hierarchy_sha


def prove_mapping(top: str, source: Path, mapped: Path, synthesis_dir: Path,
                  output: Path, liberty: Path, timeout: int = 900) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite proof directory: {output}")
    output.mkdir(parents=True, exist_ok=False)
    yosys = discover_toolchain()["tools"]["yosys"]
    q = lambda p: '"' + str(p.resolve()).replace("\\", "\\\\").replace('"', '\\"') + '"'
    gold, gate, miter = "dsp_source_gold", "dsp_mapped_gate", "dsp_equiv_miter"
    script = output / "equivalence.ys"
    script.write_text(
        f"design -reset\nread_liberty -ignore_miss_func {q(liberty)}\n"
        "read_slang -F sources_0.f\n"
        f"hierarchy -check -top {top}\n"
        f"flatten\nproc\nopt\nrename {top} {gold}\ndesign -stash gold\n"
        f"design -reset\nread_liberty -ignore_miss_func {q(liberty)}\n"
        f"read_verilog {q(mapped)}\nhierarchy -check -top {top}\n"
        f"flatten\nproc\nopt\nrename {top} {gate}\ndesign -stash gate\n"
        f"design -reset\ndesign -copy-from gold {gold}\ndesign -copy-from gate {gate}\n"
        f"miter -equiv -make_assert {gold} {gate} {miter}\nhierarchy -check -top {miter}\n"
        "flatten\nproc\nopt\nasync2sync\nopt\nsat -seq 2 -prove-asserts -set-init-zero -verify\nstat\n"
    )
    log = output / "yosys.log"
    try:
        run = subprocess.run([yosys, "-ql", str(log), str(script)], cwd=synthesis_dir,
                             capture_output=True, text=True, timeout=timeout)
        rc, stdout, stderr = run.returncode, run.stdout, run.stderr
    except subprocess.TimeoutExpired as exc:
        rc = None
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    (output / "stdout.log").write_text(stdout)
    (output / "stderr.log").write_text(stderr)
    log_text = log.read_text(errors="replace") if log.exists() else ""
    status = "pass" if rc == 0 and "SAT proof finished - no model found" in log_text else "not_proven"
    return {
        "status": status,
        "top": top,
        "source_sha256": sha(source),
        "mapped_verilog_sha256": sha(mapped),
        "technology_library_sha256": sha(liberty),
        "method": "Exact original RTL and exact Nangate45 mapped netlist; Liberty sequential models; all-output miter; async2sync; two-cycle SAT with zero initial state.",
        "scope": "Bounded source-to-mapped mapping fidelity only. Does not prove unbounded AXI-stream behavior or specification correctness.",
        "script": relative(script),
        "script_sha256": sha(script),
        "log": relative(log) if log.exists() else None,
        "log_sha256": sha(log) if log.exists() else None,
        "return_code": rc,
    }


def measure_one(design_id: str, top: str, timeout: float) -> dict:
    root = OUT / design_id
    record_path = root / "record.json"
    if record_path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen record: {record_path}")
    manifest, source_entry, source, graph, source_record, hierarchy_path, hierarchy_sha = load_source_and_graph(top)
    elaboration = json.loads((ELAB_ROOT / design_id / "result.json").read_text())
    library = default_liberty()
    if library is None or sha(library) != sha(LIBERTY):
        raise RuntimeError("Expected pinned Nangate45 typical Liberty")
    root.mkdir(parents=True, exist_ok=True)
    synthesis = synthesize_rtl(
        [source], top, root / "synthesis", defines=["SYNTHESIS=1"], frontend="slang",
        liberty=library, timeout=timeout, resume=True)
    if synthesis["status"] != "complete":
        raise RuntimeError(f"Synthesis did not complete for {design_id}: {synthesis['status']}")
    mapped = Path(synthesis["mapped_verilog"])
    timing = run_sequential_timing(
        mapped, top, library, root / "timing", clock_port="clk", reset_port="rst",
        reset_inactive_value=0, clock_period_ns=100.0, input_delay_ns=0.2,
        input_min_delay_ns=0.05, output_delay_ns=0.2, output_min_delay_ns=0.0,
        input_slew_ns=0.05, clock_slew_ns=0.05, output_load_ff=5.0,
        setup_uncertainty_ns=0.1, hold_uncertainty_ns=0.02,
        wire_load_model="5K_hvratio_1_1", timeout=timeout, resume=True)
    proof_root = root / "source-to-mapped-proof"
    proof_root.mkdir(parents=True, exist_ok=True)
    attempt = 1
    while (proof_root / f"attempt-{attempt:02d}").exists():
        attempt += 1
    proof = prove_mapping(top, source, mapped, Path(synthesis["run_dir"]),
                          proof_root / f"attempt-{attempt:02d}", library)
    simulation_test = SOURCE_ROOT / "tb" / f"test_{top}.py"
    myhdl_available = False
    try:
        import myhdl  # noqa: F401
        myhdl_available = True
    except Exception:
        pass
    source_sha, mapped_sha = sha(source), sha(mapped)
    receipt_paths = {
        "source_manifest": SOURCE_MANIFEST,
        "elaboration": ELAB_ROOT / design_id / "result.json",
        "synthesis": Path(synthesis["run_dir"]) / "result.json",
        "timing": root / "timing" / "result.json",
    }
    record = {
        "schema_version": "monolith-authentic-source-outcome-v1",
        "record_id": design_id,
        "provenance_tier": "A_authentic_open_source_RTL_baseline_additive",
        "source": {
            "family": "alexforencich_dsp",
            "design_id": design_id,
            "top": top,
            "repository": source_entry["repository_url"],
            "commit": source_entry["commit"],
            "license": source_entry["license_spdx"],
            "source_path": relative(source),
            "source_sha256": source_sha,
            "source_manifest_path": relative(SOURCE_MANIFEST),
            "source_manifest_sha256": sha(SOURCE_MANIFEST),
            "original_elaboration_receipt": relative(ELAB_ROOT / design_id / "result.json"),
            "original_elaboration_receipt_sha256": sha(ELAB_ROOT / design_id / "result.json"),
            "hierarchy_sha256": hierarchy_sha,
            "defines": elaboration["specification"]["defines"],
            "parameters": elaboration["specification"]["parameters"],
        },
        "architecture_graph": {
            "corpus_path": relative(GRAPH_PATH),
            "corpus_sha256": sha(GRAPH_PATH),
            "record_id": graph["record_id"],
            "source_architecture_line": graph["source_reference"]["line"],
            "source_architecture_record_canonical_sha256": graph["source_reference"]["record_sha256"],
            "source_record_hierarchy_sha256": source_record["provenance"]["hierarchical_json_sha256"],
            "exact_source_bytes_verified": True,
        },
        "ppa_outcome": {
            "technology": "Nangate45 typical; generic research library",
            "mapped_cell_area_library_units": synthesis["metrics"]["cell_area_library_units"],
            "mapped_cell_count": synthesis["metrics"]["cell_count"],
            "timing_status": timing["measurement_status"],
            "estimated_min_period_ns": timing["metrics"]["estimated_min_period_ns"],
            "operating_period_ns": timing["metrics"]["operating_period_ns"],
            "estimated_frequency_hz": timing["metrics"]["estimated_frequency_hz"],
            "electrical_check": {
                "max_capacitance_violation_count": (timing.get("verification") or {}).get("timing_data", {}).get("max_capacitance_violation_count"),
                "max_fanout_violation_count": (timing.get("verification") or {}).get("timing_data", {}).get("max_fanout_violation_count"),
                "max_slew_violation_count": (timing.get("verification") or {}).get("timing_data", {}).get("max_slew_violation_count"),
                "clock_check_violations": (timing.get("verification") or {}).get("timing_data", {}).get("clock_check_violations"),
            },
            "latency_cycles": None,
            "throughput": None,
            "power": None,
            "physical_parasitics": False,
        },
        "verification": {
            "source_to_mapped_bounded_equivalence": proof,
            "upstream_behavioral_test": {
                "status": "not_run",
                "test_path": relative(simulation_test),
                "reason": "The original test uses MyHDL, which is not installed in the measurement environment." if not myhdl_available else "The original test was not run in this measurement pass.",
                "test_source_sha256": sha(simulation_test),
            },
        },
        "receipts": {
            key: {"path": relative(path), "sha256": sha(path)}
            for key, path in receipt_paths.items()
        },
        "dataset_admission": {
            "eligible_for_real_source_baseline_catalog": proof["status"] == "pass",
            "eligible_for_same_spec_architecture_ranking": False,
            "reason": "Exact mapping equivalence is bounded; upstream behavioral test is not run and this source baseline has no same-spec architecture alternative.",
        },
        "limitations": [
            "Source-to-mapped proof is bounded to two cycles after async2sync and establishes mapping fidelity only.",
            "The original MyHDL behavioral test was not run because MyHDL is unavailable in this environment.",
            "Pre-layout Nangate45 estimates have no placement, routing, extracted parasitics, power, or silicon measurement.",
            "No workload latency or throughput is inferred from the RTL pipeline alone.",
        ],
    }
    record_path.write_text(json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    failures = []
    for design_id, top in DESIGNS.items():
        try:
            record = measure_one(design_id, top, args.timeout)
            records.append(record)
            print(f"{design_id}: proof={record['verification']['source_to_mapped_bounded_equivalence']['status']} timing={record['ppa_outcome']['timing_status']}", flush=True)
        except Exception as exc:
            failures.append({"design_id": design_id, "error": f"{type(exc).__name__}: {exc}"})
            print(f"{design_id}: ERROR {type(exc).__name__}: {exc}", flush=True)
    summary = {
        "schema_version": "monolith-authentic-source-outcomes-summary-v1",
        "dataset_id": "alexforencich-dsp-source-outcomes-v1",
        "status": "complete" if len(records) == len(DESIGNS) and not failures else "incomplete",
        "record_count": len(records),
        "source_families": {"alexforencich_dsp": len(records)},
        "source_to_mapped_bounded_proof_count": sum(r["verification"]["source_to_mapped_bounded_equivalence"]["status"] == "pass" for r in records),
        "timing_measured_count": sum(r["ppa_outcome"]["timing_status"] == "measured" for r in records),
        "ranker_admission_count": 0,
        "failures": failures,
        "records": [relative(OUT / r["record_id"] / "record.json") for r in records],
        "interpretation": "Two authentic upstream DSP source baselines with measured mapped area and, when timing closes, valid pre-layout operating periods. No behaviorally verified architecture alternatives are present.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
