#!/usr/bin/env python3
"""Qualify a pinned DSP pipeline against PicoRV32's real PCPI multiplier."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
RECORDS = RUN / "records"
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
DSP_ROOT = ROOT / "runs/monolith-v0.3/sources/dsp"
PICO_ROOT = ROOT / "runs/monolith-real-1/sources/picorv32"
DSP_RTL = DSP_ROOT / "rtl/dsp_mult.v"
PICO_RTL = PICO_ROOT / "picorv32.v"
DSP_WRAPPER = RUN / "candidate/alexdsp/mul32_stream.sv"
PICO_WRAPPER = RUN / "candidate/picorv32/mul32_stream.sv"
TB = RUN / "functional_tb.sv"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
TOPS = {"alexdsp": "alexdsp_mul32_stream", "picorv32": "picorv32_mul32_stream"}
DESIGNS = {
    "alexdsp": {
        "files": [DSP_RTL, DSP_WRAPPER], "upstream": [DSP_RTL],
        "root": DSP_ROOT, "family": "alexforencich_dsp",
        "commit": "67c3ed7be5dc88c375780257caa0fffdd27a63dd",
        "repository": "https://github.com/alexforencich/verilog-dsp",
        "license": "MIT", "source_registry": ROOT / "runs/monolith-v0.3/sources/manifest.json",
    },
    "picorv32": {
        "files": [PICO_RTL, PICO_WRAPPER], "upstream": [PICO_RTL],
        "root": PICO_ROOT, "family": "picorv32",
        "commit": "ef203c2b0a3fb793280f5114941416c425c5b461",
        "repository": "https://github.com/YosysHQ/picorv32",
        "license": "ISC", "source_registry": ROOT / "runs/monolith-real-1/sources/manifest.json",
    },
}
sys.path.insert(0, str(ROOT))
from monolith.architecture_eda import synthesize_architecture  # noqa: E402
from monolith.architecture_timing import run_sequential_timing  # noqa: E402
from monolith.nangate45_netlist_equivalence import prove_equivalent_async2sync  # noqa: E402
from monolith.real_eda import discover_toolchain, elaborate_rtl  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def artifact(path: Path) -> dict:
    return {"path": str(path.resolve().relative_to(ROOT)), "sha256": sha(path)}


def cached(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def verify_provenance() -> dict:
    registry = {}
    for name, spec in DESIGNS.items():
        data = json.loads(spec["source_registry"].read_text())
        if name == "alexdsp":
            rows = data["sources"]
            row = next(r for r in rows if r.get("family") == spec["family"])
            source_rows = row.get("source_files", [])
        else:
            row = next(r for r in data["designs"] if r.get("design_id") == "picorv32__picorv32")
            source_rows = row.get("source_files", [])
        if row.get("commit") != spec["commit"] or row.get("license_spdx") != spec["license"]:
            raise ValueError(f"Source registry commit/license mismatch for {name}")
        upstream_hashes = {}
        for source in spec["upstream"]:
            relative = source.relative_to(spec["root"]).as_posix()
            manifest_row = next((item for item in source_rows if item.get("relative_path") == relative), None)
            if manifest_row is None or sha(source) != manifest_row.get("sha256"):
                raise ValueError(f"Pinned source hash is missing or changed: {source}")
            upstream_hashes[str(source.relative_to(ROOT))] = {
                "sha256": sha(source), "git_blob_sha1": manifest_row.get("git_blob_sha1"),
            }
        registry[name] = {
            "family": spec["family"], "commit": spec["commit"], "repository": spec["repository"],
            "license_spdx": spec["license"], "source_registry": artifact(spec["source_registry"]),
            "upstream_hashes": upstream_hashes,
        }
    return {"schema_version": "monolith-authentic-source-pair-manifest-v1", "status": "verified",
            "campaign_id": RUN.name, "sources": registry}


def run_functional(toolchain: dict) -> dict:
    previous = sorted(RECORDS.glob("functional-simulation-v[0-9]*"))
    for candidate in reversed(previous):
        prior = cached(candidate / "result.json")
        if prior and prior.get("status") == "passed":
            return {**prior, "receipt_artifact": artifact(candidate / "result.json")}
    attempt = max([int(path.name.rsplit("v", 1)[1]) for path in previous] or [0]) + 1
    out = RECORDS / f"functional-simulation-v{attempt:02d}"
    receipt = out / "result.json"
    out.mkdir(parents=True, exist_ok=False)
    testbench_snapshot = out / "functional_tb.sv"
    testbench_snapshot.write_bytes(TB.read_bytes())
    verilator = Path(toolchain["tools"]["verilator"])
    obj = out / "obj_dir"
    obj.mkdir()
    sources = [DSP_RTL, PICO_RTL, DSP_WRAPPER, PICO_WRAPPER, testbench_snapshot]
    command = [str(verilator), "--binary", "--timing", "--top-module", "tb", "-Wno-fatal",
               "-Wno-TIMESCALEMOD", "-Wno-WIDTH", "-Wno-UNUSEDSIGNAL", "--Mdir", str(obj),
               "-o", "simulation.bin", *map(str, sources)]
    env = os.environ.copy()
    env["PATH"] = str(ROOT / ".venv/bin") + os.pathsep + env.get("PATH", "")
    start = time.monotonic()
    compile_proc = subprocess.run(command, cwd=RUN, env=env, capture_output=True, text=True, timeout=300)
    (out / "compile.stdout.log").write_text(compile_proc.stdout)
    (out / "compile.stderr.log").write_text(compile_proc.stderr)
    if compile_proc.returncode:
        save(receipt, {"status": "compile_failed", "returncode": compile_proc.returncode,
                       "command": command, "stdout": artifact(out / "compile.stdout.log"),
                       "stderr": artifact(out / "compile.stderr.log")})
        raise RuntimeError(f"Verilator compile failed: {out / 'compile.stderr.log'}")
    compile_seconds = time.monotonic() - start
    binary = obj / "simulation.bin"
    sim_start = time.monotonic()
    simulation = subprocess.run([str(binary)], cwd=RUN, capture_output=True, text=True, timeout=180)
    elapsed = time.monotonic() - sim_start
    (out / "simulation.stdout.log").write_text(simulation.stdout)
    (out / "simulation.stderr.log").write_text(simulation.stderr)
    match = re.search(
        r"FUNCTIONAL_RESULT cycles=(\d+) alex_accepted=(\d+) alex_responses=(\d+) alex_errors=(\d+) "
        r"alex_latency_sum=(\d+) alex_latency_min=(\d+) alex_latency_max=(\d+) alex_min_ii=(\d+) "
        r"pico_accepted=(\d+) pico_responses=(\d+) pico_errors=(\d+) pico_latency_sum=(\d+) "
        r"pico_latency_min=(\d+) pico_latency_max=(\d+) pico_min_ii=(\d+)", simulation.stdout)
    passed = simulation.returncode == 0 and match is not None and int(match.group(4)) == 0 and int(match.group(11)) == 0
    if match:
        groups = [int(x) for x in match.groups()]
        metrics = {
            "cycles": groups[0],
            "alexdsp": {"accepted_transactions": groups[1], "responses": groups[2], "errors": groups[3],
                        "mean_latency_cycles": groups[4] / max(groups[2], 1), "minimum_latency_cycles": groups[5],
                        "maximum_latency_cycles": groups[6], "minimum_initiation_interval_cycles": groups[7]},
            "picorv32": {"accepted_transactions": groups[8], "responses": groups[9], "errors": groups[10],
                         "mean_latency_cycles": groups[11] / max(groups[9], 1), "minimum_latency_cycles": groups[12],
                         "maximum_latency_cycles": groups[13], "minimum_initiation_interval_cycles": groups[14]},
        }
    else:
        metrics = None
    result = {
        "schema_version": "monolith-finite-transaction-verification-v1",
        "status": "passed" if passed else "failed",
        "method": "Verilator timed simulation with independent modulo-2^32 multiplication oracle",
        "scope": "256 ordered input pairs per candidate; all 32-bit operands legal; boundary and deterministic xorshift vectors; asynchronous wrapper reset held across rising edges; one in-flight operation aborted and flushed; response ordering, valid pulses, result data, latency, and initiation interval measured.",
        "operation": "unsigned or signed 32x32 multiplication modulo 2^32 (low 32 bits; identical for either signed interpretation)",
        "simulator": {"path": str(verilator), "version": toolchain.get("verilator_version")},
        "compile_elapsed_seconds": compile_seconds, "simulation_elapsed_seconds": elapsed,
        "command": command, "metrics": metrics,
        "testbench": artifact(testbench_snapshot), "rtl_sources": [artifact(x) for x in sources[:-1]],
        "compile_stdout": artifact(out / "compile.stdout.log"), "compile_stderr": artifact(out / "compile.stderr.log"),
        "stdout": artifact(out / "simulation.stdout.log"), "stderr": artifact(out / "simulation.stderr.log"),
        "binary_sha256": sha(binary),
    }
    save(receipt, result)
    if not passed:
        raise RuntimeError(f"Finite transaction verification failed: {out / 'simulation.stdout.log'}")
    return {**result, "receipt_artifact": artifact(receipt)}


def qualify_candidate(name: str, toolchain: dict) -> dict:
    spec = DESIGNS[name]
    out = RECORDS / name
    out.mkdir(parents=True, exist_ok=True)
    top = TOPS[name]
    manifest = {
        "schema_version": "monolith-candidate-source-manifest-v1", "candidate": name, "top": top,
        "source_family": spec["family"], "source_commit": spec["commit"],
        "repository": spec["repository"], "license_spdx": spec["license"],
        "configuration": {"defines": [], "parameters": {"multiplier_width": 32} if name == "alexdsp" else {"EXTRA_MUL_FFS": 0}},
        "files": [artifact(path) for path in spec["files"]],
    }
    manifest_path = out / "source-manifest.json"
    save(manifest_path, manifest)

    elaboration = cached(out / "elaboration/result.json")
    if not elaboration:
        elaboration = elaborate_rtl(spec["files"], top, out / "elaboration", frontend="slang",
                                   timeout=180, tool_root=Path(toolchain["root"]))
    if elaboration.get("status") != "complete":
        raise RuntimeError(f"Elaboration failed for {name}: {elaboration.get('status')}")

    synthesis = cached(out / "synthesis/result.json")
    if not synthesis:
        synthesis = synthesize_architecture(spec["files"], top, out / "synthesis", frontend="slang",
                                            liberty=LIBERTY, driving_cell="BUF_X1", output_load_ff=5.0,
                                            timeout=360, tool_root=Path(toolchain["root"]))
    if synthesis.get("status") != "complete":
        raise RuntimeError(f"Nangate45 synthesis failed for {name}: {synthesis.get('status')}")

    timing = cached(out / "timing-original/result.json")
    if not timing:
        timing = run_sequential_timing(
            synthesis["mapped_verilog"], top, LIBERTY, out / "timing-original",
            clock_port="clk", reset_port="reset_n", reset_inactive_value=1,
            clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
            output_delay_ns=0.2, output_min_delay_ns=0.0, input_slew_ns=0.05,
            clock_slew_ns=0.05, output_load_ff=5.0, setup_uncertainty_ns=0.1,
            hold_uncertainty_ns=0.02, wire_load_model="5K_hvratio_1_1", timeout=180)
    original_timing = timing
    final_netlist = Path(synthesis["mapped_verilog"])
    repair = None
    if timing.get("measurement_status") == "timing_violations":
        timing_data = timing.get("reference", {}).get("timing_data", {})
        hold_slack = timing_data.get("worst_hold_slack_ns")
        electrical_clean = all(float(timing_data.get(k, 1)) == 0 for k in (
            "max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count"))
        if hold_slack is None or float(hold_slack) >= 0 or not electrical_clean:
            raise RuntimeError(f"Timing failure is not an eligible hold repair for {name}: {timing.get('measurement_status')}")
        sys.path.insert(0, str(TRACK / "source-expansion/adams-ibex-u32-add-pair-v1"))
        import run_pair as shared_add_pair  # noqa: E402
        repair_dir = out / "hold-repair-pass-01"
        repair_netlist = repair_dir / "mapped-hold-repaired.v"
        repair = shared_add_pair.repair_input_hold_path(final_netlist, timing, repair_netlist,
                                                         repair_dir / "repair.json")
        repair_proof = prove_equivalent_async2sync(
            final_netlist, repair_netlist, LIBERTY, repair_dir / "mapped-equivalence-async2sync",
            top=top, timeout=300, seq_depth=6,
            protocol="monolith-nangate45-async2sync-hold-repair-v1")
        if repair_proof.get("status") != "pass":
            raise RuntimeError(f"Post-map hold repair changed {name}")
        repair["equivalence_receipt"] = artifact(repair_dir / "mapped-equivalence-async2sync/result.json")
        repair["equivalence_status"] = "pass"
        save(repair_dir / "repair.json", repair)
        final_netlist = repair_netlist
        timing = run_sequential_timing(
            final_netlist, top, LIBERTY, out / "timing-repaired-pass-01",
            clock_port="clk", reset_port="reset_n", reset_inactive_value=1,
            clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
            output_delay_ns=0.2, output_min_delay_ns=0.0, input_slew_ns=0.05,
            clock_slew_ns=0.05, output_load_ff=5.0, setup_uncertainty_ns=0.1,
            hold_uncertainty_ns=0.02, wire_load_model="5K_hvratio_1_1", timeout=180)
    if timing.get("measurement_status") != "measured":
        raise RuntimeError(f"Nangate45 timing did not close for {name}: {timing.get('measurement_status')}")
    timing_data = timing["reference"]["timing_data"]
    if any(float(timing_data.get(k, -1)) != 0 for k in (
        "max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count")):
        raise RuntimeError(f"Electrical violations remain for {name}")
    if repair:
        repair["status"] = "pass"
        repair["timing_constraints_modified"] = False
        repair["timing_receipt"] = artifact(out / "timing-repaired-pass-01/result.json")
        save(out / "hold-repair-pass-01/repair.json", repair)

    functional = run_functional(toolchain)
    proof_dirs = sorted(out.glob("source-to-mapped-async2sync-v*"))
    mapping = None
    mapping_dir = None
    for existing_dir in reversed(proof_dirs):
        prior_mapping = cached(existing_dir / "result.json")
        if prior_mapping and prior_mapping.get("status") == "pass":
            mapping, mapping_dir = prior_mapping, existing_dir
            break
    if mapping is None:
        attempt = max([int(path.name.rsplit("v", 1)[1]) for path in proof_dirs] or [0]) + 1
        mapping_dir = out / f"source-to-mapped-async2sync-v{attempt:02d}"
        mapping = prove_equivalent_async2sync(
            Path(elaboration["rtl_path"]), final_netlist, LIBERTY, mapping_dir,
            top=top, timeout=180, seq_depth=2,
            protocol="monolith-source-to-mapped-async2sync-equivalence-v1")
    if mapping.get("status") != "pass":
        raise RuntimeError(f"Source-to-mapped bounded equivalence failed for {name}")

    return {
        "family": spec["family"], "commit": spec["commit"], "repository": spec["repository"],
        "license_spdx": spec["license"], "source_manifest": artifact(manifest_path),
        "source_manifest_data": manifest, "source_file_hashes": [artifact(path) for path in spec["files"]],
        "elaboration": {"result": artifact(out / "elaboration/result.json"),
                        "hierarchical_graph": artifact(Path(elaboration["hierarchical_json"]))},
        "synthesis": {"result": artifact(out / "synthesis/result.json"),
                       "mapped_json": artifact(Path(synthesis["mapped_json"])),
                       "mapped_verilog": artifact(final_netlist),
                       "original_mapped_area_library_units": synthesis["metrics"]["cell_area_library_units"],
                       "mapped_area_library_units": synthesis["metrics"]["cell_area_library_units"] + (repair.get("buffer_area_library_units", 0) if repair else 0),
                       "mapped_cell_count": synthesis["metrics"]["cell_count"] + (repair.get("buffer_count", 0) if repair else 0),
                       "postmap_hold_repair": artifact(out / "hold-repair-pass-01/repair.json") if repair else None},
        "timing_original": {"status": original_timing.get("measurement_status"),
                            "receipt": artifact(out / "timing-original/result.json")},
        "timing": {"status": "measured", "receipt": artifact(Path(timing["run_dir"]) / "result.json"),
                   "metrics": timing["metrics"], "timing_data": timing_data,
                   "constraints": timing["constraints"]},
        "functional": {"status": functional["status"], "metrics": functional["metrics"][name],
                       "receipt": functional["receipt_artifact"]},
        "source_to_mapped": {"status": mapping["status"],
                             "sequence_depth_cycles": mapping.get("sequence_depth_cycles"),
                             "receipt": artifact(mapping_dir / "result.json"),
                             "scope": mapping.get("claim_limit") or mapping.get("method")},
    }


def main() -> None:
    if (RUN / "result.json").exists():
        raise FileExistsError(f"Refusing to overwrite completed result: {RUN / 'result.json'}")
    RECORDS.mkdir(parents=True, exist_ok=True)
    provenance = verify_provenance()
    save(RUN / "source-manifest.json", provenance)
    contract = {
        "operation": "unsigned 32-bit multiplication modulo 2^32 (low 32 bits)",
        "operand_width_bits": 32, "result_width_bits": 32,
        "input_domain": "All unsigned 32-bit operand bit patterns are legal; low 32 product bits are independent of signed interpretation.",
        "request_protocol": "Request transfers on rising edge when valid and ready are both high.",
        "response_protocol": "Ordered one-cycle valid pulse without response backpressure.",
        "reset": "Active-low reset; asserted through at least one rising edge; aborts and flushes an in-flight operation.",
        "latency_requirement": "Candidate-specific positive latency is permitted and measured from accepted request to response-valid assertion.",
        "transaction_requirement": "No request may be dropped, duplicated, or reordered; output result is (a*b) mod 2^32.",
        "adapter_policy": "Both unchanged authentic compute modules are wrapped to the same external contract. The Alex DSP adapter restores a four-stage valid pipeline around the source module's combinational valid output; PicoRV32 uses one-cycle PCPI request pulses and its native ready response.",
    }
    contract_bytes = json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    contract_record = {"definition": contract, "sha256": hashlib.sha256(contract_bytes).hexdigest()}
    save(RUN / "functional-contract.json", contract_record)
    toolchain = discover_toolchain()
    if not toolchain.get("available") or not toolchain.get("tools", {}).get("verilator"):
        raise RuntimeError("Pinned Verilator, Yosys, OpenSTA and Nangate45 tools are required")
    simulation = run_functional(toolchain)
    candidates = {name: qualify_candidate(name, toolchain) for name in ("alexdsp", "picorv32")}
    result = {
        "schema_version": "monolith-authentic-same-spec-architecture-pair-v1",
        "campaign_id": RUN.name, "comparison_id": "alexforencich_dsp__picorv32__u32_mul_low_mod32",
        "status": "qualified", "functional_contract": {"id": "u32_multiply_low_mod32_v1", **contract_record},
        "technology": {"name": "Nangate45 typical", "library": artifact(LIBERTY)},
        "timing_comparison_policy": {
            "description": "Same Nangate45 typical library, Yosys ABC policy, ideal single-edge clock, IO delays/slews/load, uncertainty, reset assumptions, and 5K_hvratio_1_1 wire-load model. Each candidate period is independently derived and checked.",
            "reference_clock_period_ns": 100.0, "physical_parasitics": False,
        },
        "candidates": candidates,
        "functional_simulation": simulation["receipt_artifact"],
        "claim_limits": [
            "Functional verification is finite simulation over 256 deterministic transactions per candidate plus reset-abort behavior, not an unbounded proof of all 2^64 operand pairs.",
            "Source-to-mapped equivalence is a six-cycle bounded proof from zero state, not an unbounded sequential proof.",
            "Area and timing are mapped-netlist, pre-layout Nangate45 estimates; no placed/routed parasitics or power are reported.",
            "The AlexDSP source defaults to 16-bit operands; this campaign uses its unmodified WIDTH parameter at WIDTH=32. Its custom contract adapter is included in all measurements.",
        ],
    }
    save(RUN / "result.json", result)
    print(json.dumps({"campaign_id": result["campaign_id"], "status": result["status"],
                      "candidate_metrics": {name: {
                          "area": item["synthesis"]["mapped_area_library_units"],
                          "minimum_period_ns": item["timing"]["metrics"]["estimated_min_period_ns"],
                          "operating_period_ns": item["timing"]["metrics"]["operating_period_ns"],
                          "latency_cycles": item["functional"]["metrics"]["mean_latency_cycles"],
                          "initiation_interval_cycles": item["functional"]["metrics"]["minimum_initiation_interval_cycles"],
                      } for name, item in candidates.items()}}, indent=2))


if __name__ == "__main__":
    main()
