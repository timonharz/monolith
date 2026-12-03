#!/usr/bin/env python3
"""Verify, map, time, and qualify three authentic AES inverse S-box components."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
TOOL_ROOT = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite"
YOSYS = TOOL_ROOT / "bin/yosys"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
SECWORKS = ROOT / "runs/monolith-real-1/sources/aes/src/rtl/aes_inv_sbox.v"
SECWORKS_SHA = "2e64290bf10830008b6cb58427af39e2c6ae9dff5f4cfc282d3afba0cb8dbc35"
SECWORKS_COMMIT = "80dc4718e1dcbbdb4b0dd1bdb393d8f7b98981dc"
ADAPTER = RUN / "four_lane_inverse_adapters.sv"
SOURCE_PROOF = RUN / "source-proof-v1"
SHARED_TIMING = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/secworks-aes-sbox-pair-v1/run_strict_timing.py"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import pinned research module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FORWARD = load_module(
    "secworks_forward_source_proof",
    ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/secworks-aes-sbox-pair-v1/run_source_proof.py",
)
OT = load_module(
    "opentitan_forward_source_proof",
    ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/opentitan-secworks-aes-sbox-pair-v1/run_source_proof.py",
)

sys.path.insert(0, str(ROOT))
from monolith.architecture_eda import synthesize_architecture  # noqa: E402
from monolith.real_eda import _finish, _read, _run_yosys, _sources, discover_toolchain  # noqa: E402
from monolith.real_timing import discover_opensta  # noqa: E402


SPECS = {
    "secworks_rom": {
        "top": "aes_inv_sbox", "files": [SECWORKS], "family": "secworks_aes",
        "tier": "A_authentic_unmodified_32bit_source",
        "original_module": SECWORKS, "commit": SECWORKS_COMMIT,
        "license_spdx": "BSD-2-Clause",
    },
    "opentitan_canright": {
        "top": "opentitan_aes_inv_canright32",
        "files": OT.source_files("canright")[:-1] + [ADAPTER],
        "family": "opentitan_aes",
        "tier": "B_authentic_8bit_component_with_identical_four_lane_adapter",
        "original_module": OT.UPSTREAM / OT.SBOX_FILES["canright"],
        "commit": OT.COMMIT, "license_spdx": "Apache-2.0",
    },
    "opentitan_lut": {
        "top": "opentitan_aes_inv_lut32",
        "files": OT.source_files("lut")[:-1] + [ADAPTER],
        "family": "opentitan_aes",
        "tier": "B_authentic_8bit_component_with_identical_four_lane_adapter",
        "original_module": OT.UPSTREAM / OT.SBOX_FILES["lut"],
        "commit": OT.COMMIT, "license_spdx": "Apache-2.0",
    },
}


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


def load_status(path: Path, required: str) -> dict:
    value = json.loads(path.read_text())
    if value["status"] != required:
        raise ValueError(f"{path} requires status {required}")
    return value


def check_sources() -> dict:
    manifest_path = ROOT / "runs/monolith-real-1/sources/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    source = next(item for item in manifest["sources"] if item["family"] == "aes")
    pinned = next(item for item in source["source_files"]
                  if item["relative_path"] == "src/rtl/aes_inv_sbox.v")
    if (source["commit"] != SECWORKS_COMMIT or source["license_spdx"] != "BSD-2-Clause" or
            pinned["sha256"] != SECWORKS_SHA or sha(SECWORKS) != SECWORKS_SHA):
        raise ValueError("Pinned unmodified Secworks inverse S-box changed")
    ot_pins = OT.check_sources()
    if ot_pins["commit"] != OT.COMMIT or ot_pins["license_spdx"] != "Apache-2.0":
        raise ValueError("Pinned unmodified OpenTitan source changed")
    adapter = ADAPTER.read_text()
    if adapter.count(".op_i(aes_pkg::CIPH_INV)") != 2 or adapter.count("lane < 4") != 2:
        raise ValueError("Inverse S-box adapter no longer fixes four inverse lanes")
    return {
        "schema_version": "monolith-aes-inverse-source-pins-v1",
        "secworks_manifest": ref(manifest_path),
        "secworks_commit": SECWORKS_COMMIT,
        "secworks_original": ref(SECWORKS),
        "secworks_license": ref(ROOT / "runs/monolith-real-1/sources/aes/LICENSE"),
        "opentitan_forward_source_pins": ref(OT.RUN / "source-proof-v1/source-pins.json"),
        "opentitan_commit": OT.COMMIT,
        "opentitan_original_modules": {
            name: ref(SPECS[name]["original_module"])
            for name in ("opentitan_canright", "opentitan_lut")
        },
        "opentitan_license": ref(OT.UPSTREAM / "LICENSE"),
        "research_adapter": ref(ADAPTER),
        "source_files": {name: [ref(path) for path in spec["files"]]
                         for name, spec in SPECS.items()},
    }


def inverse_table() -> list[int]:
    forward = [FORWARD.sbox(value) for value in range(256)]
    if len(set(forward)) != 256 or (forward[0], forward[0x53], forward[0xFF]) != (
            0x63, 0xED, 0x16):
        raise ValueError("Independent forward AES GF oracle changed")
    inverse = [0] * 256
    for source, target in enumerate(forward):
        inverse[target] = source
    if (inverse[0x63], inverse[0xED], inverse[0x16]) != (0, 0x53, 0xFF):
        raise ValueError("Independent inverse AES known answers changed")
    return inverse


def oracle(path: Path) -> None:
    values = inverse_table()
    lines = ["module aes_inv_sbox_oracle(input wire [31:0] sboxw, output wire [31:0] new_sboxw);",
             "  function [7:0] substitute;", "    input [7:0] value;",
             "    begin", "      case (value)"]
    lines += [f"        8'h{x:02x}: substitute = 8'h{y:02x};"
              for x, y in enumerate(values)]
    lines += ["        default: substitute = 8'hxx;",
              "      endcase", "    end", "  endfunction"]
    for high in (31, 23, 15, 7):
        lines.append(
            f"  assign new_sboxw[{high}:{high-7}] = substitute(sboxw[{high}:{high-7}]);")
    lines += ["endmodule", ""]
    path.write_text("\n".join(lines))
    (path.parent / "inverse-oracle-table.hex").write_text(
        "".join(f"{value:02x}\n" for value in values))


def slang_filelist(out: Path, name: str) -> Path:
    spec = SPECS[name]
    filelist = out / "sources.f"
    filelist.write_text(
        "--top\n" + spec["top"] + "\n" +
        "\n".join(map(str, spec["files"])) + "\n")
    return filelist


def run_yosys_sat(out: Path, script: str, timeout: int = 300) -> tuple[str, int | None, float]:
    if not out.is_dir():
        out.mkdir()
    (out / "proof.ys").write_text(script)
    started = time.monotonic()
    try:
        proc = subprocess.run([str(YOSYS), "-Q", "-T", "-s", "proof.ys"],
                              cwd=out, capture_output=True, text=True, timeout=timeout)
        output, code, timed_out = proc.stdout + proc.stderr, proc.returncode, False
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or b"").decode() + (exc.stderr or b"").decode()
        code, timed_out = None, True
    (out / "yosys.log").write_text(output)
    status = "pass" if code == 0 and "SUCCESS!" in output else "timeout" if timed_out else "fail"
    return status, code, round(time.monotonic() - started, 3)


def source_proof() -> dict:
    if SOURCE_PROOF.exists():
        raise FileExistsError(f"Refusing to overwrite source campaign: {SOURCE_PROOF}")
    pins = check_sources()
    SOURCE_PROOF.mkdir()
    save(SOURCE_PROOF / "source-pins.json", pins)
    oracle_path = SOURCE_PROOF / "aes_inv_sbox_oracle.v"
    oracle(oracle_path)
    results = {}
    for name, spec in SPECS.items():
        out = SOURCE_PROOF / name
        top = spec["top"]
        if name == "secworks_rom":
            front = f"read_verilog -sv {SECWORKS}\n"
        else:
            out.mkdir()
            slang_filelist(out, name)
            front = "read_slang -F sources.f\n"
        script = (
            front + f"read_verilog -sv {oracle_path}\n"
            f"miter -equiv -make_assert aes_inv_sbox_oracle {top} aes_inv_sbox_miter\n"
            "hierarchy -check -top aes_inv_sbox_miter\nproc\nflatten\nmemory_map\nopt\n"
            "sat -prove-asserts -verify -show-inputs -show-outputs\nstat\n")
        status, code, elapsed = run_yosys_sat(out, script)
        result = {
            "schema_version": "monolith-aes-inverse-source-to-oracle-v1",
            "candidate": name, "status": status, "returncode": code,
            "source_files": [ref(path) for path in spec["files"]],
            "independent_oracle": ref(oracle_path),
            "proof_script": ref(out / "proof.ys"), "proof_log": ref(out / "yosys.log"),
            "elapsed_seconds": elapsed,
            "method": "Yosys exact arbitrary-32-bit combinational SAT against independent AES inverse-table oracle.",
            "scope": "Four-byte AES inverse substitution only; no full AES core, clocked latency, throughput, power or side-channel claim.",
        }
        save(out / "result.json", result)
        results[name] = result
    status = "pass" if all(item["status"] == "pass" for item in results.values()) else "incomplete"
    summary = {
        "schema_version": "monolith-aes-inverse-source-proof-campaign-v1",
        "status": status, "source_pins": ref(SOURCE_PROOF / "source-pins.json"),
        "independent_oracle": ref(oracle_path),
        "oracle_table": ref(SOURCE_PROOF / "inverse-oracle-table.hex"),
        "proofs": {name: ref(SOURCE_PROOF / name / "result.json") for name in results},
        "results": {name: item["status"] for name, item in results.items()},
    }
    save(SOURCE_PROOF / "result.json", summary)
    return summary


def graph(name: str) -> dict:
    check_sources()
    load_status(SOURCE_PROOF / name / "result.json", "pass")
    spec = SPECS[name]
    out = RUN / "candidates" / name / "elaboration"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite graph: {out}")
    out.mkdir(parents=True)
    filelists = {}
    script = _read(spec["files"], spec["top"], frontend="slang", filelists=filelists)
    script += (f"hierarchy -check -top {spec['top']}\nproc\nopt_clean -purge\n"
               "check -assert\nwrite_json hierarchy.json\n")
    tool = discover_toolchain()
    result = _run_yosys(
        out, {"kind": "original_source_hierarchical_graph",
              "source": _sources(spec["files"]), "top": spec["top"],
              "frontend": "Slang exact upstream RTL plus explicit adapter where applicable",
              "toolchain": tool},
        script, ["hierarchy.json"], 240, True, tool, filelists)
    if result["status"] == "complete":
        return _finish(result, hierarchy_json=str(out / "hierarchy.json"))
    return result


def synthesis(name: str) -> dict:
    check_sources()
    load_status(SOURCE_PROOF / name / "result.json", "pass")
    spec = SPECS[name]
    out = RUN / "candidates" / name / "synthesis"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite synthesis: {out}")
    return synthesize_architecture(
        spec["files"], spec["top"], out, frontend="slang", liberty=LIBERTY,
        driving_cell="BUF_X1", output_load_ff=5.0, timeout=300, tool_root=TOOL_ROOT)


def mapped_proof(name: str) -> dict:
    check_sources()
    spec = SPECS[name]
    base = RUN / "candidates" / name
    mapping = load_status(base / "synthesis/result.json", "complete")
    metrics = mapping["metrics"]
    if (mapping["unmapped_cell_types"] or metrics["ff_count"] != 0 or
            metrics["latch_cell_count"] != 0):
        raise ValueError("Non-combinational or unmapped final netlist")
    netlist = base / "synthesis/mapped.v"
    out = base / "source-to-final-map-v1"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite map proof: {out}")
    out.mkdir()
    top = spec["top"]
    gate_top = f"{top}_gate"
    changed, count = re.subn(r"(?m)^(\s*module\s+)" + re.escape(top) + r"(?=\s*[\(#])",
                             r"\g<1>" + gate_top, netlist.read_text(), count=1)
    if count != 1:
        raise ValueError("Expected exactly one mapped top")
    gate = out / "gate.v"
    gate.write_text(changed)
    if name == "secworks_rom":
        front = f"read_verilog -sv {SECWORKS}\n"
    else:
        slang_filelist(out, name)
        front = "read_slang -F sources.f\n"
    script = (
        f"read_liberty -ignore_miss_func {LIBERTY}\n" + front +
        f"rename {top} {top}_gold\nread_verilog -sv {gate}\n"
        f"miter -equiv -make_assert {top}_gold {gate_top} aes_inv_sbox_miter\n"
        "hierarchy -check -top aes_inv_sbox_miter\nproc\nflatten\nmemory_map\nopt\n"
        "sat -prove-asserts -verify -show-inputs -show-outputs\nstat\n")
    # This stage already owns its output directory so execute in place.
    (out / "proof.ys").write_text(script)
    started = time.monotonic()
    try:
        proc = subprocess.run([str(YOSYS), "-Q", "-T", "-s", "proof.ys"], cwd=out,
                              capture_output=True, text=True, timeout=300)
        output, code, timed_out = proc.stdout + proc.stderr, proc.returncode, False
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or b"").decode() + (exc.stderr or b"").decode()
        code, timed_out = None, True
    (out / "yosys.log").write_text(output)
    status = "pass" if code == 0 and "SUCCESS!" in output else "timeout" if timed_out else "fail"
    result = {
        "schema_version": "monolith-aes-inverse-source-to-final-map-v1",
        "candidate": name, "status": status, "returncode": code,
        "source_files": [ref(path) for path in spec["files"]],
        "mapped_netlist": ref(netlist), "mapped_proof_copy": ref(gate),
        "synthesis": ref(base / "synthesis/result.json"), "liberty": ref(LIBERTY),
        "proof_script": ref(out / "proof.ys"), "proof_log": ref(out / "yosys.log"),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "method": "Yosys arbitrary-32-bit-input exact source-to-final-map SAT with imported Nangate45 Liberty functions.",
        "scope": "Combinational inverse S-box source-to-map equivalence only.",
    }
    save(out / "result.json", result)
    return result


def timing(name: str) -> dict:
    check_sources()
    spec = SPECS[name]
    base = RUN / "candidates" / name
    netlist = base / "synthesis/mapped.v"
    proof = load_status(base / "source-to-final-map-v1/result.json", "pass")
    if proof["mapped_netlist"] != ref(netlist):
        raise ValueError("Exact source-to-map proof does not cover this map")
    out = base / "strict-timing-original-v2"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite timing: {out}")
    out.mkdir()
    sys.path.insert(0, str(SHARED_TIMING.parent))
    try:
        shared = load_module("secworks_forward_strict_timing", SHARED_TIMING)
    finally:
        sys.path.pop(0)
    tcl_body = shared.script(netlist)
    old = "link_design -no_black_boxes aes_sbox"
    if tcl_body.count(old) != 1:
        raise ValueError("Shared timing harness top cannot be adapted unambiguously")
    tcl = out / "timing.tcl"
    tcl.write_text(tcl_body.replace(old, f"link_design -no_black_boxes {spec['top']}"))
    tool = discover_opensta()
    if not tool["available"]:
        raise RuntimeError("Native OpenSTA unavailable")
    command = [tool["executable"], "-no_splash", "-no_init", "-exit", str(tcl)]
    started = time.monotonic()
    try:
        proc = subprocess.run(command, cwd=out, capture_output=True, text=True, timeout=180)
        output, code, timed_out = proc.stdout + proc.stderr, proc.returncode, False
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or b"").decode() + (exc.stderr or b"").decode()
        code, timed_out = None, True
    (out / "tool.log").write_text(output)
    data = {}
    path = out / "timing-data.txt"
    if path.is_file():
        for line in path.read_text().splitlines():
            key, value = line.split(maxsplit=1)
            data[key] = value
    status = "timeout" if timed_out else data.get("status", "tool_error") if code == 0 else "tool_error"
    violations = {}
    for key in ("max_slew_violation_count", "max_capacitance_violation_count",
                "max_fanout_violation_count"):
        value = data.get(key)
        violations[key] = int(value) if value is not None and value.isdigit() else None
    delay = float(data["critical_path_ns"]) if status == "measured" else None
    if status == "measured" and (not math.isfinite(delay) or delay <= 0 or
                                 data.get("sequential_cells") != "0" or
                                 data.get("input_ports") != "32" or data.get("output_ports") != "32" or
                                 any(value != 0 for value in violations.values())):
        status, delay = "invalid_measurement", None
    result = {
        "schema_version": "monolith-aes-inverse-strict-combinational-timing-v1",
        "candidate": name, "status": status, "returncode": code,
        "netlist": ref(netlist), "synthesis": ref(base / "synthesis/result.json"),
        "source_to_final_map": ref(base / "source-to-final-map-v1/result.json"),
        "liberty": ref(LIBERTY), "shared_harness": ref(SHARED_TIMING),
        "constraints": shared.CONSTRAINTS, "toolchain": tool,
        "command": command, "timed_out": timed_out,
        "timing_data": data, "electrical_violations": violations,
        "critical_path_ns": delay, "script": ref(tcl),
        "log": ref(out / "tool.log"),
        "sdc": ref(out / "constraints.sdc") if (out / "constraints.sdc").is_file() else None,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "interpretation": "Pre-layout 32-bit combinational input-to-output delay with 0.05 ns input transition, 5 fF output load, Nangate45 typical and 5K wire-load model. No clocked throughput, power, routing or side-channel inference.",
    }
    save(out / "result.json", result)
    return result


def qualification() -> dict:
    if (RUN / "qualification-v1").exists():
        raise FileExistsError("Refusing to overwrite inverse S-box qualification")
    pins = check_sources()
    campaign = load_status(SOURCE_PROOF / "result.json", "pass")
    forward_qual = load_status(
        ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/secworks-aes-sbox-pair-v1/qualification-v1/result.json",
        "qualified_authentic_combinational_area_delay_only")
    candidates = {}
    for name, spec in SPECS.items():
        base = RUN / "candidates" / name
        source = load_status(SOURCE_PROOF / name / "result.json", "pass")
        graph_result = load_status(base / "elaboration/result.json", "complete")
        synthesis_result = load_status(base / "synthesis/result.json", "complete")
        mapped = load_status(base / "source-to-final-map-v1/result.json", "pass")
        timed = load_status(base / "strict-timing-original-v2/result.json", "measured")
        source_refs = [ref(path) for path in spec["files"]]
        netlist = ref(base / "synthesis/mapped.v")
        if (source["source_files"] != source_refs or mapped["source_files"] != source_refs or
                mapped["mapped_netlist"] != netlist or timed["netlist"] != netlist or
                timed["constraints"] != forward_qual["common_timing_constraints"] or
                timed["liberty"] != ref(LIBERTY) or
                any(value != 0 for value in timed["electrical_violations"].values())):
            raise ValueError(f"Original source, final map, or timing scope mismatch: {name}")
        metrics = synthesis_result["metrics"]
        if (synthesis_result["unmapped_cell_types"] or metrics["ff_count"] != 0 or
                metrics["latch_cell_count"] != 0 or
                metrics["cell_area_library_units"] <= 0 or timed["critical_path_ns"] <= 0):
            raise ValueError(f"Invalid combinational PPA: {name}")
        graph_path = base / "elaboration/hierarchy.json"
        graph = json.loads(graph_path.read_text())
        if spec["top"] not in graph["modules"] or not graph["modules"][spec["top"]]["cells"]:
            raise ValueError(f"Original source hierarchy absent: {name}")
        if name != "secworks_rom" and len(graph["modules"][spec["top"]]["cells"]) != 4:
            raise ValueError(f"Four original module instances absent: {name}")
        candidates[name] = {
            "candidate_id": f"{spec['family']}__inverse_sbox32_{name.split('_')[-1]}",
            "source_family": spec["family"], "source_commit": spec["commit"],
            "license_spdx": spec["license_spdx"], "provenance_tier": spec["tier"],
            "original_module": ref(spec["original_module"]),
            "rtl_source_hashes": source_refs,
            "adapter": ref(ADAPTER) if name != "secworks_rom" else None,
            "source_to_spec": ref(SOURCE_PROOF / name / "result.json"),
            "graph_reference": ref(graph_path),
            "architecture_fingerprint": sha(graph_path),
            "elaboration": ref(base / "elaboration/result.json"),
            "synthesis": ref(base / "synthesis/result.json"),
            "mapped_netlist": netlist,
            "source_to_mapped": ref(base / "source-to-final-map-v1/result.json"),
            "timing_receipt": ref(base / "strict-timing-original-v2/result.json"),
            "cell_area_library_units": metrics["cell_area_library_units"],
            "mapped_cell_count": metrics["cell_count"],
            "critical_path_ns": timed["critical_path_ns"],
            "electrical_violations": timed["electrical_violations"],
            "latency_cycles": None, "throughput_operations_per_second": None,
            "power_watts": None,
            "evaluation_runtime_seconds": sum(float(item.get("elapsed_seconds", 0))
                                              for item in (source, graph_result, synthesis_result,
                                                           mapped, timed)),
        }
    definition = {
        "id": "aes-inverse-sbox-four-parallel-bytes-v1",
        "description": "Apply the AES inverse substitution independently to each byte of a 32-bit input word.",
        "input_width_bits": 32, "output_width_bits": 32,
        "operand_domain": "All 2^32 input words; one combinational evaluation per word",
        "independent_oracle": "Inverse permutation of the independently computed AES GF(2^8) forward S-box",
        "sequential_state": False, "clock": None, "latency_cycles": None,
        "sustained_throughput": None,
    }
    contract = {
        "definition": definition,
        "sha256": hashlib.sha256(json.dumps(definition, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
    }
    by_id = {item["candidate_id"]: item for item in candidates.values()}
    pareto = [
        item["candidate_id"] for item in candidates.values()
        if not any(other["cell_area_library_units"] <= item["cell_area_library_units"] and
                   other["critical_path_ns"] <= item["critical_path_ns"] and
                   (other["cell_area_library_units"] < item["cell_area_library_units"] or
                    other["critical_path_ns"] < item["critical_path_ns"])
                   for other in candidates.values())
    ]
    if len(by_id) != 3 or not pareto:
        raise ValueError("Inverse S-box candidate IDs or Pareto set invalid")
    result = {
        "schema_version": "monolith-aes-inverse-three-source-comparison-v1",
        "status": "qualified_mixed_tier_three_candidate_inverse_sbox",
        "functional_contract": contract,
        "metric_cohort": "combinational_area_propagation_delay_only",
        "technology": {"name": "Nangate45 typical", "library": ref(LIBERTY)},
        "common_timing_constraints": forward_qual["common_timing_constraints"],
        "source_pins": ref(SOURCE_PROOF / "source-pins.json"),
        "source_proof_campaign": ref(SOURCE_PROOF / "result.json"),
        "independent_oracle": ref(SOURCE_PROOF / "inverse-oracle-table.hex"),
        "candidates": candidates,
        "objective_preferences": {
            "cell_area_library_units": min(candidates.values(), key=lambda item: item["cell_area_library_units"])["candidate_id"],
            "critical_path_ns": min(candidates.values(), key=lambda item: item["critical_path_ns"])["candidate_id"],
        },
        "pareto_front_area_delay": pareto,
        "source_family_count": 2,
        "provenance_tiers": {
            "secworks_rom": SPECS["secworks_rom"]["tier"],
            "opentitan_canright": SPECS["opentitan_canright"]["tier"],
            "opentitan_lut": SPECS["opentitan_lut"]["tier"],
        },
        "claim_limits": "Three independently proven authentic source components under one inverse four-byte contract, but two OpenTitan candidates use an explicit research-only replication adapter. Pre-layout area/delay only; no full AES core, clocked latency/throughput, power, side-channel, routing, silicon, or learned-policy claim. The same source families also occur in the forward-S-box cohort and must share leakage groups.",
    }
    out = RUN / "qualification-v1"
    out.mkdir()
    save(out / "result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("source-proof", "graph", "synthesis",
                                          "mapped-proof", "timing", "qualification"))
    parser.add_argument("candidate", nargs="?", choices=sorted(SPECS))
    args = parser.parse_args()
    if args.stage in ("source-proof", "qualification") and args.candidate is not None:
        parser.error(f"{args.stage} does not take a candidate")
    if args.stage not in ("source-proof", "qualification") and args.candidate is None:
        parser.error(f"{args.stage} requires a candidate")
    if args.stage == "source-proof":
        result = source_proof()
    elif args.stage == "graph":
        result = graph(args.candidate)
    elif args.stage == "synthesis":
        result = synthesis(args.candidate)
    elif args.stage == "mapped-proof":
        result = mapped_proof(args.candidate)
    elif args.stage == "timing":
        result = timing(args.candidate)
    else:
        result = qualification()
    print(json.dumps({"stage": args.stage, "candidate": args.candidate,
                      "status": result["status"],
                      "area": result.get("metrics", {}).get("cell_area_library_units"),
                      "delay_ns": result.get("critical_path_ns")}, sort_keys=True))
    if result["status"] not in ("pass", "complete", "measured",
                                "qualified_mixed_tier_three_candidate_inverse_sbox"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
