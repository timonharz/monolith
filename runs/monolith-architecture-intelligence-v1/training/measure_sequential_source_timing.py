"""Add sequential OpenSTA measurements for pinned Real-1 source baselines.

This is an additive timing-only campaign. It consumes the exact mapped
netlists already recorded by the immutable source-baseline campaign and does
not modify those historical measurement rows. Only one directly driven
rising-edge clock is admitted. Reset inputs are case-analyzed only when the
upstream RTL uses an asynchronous reset; synchronous resets remain timed data
inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TRACK / "phase2-source-verification-2026-11-22"))

from monolith.architecture_timing import run_sequential_timing  # noqa: E402
from monolith.nangate45_capacitance_repair import parse_cells, repair_netlist  # noqa: E402
from monolith.real_timing import default_liberty  # noqa: E402
from monolith.real_eda import discover_toolchain  # noqa: E402
from verify_nangate_timing_baselines import liberty_groups  # noqa: E402

SOURCE_MANIFEST = ROOT / "runs/monolith-real-1/sources/manifest.json"
BASELINE_ROOT = TRACK / "measurements/source-baselines"
RECORDS = BASELINE_ROOT / "records.jsonl"
DEFAULT_OUTPUT = TRACK / "measurements/source-sequential-timing"

# Reset polarity and asynchronous behavior are checked against the frozen RTL
# event controls before STA. These mappings are intentionally explicit.
ASYNC_RESET_PROFILES = {
    "aes__aes": ("reset_n", 1),
    "aes__aes_core": ("reset_n", 1),
    "aes__aes_decipher_block": ("reset_n", 1),
    "aes__aes_encipher_block": ("reset_n", 1),
    "aes__aes_key_mem": ("reset_n", 1),
    "ibex__ibex_compressed_decoder": ("rst_ni", 1),
    "ibex__ibex_counter": ("rst_ni", 1),
    "ibex__ibex_fetch_fifo": ("rst_ni", 1),
    "ibex__ibex_load_store_unit": ("rst_ni", 1),
    "ibex__ibex_multdiv_fast": ("rst_ni", 1),
    "ibex__ibex_multdiv_slow": ("rst_ni", 1),
    "ibex__ibex_register_file_ff": ("rst_ni", 1),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != payload:
            raise FileExistsError(f"Refusing to overwrite a different receipt: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(payload)
    temporary.replace(path)


def load_rows() -> dict[str, dict]:
    rows = [json.loads(line) for line in RECORDS.read_text().splitlines() if line.strip()]
    result = {row["source"]["design_id"]: row for row in rows}
    if len(result) != 41 or any(row.get("status") != "complete" for row in rows):
        raise ValueError("Expected all 41 complete, frozen Real-1 source baseline records")
    return result


def _rtl_contains_async_reset(row: dict, clock: str, reset: str) -> bool:
    clocked_edge = rf"posedge\s+{re.escape(clock)}"
    reset_edge = rf"(?:posedge|negedge)\s+{re.escape(reset)}"
    for source in row["source"]["source_files"]:
        path = ROOT / source["path"]
        if sha256(path) != source["sha256"]:
            raise ValueError(f"Pinned source file changed: {path}")
        text = re.sub(r"/\*.*?\*/|//[^\n]*", " ", path.read_text(errors="replace"), flags=re.S)
        for event in re.finditer(r"always(?:_ff)?\s*@\s*\(([^)]*)\)", text):
            sensitivity = event.group(1)
            if re.search(clocked_edge, sensitivity) and re.search(reset_edge, sensitivity):
                return True
    return False


def infer_profile(design_id: str, row: dict, synthesis: dict) -> dict:
    top = row["source"]["top_module"]
    mapped_json = Path(synthesis["mapped_json"])
    netlist = json.loads(mapped_json.read_text())
    module = netlist.get("modules", {}).get(top)
    if module is None:
        raise ValueError(f"Measured mapped JSON has no top module {top!r}")
    input_ports = [name for name, port in module.get("ports", {}).items()
                   if port.get("direction") == "input"]
    clock_ports = [name for name in input_ports
                   if name.lower() in {"clk", "clock", "clk_i", "i_clk", "wb_clk_i"}]
    if len(clock_ports) != 1:
        raise ValueError(f"Expected exactly one known direct clock port, got {clock_ports}")
    clock = clock_ports[0]
    reset_profile = ASYNC_RESET_PROFILES.get(design_id)
    if reset_profile:
        reset, inactive = reset_profile
        if reset not in input_ports or not _rtl_contains_async_reset(row, clock, reset):
            raise ValueError(f"Explicit asynchronous reset profile failed source-port/event check: {reset}")
    else:
        reset, inactive = None, None
        # A design outside the explicit async-reset map may not silently hide
        # an asynchronous reset in its mapped state. Fail closed if the RTL
        # event controls expose an unrecorded reset.
        for candidate in ("rst", "rst_n", "rst_ni", "reset", "reset_n", "resetn", "i_rst", "wb_rst_i"):
            if candidate in input_ports and _rtl_contains_async_reset(row, clock, candidate):
                raise ValueError(f"Unlisted asynchronous reset requires an explicit polarity profile: {candidate}")
    return {"clock_port": clock, "reset_port": reset,
            "reset_inactive_value": inactive,
            "clock_selection": "unique direct top input among clk/clock/clk_i/i_clk/wb_clk_i",
            "reset_selection": ("explicit async reset port and inactive polarity; source event control rechecked"
                                if reset else "no async reset case analysis; synchronous resets remain timed inputs")}


def prove_postmap_equivalence(original: Path, repaired: Path, liberty: Path,
                              top: str, output: Path, timeout: int = 900) -> dict:
    """Prove the post-map buffer insertion preserves all observable behavior.

    Liberty sequential models are imported by Yosys. `async2sync` makes its
    SAT engine handle library asynchronous FF cells while applying the same
    reset inputs on both sides. The proof is two-state and two cycles, with
    zero-initialized internal state; it is not a source RTL or ISA proof.
    """
    for path in (original, repaired, liberty):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite equivalence run: {output}")
    output.mkdir(parents=True, exist_ok=False)
    from monolith.nangate45_netlist_equivalence import yosys_quote
    renamed = []
    for body, name in zip((original.read_text(), repaired.read_text()),
                          ("monolith_gold", "monolith_gate")):
        pattern = re.compile(r"(?m)^(\s*module\s+)" + re.escape(top) + r"(?=\s*[\(#])")
        changed, count = pattern.subn(r"\g<1>" + name, body, count=1)
        if count != 1:
            raise ValueError(f"Could not rename top module {top!r}")
        renamed.append(changed)
    gold, gate = output / "gold.v", output / "gate.v"
    gold.write_text(renamed[0])
    gate.write_text(renamed[1])
    script = output / "equivalence.ys"
    script.write_text(
        f"read_liberty -ignore_miss_func {yosys_quote(liberty.resolve())}\n"
        f"read_verilog {yosys_quote(gold)} {yosys_quote(gate)}\n"
        "miter -equiv -make_assert monolith_gold monolith_gate monolith_equiv\n"
        "hierarchy -check -top monolith_equiv\n"
        "flatten\nproc\nopt\nasync2sync\nopt\n"
        "sat -seq 2 -prove-asserts -set-init-zero -verify\nstat\n"
    )
    tool = discover_toolchain()["tools"]["yosys"]
    log = output / "yosys.log"
    try:
        run = subprocess.run([tool, "-ql", str(log), str(script)], capture_output=True,
                             text=True, timeout=timeout)
        rc, stdout, stderr = run.returncode, run.stdout, run.stderr
    except subprocess.TimeoutExpired as exc:
        rc = None
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    (output / "stdout.log").write_text(stdout)
    (output / "stderr.log").write_text(stderr)
    status = "pass" if rc == 0 else "timeout" if rc is None else "fail"
    receipt = {
        "protocol": "monolith-nangate45-sequential-postmap-equivalence-async2sync-v1",
        "status": status,
        "original_netlist": str(original.resolve()),
        "original_sha256": sha256(original),
        "repaired_netlist": str(repaired.resolve()),
        "repaired_sha256": sha256(repaired),
        "liberty": str(liberty.resolve()),
        "liberty_sha256": sha256(liberty),
        "top": top,
        "yosys_script": str(script.resolve()),
        "yosys_script_sha256": sha256(script),
        "yosys_log": str(log.resolve()),
        "yosys_log_sha256": sha256(log) if log.exists() else None,
        "yosys_return_code": rc,
        "method": "Liberty sequential cell models; miter all top outputs; async2sync; two-cycle SAT with zero initial state.",
        "scope": "Source mapped netlist to post-map BUF_X1 fanout-repaired mapped netlist; not source RTL correctness or ISA behavior.",
    }
    write_json(output / "result.json", receipt)
    return receipt


def prove_postmap_structural_equivalence(original: Path, repaired: Path, liberty: Path,
                                         repair_receipt_path: Path, top: str,
                                         output: Path) -> dict:
    """Prove the cap repair is identity-buffer insertion by structural audit.

    This is a complete proof for the narrowly defined BUF_X1 transformation:
    every original cell and port is retained, only receipt-listed loads are
    moved to newly inserted identity buffers, and the Nangate45 Liberty model
    says BUF_X1.Z = BUF_X1.A. No sequential storage or Boolean function changes.
    """
    for path in (original, repaired, liberty, repair_receipt_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite structural proof: {output}")
    output.mkdir(parents=True, exist_ok=False)
    receipt = json.loads(repair_receipt_path.read_text())
    if receipt.get("input_netlist_sha256") != sha256(original):
        raise ValueError("Repair receipt input netlist hash does not match")
    if receipt.get("output_netlist_sha256") != sha256(repaired):
        raise ValueError("Repair receipt output netlist hash does not match")
    if receipt.get("timing_constraints_modified") is not False:
        raise ValueError("Repair receipt does not preserve the timing constraints")

    liberty_text = liberty.read_text(errors="replace")
    buffer_body = next((body for name, body in liberty_groups(liberty_text, "cell")
                        if name == "BUF_X1"), None)
    if buffer_body is None or re.search(r"\b(?:ff|latch)\s*\(", buffer_body, re.I):
        raise ValueError("BUF_X1 is missing or unexpectedly sequential in the pinned Liberty")
    pin_rows = {}
    for pin, body in liberty_groups(buffer_body, "pin"):
        direction = re.search(r"\bdirection\s*:\s*(input|output)\s*;", body)
        function = re.search(r'\bfunction\s*:\s*"([^\"]+)"\s*;', body)
        pin_rows[pin] = {"direction": direction.group(1) if direction else None,
                         "function": function.group(1) if function else None}
    if pin_rows.get("A", {}).get("direction") != "input" or pin_rows.get("Z", {}).get("direction") != "output" or pin_rows.get("Z", {}).get("function") != "A":
        raise ValueError(f"Unexpected BUF_X1 Liberty function/pins: {pin_rows}")

    old_text, new_text = original.read_text(), repaired.read_text()
    old_cells, new_cells = parse_cells(old_text), parse_cells(new_text)
    old_by_name = {cell["instance"]: cell for cell in old_cells}
    new_by_name = {cell["instance"]: cell for cell in new_cells}
    if len(old_by_name) != len(old_cells) or len(new_by_name) != len(new_cells):
        raise ValueError("Duplicate mapped cell instance names")
    added_names = set(new_by_name) - set(old_by_name)
    removed_names = set(old_by_name) - set(new_by_name)
    buffer_items = receipt.get("buffer_instances", [])
    expected_added = {item["buffer_instance"] for item in buffer_items}
    if removed_names or added_names != expected_added or len(buffer_items) != receipt.get("buffer_count"):
        raise ValueError("Mapped cell inventory differs from the exact buffer repair receipt")

    allowed_loads: dict[tuple[str, str], str] = {}
    for item in buffer_items:
        instance, output_net = item["buffer_instance"], item["output_net"]
        buffer = new_by_name.get(instance)
        if (buffer is None or buffer["cell"] != "BUF_X1"
                or buffer["ports"] != {"A": item["input_net"], "Z": output_net}):
            raise ValueError(f"Inserted cell does not match BUF_X1 receipt: {instance}")
        if item.get("load_count") != len(item.get("loads", [])):
            raise ValueError(f"Load count mismatch in repair receipt for {instance}")
        driver = old_by_name.get(item.get("source_driver"))
        if driver is None or driver["ports"].get(item.get("source_pin")) != item["input_net"]:
            raise ValueError(f"Buffer source is not driven by the recorded original output: {instance}")
        for load in item["loads"]:
            key = (load["instance"], load["pin"])
            if key in allowed_loads:
                raise ValueError(f"A mapped load was assigned to multiple buffers: {key}")
            allowed_loads[key] = output_net
            before, after = old_by_name.get(key[0]), new_by_name.get(key[0])
            if (before is None or after is None
                    or before["ports"].get(key[1]) != item["input_net"]
                    or after["ports"].get(key[1]) != output_net):
                raise ValueError(f"Receipt does not match the exact fanout rewire for {key}")

    for instance, before in old_by_name.items():
        after = new_by_name[instance]
        if before["cell"] != after["cell"] or before["ports"].keys() != after["ports"].keys():
            raise ValueError(f"Original cell type/pins changed: {instance}")
        for pin, old_net in before["ports"].items():
            new_net = after["ports"][pin]
            expected_net = allowed_loads.get((instance, pin), old_net)
            if new_net != expected_net:
                raise ValueError(f"Unexpected net change at {instance}/{pin}: {old_net} -> {new_net}")
    actual_changes = {(instance, pin) for instance, before in old_by_name.items()
                      for pin, net in before["ports"].items()
                      if new_by_name[instance]["ports"][pin] != net}
    if actual_changes != set(allowed_loads):
        raise ValueError("Actual reconnected loads differ from the receipt")

    def noncell_structure(text: str, cells: list[dict]) -> str:
        for cell in sorted(cells, key=lambda item: item["match"].start(), reverse=True):
            match = cell["match"]
            text = text[:match.start()] + text[match.end():]
        text = re.sub(r"(?m)^\s*wire\s+_MONOLITH_CAPBUF_NET_[0-9]+_;[ \t]*\n", "", text)
        return "\n".join(line.strip() for line in text.splitlines() if line.strip())

    if noncell_structure(old_text, old_cells) != noncell_structure(new_text, new_cells):
        raise ValueError("Non-cell Verilog structure changed during buffer insertion")

    result = {
        "protocol": "monolith-nangate45-cap-repair-structural-equivalence-v1",
        "status": "pass",
        "top": top,
        "original_netlist": str(original.resolve()),
        "original_sha256": sha256(original),
        "repaired_netlist": str(repaired.resolve()),
        "repaired_sha256": sha256(repaired),
        "repair_receipt": str(repair_receipt_path.resolve()),
        "repair_receipt_sha256": sha256(repair_receipt_path),
        "liberty": str(liberty.resolve()),
        "liberty_sha256": sha256(liberty),
        "buffer_count": len(buffer_items),
        "rewired_load_count": len(allowed_loads),
        "proof_method": "Complete structural identity-buffer proof: unchanged cell inventory and types, every source pin preserved except receipt-listed fanout loads, BUF_X1 A-to-Z identity from pinned Liberty, no non-cell Verilog changes.",
        "scope": "All input sequences and internal states of the mapped netlist, for this exact fanout-repair transformation. It does not prove source RTL to mapped netlist behavior or external specification correctness.",
    }
    write_json(output / "result.json", result)
    return result


def run(*, output_dir: Path, design_ids: list[str], timeout: float = 180.0,
        clock_period_ns: float = 100.0, resume: bool = True,
        repair_electrical_violations: bool = False,
        max_repair_passes: int = 4,
        repair_equivalence_mode: str = "sat") -> dict:
    rows = load_rows()
    if not design_ids or len(set(design_ids)) != len(design_ids):
        raise ValueError("Select distinct design IDs")
    unknown = set(design_ids) - rows.keys()
    if unknown:
        raise ValueError(f"Unknown source measurement design IDs: {sorted(unknown)}")
    if not isinstance(max_repair_passes, int) or max_repair_passes < 1:
        raise ValueError("max_repair_passes must be a positive integer")
    if repair_equivalence_mode not in {"sat", "structural"}:
        raise ValueError("repair_equivalence_mode must be 'sat' or 'structural'")
    manifest_hash = sha256(SOURCE_MANIFEST)
    records_hash = sha256(RECORDS)
    library = default_liberty()
    if library is None:
        raise RuntimeError("Pinned Nangate45 Liberty is not installed")
    library_hash = sha256(library)
    specification = {
        "protocol": "monolith-v1-real1-sequential-source-timing-v1",
        "source_manifest": str(SOURCE_MANIFEST.relative_to(ROOT)),
        "source_manifest_sha256": manifest_hash,
        "source_measurement_records": str(RECORDS.relative_to(ROOT)),
        "source_measurement_records_sha256": records_hash,
        "historical_records_modified": False,
        "design_ids": design_ids,
        "library": str(library.relative_to(ROOT)),
        "library_sha256": library_hash,
        "timing_protocol": "monolith-v0.3-sequential-sta-v3",
        "clock_period_ns": clock_period_ns,
        "input_delay_ns": 0.2,
        "input_min_delay_ns": 0.05,
        "output_delay_ns": 0.2,
        "output_min_delay_ns": 0.0,
        "input_slew_ns": 0.05,
        "clock_slew_ns": 0.05,
        "output_load_ff": 5.0,
        "setup_uncertainty_ns": 0.1,
        "hold_uncertainty_ns": 0.02,
        "wire_load_model": "5K_hvratio_1_1",
        "physical_parasitics": False,
        "timeouts_seconds_per_design": timeout,
        "postmap_electrical_repair": repair_electrical_violations,
        "max_repair_passes": max_repair_passes if repair_electrical_violations else 0,
        "repair_equivalence_mode": repair_equivalence_mode if repair_electrical_violations else None,
        "repair_policy": ("Iteratively insert BUF_X1 branches only at OpenSTA max-cap violations; after each pass, prove original-to-current mapped sequential output equivalence, then re-run unchanged SDC/STA checks; stop at a clean timing result or when no max-cap rows remain."
                          if repair_electrical_violations else "No repair; report original mapped-netlist timing status."),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    campaign = output_dir / "campaign.json"
    payload = json.dumps(specification, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if campaign.exists():
        if not resume or campaign.read_text() != payload:
            raise ValueError(f"Campaign identity changed at {campaign}")
    else:
        campaign.write_text(payload)

    records = []
    for index, design_id in enumerate(design_ids, 1):
        row = rows[design_id]
        if not row.get("mapped_state_cell_types"):
            raise ValueError(f"Source baseline is not sequential: {design_id}")
        synthesis_path = ROOT / row["synthesis_receipt"]
        if sha256(synthesis_path) != row["synthesis_receipt_sha256"]:
            raise ValueError(f"Synthesis receipt hash changed: {design_id}")
        synthesis = json.loads(synthesis_path.read_text())
        mapped = Path(synthesis["mapped_verilog"])
        if sha256(mapped) != synthesis.get("output_sha256", {}).get("mapped.v"):
            raise ValueError(f"Mapped netlist hash changed: {design_id}")
        profile = infer_profile(design_id, row, synthesis)
        run_dir = output_dir / "timing-original" / design_id
        result_path = run_dir / "result.json"
        if result_path.exists():
            result = json.loads(result_path.read_text())
        else:
            started = time.monotonic()
            try:
                result = run_sequential_timing(
                    mapped, row["source"]["top_module"], library, run_dir,
                    clock_port=profile["clock_port"], reset_port=profile["reset_port"],
                    reset_inactive_value=profile["reset_inactive_value"] or 0,
                    clock_period_ns=clock_period_ns, input_delay_ns=0.2,
                    input_min_delay_ns=0.05, output_delay_ns=0.2,
                    output_min_delay_ns=0.0, input_slew_ns=0.05,
                    clock_slew_ns=0.05, output_load_ff=5.0,
                    setup_uncertainty_ns=0.1, hold_uncertainty_ns=0.02,
                    wire_load_model="5K_hvratio_1_1", timeout=timeout, resume=resume)
            except Exception as exc:
                result = {"status": "failed", "measurement_status": "tool_or_profile_error",
                          "error": f"{type(exc).__name__}: {exc}",
                          "elapsed_seconds": time.monotonic() - started,
                          "metrics": {"operating_period_ns": None, "estimated_min_period_ns": None,
                                      "estimated_frequency_hz": None}}
                write_json(result_path, result)
        repair_record = None
        final_result = result
        if (repair_electrical_violations and result.get("status") == "complete"
                and result.get("measurement_status") == "design_rule_violations"):
            passes = []
            current_netlist = mapped
            current_result = result
            try:
                for pass_index in range(1, max_repair_passes + 1):
                    pass_dir = output_dir / "repair" / design_id / f"pass-{pass_index:02d}"
                    repaired_mapped = pass_dir / "mapped-buffered.v"
                    source_log = Path(current_result["reference"]["log_path"])
                    try:
                        repair_receipt = repair_netlist(current_netlist, source_log, repaired_mapped,
                                                        max_loads_per_buffer=3)
                    except ValueError as exc:
                        # A completed electrical check with no max-cap rows means
                        # the remaining violation is outside this narrowly
                        # scoped fanout repair (for example max transition).
                        if "No OpenSTA max-capacitance violation rows" in str(exc):
                            passes.append({"pass": pass_index, "status": "stopped_no_max_cap_rows",
                                           "remaining_status": current_result.get("measurement_status")})
                            break
                        raise
                    if repair_equivalence_mode == "sat":
                        equivalence = prove_postmap_equivalence(
                            mapped, repaired_mapped, library, row["source"]["top_module"],
                            pass_dir / "equivalence")
                    else:
                        equivalence = prove_postmap_structural_equivalence(
                            current_netlist, repaired_mapped, library,
                            repaired_mapped.with_suffix(repaired_mapped.suffix + ".repair.json"),
                            row["source"]["top_module"], pass_dir / "equivalence-structural")
                    recheck = None
                    if equivalence["status"] == "pass":
                        recheck = run_sequential_timing(
                            repaired_mapped, row["source"]["top_module"], library,
                            output_dir / f"timing-repaired-pass-{pass_index:02d}" / design_id,
                            clock_port=profile["clock_port"], reset_port=profile["reset_port"],
                            reset_inactive_value=profile["reset_inactive_value"] or 0,
                            clock_period_ns=clock_period_ns, input_delay_ns=0.2,
                            input_min_delay_ns=0.05, output_delay_ns=0.2,
                            output_min_delay_ns=0.0, input_slew_ns=0.05,
                            clock_slew_ns=0.05, output_load_ff=5.0,
                            setup_uncertainty_ns=0.1, hold_uncertainty_ns=0.02,
                            wire_load_model="5K_hvratio_1_1", timeout=timeout, resume=resume)
                    pass_record = {
                        "pass": pass_index,
                        "repair": str(repaired_mapped.with_suffix(repaired_mapped.suffix + ".repair.json").relative_to(ROOT)),
                        "repair_sha256": sha256(repaired_mapped.with_suffix(repaired_mapped.suffix + ".repair.json")),
                        "input_netlist": str(current_netlist.relative_to(ROOT)),
                        "input_netlist_sha256": sha256(current_netlist),
                        "buffered_netlist": str(repaired_mapped.relative_to(ROOT)),
                        "buffered_netlist_sha256": sha256(repaired_mapped),
                        "buffer_count": repair_receipt["buffer_count"],
                        "equivalence": equivalence,
                        "recheck_timing_receipt": (str(Path(recheck["run_dir"]).resolve() / "result.json")
                                                    if recheck else None),
                        "recheck_timing_status": (recheck.get("measurement_status") if recheck else None),
                    }
                    passes.append(pass_record)
                    if not recheck or equivalence["status"] != "pass":
                        break
                    current_netlist, current_result = repaired_mapped, recheck
                    final_result = recheck
                    if recheck.get("measurement_status") != "design_rule_violations":
                        break
                repair_record = {
                    "passes": passes,
                    "passes_attempted": sum("buffer_count" in item for item in passes),
                    "buffer_count_total": sum(item.get("buffer_count", 0) for item in passes),
                    "final_netlist": str(current_netlist.relative_to(ROOT)),
                    "final_netlist_sha256": sha256(current_netlist),
                    "final_timing_status": final_result.get("measurement_status"),
                    "max_repair_passes": max_repair_passes,
                    "equivalence_mode": repair_equivalence_mode,
                    "timing_constraints_modified": False,
                    "claim": "Only valid if every applied pass proves original-to-final mapped sequential output equivalence and unchanged-constraint OpenSTA recheck passes.",
                }
            except Exception as exc:
                repair_record = {"status": "repair_or_proof_failed",
                                 "error": f"{type(exc).__name__}: {exc}",
                                 "claim": "No repaired timing result admitted."}
        if final_result.get("status") != "complete":
            measurement_status = "failed"
        else:
            measurement_status = final_result.get("measurement_status", "failed")
        record = {
            "measurement_id": "source-sequential-timing:" + design_id,
            "design_id": design_id,
            "source_measurement_id": row["measurement_id"],
            "source_family": row["source"]["source_family"],
            "split_group": row["source"]["split_group"],
            "source_manifest_sha256": manifest_hash,
            "source_file_hashes": row["source"]["source_files"],
            "synthesis_receipt": str(synthesis_path.relative_to(ROOT)),
            "synthesis_receipt_sha256": sha256(synthesis_path),
            "mapped_verilog": str(mapped.relative_to(ROOT)),
            "mapped_verilog_sha256": sha256(mapped),
            "library": str(library.relative_to(ROOT)),
            "library_sha256": library_hash,
            "profile": profile,
            "original_timing_receipt": str(result_path.relative_to(ROOT)),
            "original_timing_receipt_sha256": sha256(result_path),
            "timing_receipt": (str(Path(final_result["run_dir"]).resolve() / "result.json")
                               if final_result.get("run_dir") else str(result_path.relative_to(ROOT))),
            "timing_receipt_sha256": (sha256(Path(final_result["run_dir"]).resolve() / "result.json")
                                      if final_result.get("run_dir") and (Path(final_result["run_dir"]).resolve() / "result.json").is_file()
                                      else sha256(result_path)),
            "timing_status": measurement_status,
            "timing_metrics": final_result.get("metrics", {}),
            "timing_constraints": final_result.get("constraints", specification),
            "original_timing_status": result.get("measurement_status", result.get("status")),
            "postmap_repair": repair_record,
            "verification_linkage": "Exact measured source build and mapped-netlist hashes are linked; this timing-only campaign does not add functional verification.",
            "training_eligible": False,
            "training_exclusion_reason": "Additive source-baseline timing measurement; no verified architecture alternative or matched ranking pair is represented.",
        }
        records.append(record)
        write_json(output_dir / "records" / f"{design_id}.json", record)
        print(f"[{index}/{len(design_ids)}] {design_id}: {measurement_status}", flush=True)

    counts = {}
    for record in records:
        counts[record["timing_status"]] = counts.get(record["timing_status"], 0) + 1
    summary = {
        "schema_version": "monolith-v1-real1-sequential-source-timing-summary-v1",
        "status": "complete" if len(records) == len(design_ids) else "incomplete",
        "campaign": str(campaign.relative_to(ROOT)),
        "campaign_sha256": sha256(campaign),
        "records": [str((output_dir / "records" / f"{row['design_id']}.json").relative_to(ROOT)) for row in records],
        "design_count": len(records),
        "status_counts": counts,
        "measured_operating_periods": sum(row["timing_status"] == "measured" for row in records),
        "source_manifest_sha256": manifest_hash,
        "source_baseline_records_sha256": records_hash,
        "library_sha256": library_hash,
        "postmap_electrical_repair_requested": repair_electrical_violations,
        "historical_source_baseline_records_modified": False,
        "training_eligible": False,
        "interpretation": "Pre-layout single-clock estimates on exact mapped source-baseline netlists; not route, silicon, power, functional verification, or architecture alternatives.",
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "attempt-sequential-v1")
    parser.add_argument("--design-ids", nargs="+", required=True)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--clock-period-ns", type=float, default=100.0)
    parser.add_argument("--repair-electrical-violations", action="store_true")
    parser.add_argument("--max-repair-passes", type=int, default=4)
    parser.add_argument("--repair-equivalence-mode", choices=("sat", "structural"), default="sat")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    result = run(output_dir=args.output_dir.resolve(), design_ids=args.design_ids,
                 timeout=args.timeout, clock_period_ns=args.clock_period_ns,
                 resume=not args.no_resume,
                 repair_electrical_violations=args.repair_electrical_violations,
                 max_repair_passes=args.max_repair_passes,
                 repair_equivalence_mode=args.repair_equivalence_mode)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
