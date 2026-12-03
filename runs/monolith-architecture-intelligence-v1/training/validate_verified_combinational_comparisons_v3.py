#!/usr/bin/env python3
"""Independently audit the mixed-tier inverse AES cohort and leakage graph."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess

from build_verified_architecture_comparisons_v10 import save


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
DATASET = RUN / "dataset/verified-combinational-comparisons-v3"
PARENT = RUN / "dataset/verified-combinational-comparisons-v2"
PAIR = RUN / "source-expansion/secworks-opentitan-aes-inverse-v1"
OT_REPO = RUN / "source-expansion/opentitan-secworks-aes-sbox-pair-v1/upstream-opentitan"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rooted(relative: str) -> Path:
    path = (ROOT / relative).resolve()
    path.relative_to(ROOT)
    return path


def checked_ref(reference: dict, label: str, checks: list[dict]) -> Path:
    path = rooted(reference["path"])
    actual = sha(path)
    if actual != reference["sha256"]:
        raise ValueError(f"Artifact hash mismatch: {label}: {path}")
    checks.append({"check": label, "path": reference["path"],
                   "expected_sha256": reference["sha256"],
                   "actual_sha256": actual, "passed": True})
    return path


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def gf_mul(a: int, b: int) -> int:
    result = 0
    for _ in range(8):
        if b & 1:
            result ^= a
        a = ((a << 1) ^ (0x1B if a & 0x80 else 0)) & 255
        b >>= 1
    return result


def gf_pow(value: int, exponent: int) -> int:
    answer = 1
    while exponent:
        if exponent & 1:
            answer = gf_mul(answer, value)
        value = gf_mul(value, value)
        exponent >>= 1
    return answer


def independent_inverse_table() -> list[int]:
    forward = []
    for value in range(256):
        inv = gf_pow(value, 254) if value else 0
        transformed = inv ^ 0x63
        for shift in range(1, 5):
            transformed ^= ((inv << shift) | (inv >> (8 - shift))) & 255
        forward.append(transformed)
    if len(set(forward)) != 256 or (forward[0], forward[0x53], forward[0xFF]) != (
            0x63, 0xED, 0x16):
        raise ValueError("Independent finite-field AES known answers failed")
    inverse = [0] * 256
    for source, target in enumerate(forward):
        inverse[target] = source
    return inverse


def require_exact_proof(reference: dict, label: str, checks: list[dict]) -> dict:
    proof = load(checked_ref(reference, label, checks))
    script = checked_ref(proof["proof_script"], f"{label}:script", checks).read_text()
    log = checked_ref(proof["proof_log"], f"{label}:log", checks).read_text()
    if (proof["status"] != "pass" or proof["returncode"] != 0 or
            "miter -equiv -make_assert" not in script or
            "sat -prove-asserts -verify" not in script or "SUCCESS!" not in log):
        raise ValueError(f"Exact arbitrary-input SAT proof incomplete: {label}")
    return proof


def main() -> None:
    checks: list[dict] = []
    manifest = load(DATASET / "manifest.json")
    if (manifest["dataset_id"] != "verified-combinational-comparisons-v3" or
            sha(rooted(manifest["builder_path"])) != manifest["builder_sha256"]):
        raise ValueError("Wrong v3 dataset or builder hash")
    rows_path = rooted(manifest["records_path"])
    summary_path = rooted(manifest["summary_path"])
    if (sha(rows_path) != manifest["records_sha256"] or
            sha(summary_path) != manifest["summary_sha256"]):
        raise ValueError("Dataset records or summary changed")
    parent = load(checked_ref(manifest["parent_dataset"], "parent_manifest", checks))
    parent_audit = load(checked_ref(manifest["parent_audit"], "parent_audit", checks))
    sequential = load(checked_ref(manifest["sequential_dataset_boundary"],
                                  "sequential_dataset_boundary", checks))
    if (parent["dataset_id"] != "verified-combinational-comparisons-v2" or
            parent_audit["status"] != "passed" or parent_audit["checks_failed"] != 0 or
            sequential["dataset_id"] != "verified-architecture-comparisons-v16"):
        raise ValueError("Parent or sequential metric boundary changed")
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    parent_rows_path = checked_ref({"path": parent["records_path"],
                                    "sha256": parent["records_sha256"]},
                                   "parent_records", checks)
    old_rows = [json.loads(line) for line in parent_rows_path.read_text().splitlines()
                if line.strip()]
    if len(rows) != 3 or rows[:2] != old_rows or len(old_rows) != 2:
        raise ValueError("Frozen forward AES rows changed or inverse group missing")
    row = rows[2]
    qual = load(checked_ref(manifest["inverse_qualification"], "inverse_qualification", checks))
    if (qual["status"] != "qualified_mixed_tier_three_candidate_inverse_sbox" or
            row["provenance_tier"] != "mixed_A_original_32bit_and_B_authentic_component_adapter" or
            row["comparison_status"] != "qualified_same_spec_three_candidate_comparison" or
            row["functional_contract"] != qual["functional_contract"] or
            row["functional_contract"]["definition"]["id"] !=
            "aes-inverse-sbox-four-parallel-bytes-v1" or
            row["functional_contract"]["definition"]["id"] ==
            rows[0]["functional_contract"]["definition"]["id"] or
            row["metric_cohort"] != rows[0]["metric_cohort"] or
            row["technology"] != rows[0]["technology"] or
            row["timing_comparison_policy"] != rows[0]["timing_comparison_policy"] or
            row["source_family_identity"] != ["opentitan_aes", "secworks_aes"] or
            row["training_eligible"] or not row["label_eligible"] or
            row["performance_is_not_scalarized"] is not True):
        raise ValueError("Inverse functional contract, provenance, technology or eligibility mismatch")
    definition = row["functional_contract"]["definition"]
    expected_contract_sha = hashlib.sha256(
        json.dumps(definition, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if (row["functional_contract"]["sha256"] != expected_contract_sha or
            definition["input_width_bits"] != 32 or definition["output_width_bits"] != 32 or
            definition["sequential_state"] is not False):
        raise ValueError("Inverse functional contract hash or domain invalid")
    pins = load(checked_ref(qual["source_pins"], "source_pins", checks))
    sec_manifest = load(checked_ref(pins["secworks_manifest"], "secworks_manifest", checks))
    sec = next(item for item in sec_manifest["sources"] if item["family"] == "aes")
    if (sec["commit"] != pins["secworks_commit"] or sec["license_spdx"] != "BSD-2-Clause" or
            pins["secworks_original"]["sha256"] !=
            "2e64290bf10830008b6cb58427af39e2c6ae9dff5f4cfc282d3afba0cb8dbc35"):
        raise ValueError("Secworks original source provenance changed")
    checked_ref(pins["secworks_original"], "secworks_original", checks)
    checked_ref(pins["secworks_license"], "secworks_license", checks)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=OT_REPO,
                          capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=OT_REPO,
                            capture_output=True, text=True, check=True).stdout.strip()
    if (head != pins["opentitan_commit"] or status or
            head != "acab18c95641d226623d19aae7102238fdc04d9f"):
        raise ValueError("OpenTitan pinned checkout changed")
    ot_pins = load(checked_ref(pins["opentitan_forward_source_pins"],
                               "opentitan_forward_source_pins", checks))
    if ot_pins["commit"] != head or ot_pins["license_spdx"] != "Apache-2.0":
        raise ValueError("OpenTitan source license or commit changed")
    checked_ref(pins["opentitan_license"], "opentitan_license", checks)
    adapter = checked_ref(pins["research_adapter"], "inverse_adapter", checks).read_text()
    if adapter.count(".op_i(aes_pkg::CIPH_INV)") != 2 or adapter.count("lane < 4") != 2:
        raise ValueError("Research adapter no longer fixes four inverse lanes")
    oracle = checked_ref(qual["independent_oracle"], "inverse_oracle", checks)
    if oracle.read_text() != "".join(f"{value:02x}\n" for value in independent_inverse_table()):
        raise ValueError("Independent inverse GF oracle table mismatch")
    campaign = load(checked_ref(qual["source_proof_campaign"], "source_campaign", checks))
    if campaign["status"] != "pass" or set(campaign["results"].values()) != {"pass"} or \
       set(campaign["results"]) != {"secworks_rom", "opentitan_canright", "opentitan_lut"}:
        raise ValueError("Three-candidate source proof campaign incomplete")
    for name in ("secworks_rom", "opentitan_canright", "opentitan_lut"):
        q = qual["candidates"][name]
        candidate = next(item for item in row["candidates"]
                         if item["candidate_id"] == q["candidate_id"])
        if (candidate["source_family"] != q["source_family"] or
                candidate["source_commit"] != q["source_commit"] or
                candidate["provenance_tier"] != q["provenance_tier"] or
                candidate["license_spdx"] != q["license_spdx"] or
                candidate["original_module"] != q["original_module"] or
                candidate["research_adapter"] != q["adapter"] or
                candidate["rtl_source_hashes"] != q["rtl_source_hashes"] or
                candidate["source_manifest"] != qual["source_pins"] or
                candidate["functional_contract_sha256"] != expected_contract_sha):
            raise ValueError(f"Candidate source or tier provenance mismatch: {name}")
        checked_ref(candidate["original_module"], f"{name}:original_module", checks)
        if candidate["research_adapter"] is not None:
            checked_ref(candidate["research_adapter"], f"{name}:adapter", checks)
        for number, source in enumerate(candidate["rtl_source_hashes"]):
            checked_ref(source, f"{name}:rtl_{number}", checks)
        graph_path = checked_ref(candidate["graph_reference"], f"{name}:source_graph", checks)
        graph = load(graph_path)
        top = "aes_inv_sbox" if name == "secworks_rom" else \
              f"opentitan_aes_inv_{name.split('_')[-1]}32"
        if (candidate["architecture_fingerprint"] != sha(graph_path) or
                top not in graph["modules"] or
                not graph["modules"][top].get("cells") or
                (name != "secworks_rom" and
                 len(graph["modules"][top]["cells"]) != 4)):
            raise ValueError(f"Original RTL hardware graph invalid: {name}")
        source_proof = require_exact_proof(
            candidate["verification"]["source_to_independent_spec"]["receipt"],
            f"{name}:source_to_spec", checks)
        map_proof = require_exact_proof(
            candidate["verification"]["source_to_final_map"]["receipt"],
            f"{name}:source_to_map", checks)
        if (source_proof["source_files"] != candidate["rtl_source_hashes"] or
                map_proof["source_files"] != candidate["rtl_source_hashes"]):
            raise ValueError(f"Source proof used different RTL bytes: {name}")
        synthesis = load(checked_ref(q["synthesis"], f"{name}:synthesis", checks))
        map_path = checked_ref(q["mapped_netlist"], f"{name}:final_map", checks)
        metrics = synthesis["metrics"]
        if (synthesis["status"] != "complete" or synthesis["unmapped_cell_types"] or
                metrics["ff_count"] != 0 or metrics["latch_cell_count"] != 0 or
                sha(map_path) != synthesis["output_sha256"]["mapped.v"] or
                map_proof["mapped_netlist"] != q["mapped_netlist"] or
                candidate["performance"]["mapped_area_library_units"] !=
                metrics["cell_area_library_units"] or
                candidate["performance"]["mapped_cell_count"] != metrics["cell_count"]):
            raise ValueError(f"Final map or area mismatch: {name}")
        timing = load(checked_ref(candidate["timing"]["receipt"], f"{name}:timing", checks))
        tcl = checked_ref(timing["script"], f"{name}:timing_script", checks).read_text()
        checked_ref(timing["log"], f"{name}:timing_log", checks)
        checked_ref(timing["shared_harness"], f"{name}:shared_harness", checks)
        if (timing["status"] != "measured" or timing["netlist"] != q["mapped_netlist"] or
                timing["liberty"] != qual["technology"]["library"] or
                timing["constraints"] != qual["common_timing_constraints"] or
                any(value != 0 for value in timing["electrical_violations"].values()) or
                any(token not in tcl for token in (
                    "check_setup", "sta::max_slew_violation_count",
                    "sta::max_capacitance_violation_count", "sta::max_fanout_violation_count",
                    "report_check_types -max_slew -max_capacitance -max_fanout -violators")) or
                "set_false_path" in tcl or "disable_timing" in tcl or
                f"link_design -no_black_boxes {top}" not in tcl):
            raise ValueError(f"Strict electrical timing invalid: {name}")
        delay = candidate["performance"]["combinational_critical_path_ns"]
        if (not isinstance(delay, (int, float)) or not math.isfinite(delay) or delay <= 0 or
                delay != timing["critical_path_ns"] or candidate["timing"]["critical_path_ns"] != delay or
                candidate["performance"]["latency_cycles"] is not None or
                candidate["performance"]["sustained_operations_per_second"] is not None or
                candidate["performance"]["power_watts"] is not None or
                candidate["evaluation_runtime_seconds"] <= 0):
            raise ValueError(f"Invented or inconsistent performance label: {name}")
    by_id = {candidate["candidate_id"]: candidate for candidate in row["candidates"]}
    if len(by_id) != 3:
        raise ValueError("Duplicate candidate in inverse task")
    expected_area = min(by_id.values(), key=lambda item: item["performance"]["mapped_area_library_units"])["candidate_id"]
    expected_delay = min(by_id.values(), key=lambda item: item["performance"]["combinational_critical_path_ns"])["candidate_id"]
    expected_pareto = {
        a["candidate_id"] for a in by_id.values()
        if not any(
            b["performance"]["mapped_area_library_units"] <=
                a["performance"]["mapped_area_library_units"] and
            b["performance"]["combinational_critical_path_ns"] <=
                a["performance"]["combinational_critical_path_ns"] and
            (b["performance"]["mapped_area_library_units"] <
                a["performance"]["mapped_area_library_units"] or
             b["performance"]["combinational_critical_path_ns"] <
                a["performance"]["combinational_critical_path_ns"])
            for b in by_id.values())
    }
    if (row["objective_preferences"] != {
            "cell_area_library_units": expected_area, "critical_path_ns": expected_delay} or
            set(row["pareto_front_area_delay"]) != expected_pareto):
        raise ValueError("Inverse objective preference or Pareto labels incorrect")
    # Source-family overlap makes all three rows one leakage component.
    source_sets = [set(value["source_family_identity"]) for value in rows]
    reached = {0}
    frontier = [0]
    while frontier:
        current = frontier.pop()
        for index, families in enumerate(source_sets):
            if index not in reached and source_sets[current] & families:
                reached.add(index)
                frontier.append(index)
    summary = load(summary_path)
    if (reached != {0, 1, 2} or summary["record_count"] != 3 or
            summary["measured_candidate_configuration_count"] != 7 or
            summary["source_families"] != ["opentitan_aes", "secworks_aes"] or
            summary["functional_task_groups"] !=
            ["aes_forward_sbox32", "aes_inverse_sbox32"] or
            summary["family_task_leakage_component_count"] != 1 or
            summary["family_task_leakage_components"] != {
                "aes_sbox_joint_component": sorted(row["comparison_id"] for row in rows)} or
            summary["training_ready"] is not False):
        raise ValueError("Source-family leakage or summary counts inaccurate")
    audit = {
        "schema_version": "monolith-verified-combinational-comparison-audit-v3",
        "status": "passed", "comparison_count": 3, "candidate_count": 7,
        "functional_task_group_count": 2, "leakage_component_count": 1,
        "checks_passed": len(checks), "checks_failed": 0,
        "training_ready": False, "checks": checks,
        "claim_limit": "Seven measured candidate configurations across forward and inverse AES form only one source-family leakage component. Three inverse candidates have exact source/spec and source/map SAT plus zero-violation Nangate45 combinational area/delay. Original Secworks 32-bit RTL and research-adapted OpenTitan 8-bit components remain separate tiers. No clocked throughput, power, routed PPA, or learned-search claim.",
    }
    save(DATASET / "quality-audit.json", json.dumps(audit, sort_keys=True,
                                                   indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: audit[key] for key in ("status", "comparison_count",
                      "candidate_count", "functional_task_group_count",
                      "leakage_component_count", "checks_passed",
                      "training_ready")}, sort_keys=True))


if __name__ == "__main__":
    main()
