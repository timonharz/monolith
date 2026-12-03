#!/usr/bin/env python3
"""Audit the additive FIFO parameter correction without changing hardware labels."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-architecture-comparisons-v11"
DATASET = RUN / "dataset/verified-architecture-comparisons-v12"
PAIRS = {
    "pulp_common_cells__generic_vs_fifo_v3__32x8": {
        "root": RUN / "source-expansion/pulp-fifo-pair-v1",
        "candidates": {
            "pulp_common_cells__fifo_generic_32x8": (
                "generic", "generic_fifo", {"DATA_WIDTH": 32, "DATA_DEPTH": 8},
                "generic_wrapper.sv", ".DATA_WIDTH(32), .DATA_DEPTH(8)"),
            "pulp_common_cells__fifo_v3_32x8": (
                "v3", "fifo_v3", {"FALL_THROUGH": False, "DATA_WIDTH": 32, "DEPTH": 8},
                "v3_wrapper.sv", ".FALL_THROUGH(1'b0), .DATA_WIDTH(32), .DEPTH(8)"),
        },
    },
    "zprize__pulp__fifo_32x1": {
        "root": RUN / "source-expansion/zprize-pulp-fifo-d1-v1",
        "candidates": {
            "zprize_fpga_ntt__fifo_32x1": (
                "zprize", "fifo", {"DATA_t": "logic [31:0]", "DEPTH": 1,
                                    "RESET": True, "SYNC_RESET": False},
                "zprize_wrapper.sv", ".DATA_t(logic [31:0]), .DEPTH(1), .RESET(1'b1), .SYNC_RESET(1'b0)"),
            "pulp_common_cells_in_cva6__fifo_32x1": (
                "pulp", "fifo_v3", {"FALL_THROUGH": False, "DATA_WIDTH": 32, "DEPTH": 1},
                "pulp_wrapper.sv", ".FALL_THROUGH(1'b0), .DATA_WIDTH(32), .DEPTH(1)"),
        },
    },
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref_ok(reference: dict) -> bool:
    path = ROOT / reference["path"]
    return path.is_file() and sha(path) == reference["sha256"]


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    checks: list[dict] = []

    def require(name: str, condition: bool) -> None:
        checks.append({"check": name, "passed": bool(condition)})
        if not condition:
            raise ValueError(f"v12 correction audit failed: {name}")

    before = rows(PARENT / "comparisons.jsonl")
    after = rows(DATASET / "comparisons.jsonl")
    require("one-for-one parent rows", len(before) == len(after) == 6 and
            [r["comparison_id"] for r in before] == [r["comparison_id"] for r in after])
    require("historical quarantine unchanged", (PARENT / "quarantined-comparisons.jsonl").read_bytes() ==
            (DATASET / "quarantined-comparisons.jsonl").read_bytes())
    for old, new in zip(before, after):
        pair_id = old["comparison_id"]
        if pair_id not in PAIRS:
            require(f"unchanged comparison {pair_id}", old == new)
            continue
        pair = PAIRS[pair_id]
        old_qual_path = pair["root"] / "qualification-v1/result.json"
        new_qual_path = pair["root"] / "qualification-v2/result.json"
        old_qual = json.loads(old_qual_path.read_text())
        new_qual = json.loads(new_qual_path.read_text())
        require(f"v2 supersedes exact v1 receipt {pair_id}",
                new_qual["supersedes"] == {"path": old_qual_path.relative_to(ROOT).as_posix(),
                                            "sha256": sha(old_qual_path)} and
                new_qual["protocol"] == old_qual["protocol"] + "-exact-parameters-v2")
        restored_qual = copy.deepcopy(new_qual)
        del restored_qual["supersedes"]
        del restored_qual["provenance_correction"]
        restored_qual["protocol"] = old_qual["protocol"]
        del restored_qual["reproduction_command"]
        for name in old_qual["candidates"]:
            restored_qual["candidates"][name]["source_manifest"] = old_qual["candidates"][name]["source_manifest"]
        require(f"v2 qualification changes provenance only {pair_id}", restored_qual == old_qual)

        restored_row = copy.deepcopy(new)
        require(f"v2 qualifier reference {pair_id}", ref_ok(restored_row.pop("qualification_parameter_correction")))
        if pair_id == "zprize__pulp__fifo_32x1":
            require("transaction-level proof points to corrected receipt",
                    restored_row["pair_formal_equivalence"]["receipt"] ==
                    {"path": new_qual_path.relative_to(ROOT).as_posix(), "sha256": sha(new_qual_path)})
            restored_row["pair_formal_equivalence"]["receipt"] = old["pair_formal_equivalence"]["receipt"]
        for candidate in restored_row["candidates"]:
            candidate_id = candidate["candidate_id"]
            name, module, expected, wrapper, overrides = pair["candidates"][candidate_id]
            old_candidate = next(c for c in old["candidates"] if c["candidate_id"] == candidate_id)
            new_manifest_ref = candidate["source_manifest"]
            old_manifest_ref = old_candidate["source_manifest"]
            require(f"manifest and qualification hashes {candidate_id}",
                    ref_ok(new_manifest_ref) and ref_ok(old_manifest_ref) and ref_ok(candidate["outcome_artifact"]) and
                    candidate["outcome_artifact"] ==
                    {"path": new_qual_path.relative_to(ROOT).as_posix(), "sha256": sha(new_qual_path)} and
                    candidate["source_manifest_correction"] == new_qual["supersedes"] and
                    new_qual["candidates"][name]["source_manifest"] == new_manifest_ref)
            manifest = json.loads((ROOT / new_manifest_ref["path"]).read_text())
            original_manifest = json.loads((ROOT / old_manifest_ref["path"]).read_text())
            require(f"exact explicit override values {candidate_id}", manifest["configuration"]["parameters"] == expected and
                    manifest["source_manifest_correction"] == old_manifest_ref and
                    all(ref_ok(item) for item in manifest["files"]))
            restored_manifest = copy.deepcopy(manifest)
            del restored_manifest["source_manifest_correction"]
            del restored_manifest["configuration"]["contract_settings"]
            restored_manifest["configuration"]["parameters"] = original_manifest["configuration"]["parameters"]
            require(f"manifest changes only parameter metadata {candidate_id}", restored_manifest == original_manifest)
            source = (ROOT / manifest["files"][0]["path"]).read_text()
            module_match = re.search(r"\bmodule\s+" + re.escape(module) + r"\s*#\s*\(", source)
            parameter_header = source[module_match.end():module_match.end() + 700] if module_match else ""
            declared = all(re.search(r"\bparameter\s+(?:\w+\s+)*" + re.escape(key) + r"\s*=", parameter_header)
                           for key in expected)
            wrapper_text = (pair["root"] / wrapper).read_text()
            require(f"parameters declared and instantiated in authentic RTL {candidate_id}",
                    declared and overrides in wrapper_text and
                    module + " #(" in wrapper_text)
            candidate["source_manifest"] = old_manifest_ref
            candidate["outcome_artifact"] = old_candidate["outcome_artifact"]
            del candidate["source_manifest_correction"]
        require(f"all original graph/proof/PPA labels unchanged {pair_id}", restored_row == old)

    summary = json.loads((DATASET / "summary.json").read_text())
    inherited = json.loads((DATASET / "quality-audit.json").read_text())
    manifest = json.loads((DATASET / "manifest.json").read_text())
    require("five pairs in three independent tasks remain deferred", summary["authentic_pair_count"] == 5 and
            summary["authentic_functional_task_group_count"] == 3 and summary["training_ready"] is False)
    require("inherited validator passed 200 checks", inherited["status"] == "passed" and
            inherited["checks_failed"] == 0 and inherited["checks_passed"] >= 200)
    require("dataset manifest pins corrected bytes", manifest["dataset_id"] == summary["dataset_id"] and
            all(ref_ok(r) for r in manifest["parent_artifacts"]) and
            sha(DATASET / "comparisons.jsonl") == manifest["records_sha256"] and
            sha(DATASET / "summary.json") == manifest["summary_sha256"])
    audit = {"protocol": "monolith-verified-architecture-comparisons-v12-provenance-correction-audit",
             "status": "passed", "checks_passed": len(checks), "checks_failed": 0, "checks": checks,
             "claim_limit": "Only source parameter provenance is corrected. All hardware and proof outcomes are frozen; three independent task groups do not support held-out learning claims.",
             "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v12.py"}
    output = DATASET / "quality-audit-v12.json"
    body = json.dumps(audit, sort_keys=True, indent=2) + "\n"
    if output.exists() and output.read_text() != body:
        raise FileExistsError(f"Refusing to overwrite changed v12 audit: {output}")
    if not output.exists():
        output.write_text(body)
    print(json.dumps({"status": audit["status"], "checks_passed": audit["checks_passed"],
                      "checks_failed": 0}, sort_keys=True))


if __name__ == "__main__":
    main()
