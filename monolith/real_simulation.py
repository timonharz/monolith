"""Finite upstream AES known-answer simulation, separate from training evidence."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from .real_eda import simulate_iverilog
from .real_sources import PINNED_FILES, PROJECTS, _acquire_file, _blob_hash

VERSION = "monolith-authentic-simulation-v1"
BENCHES = ("tb_aes_core", "tb_aes")


def _json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _unchanged(path: Path, value: dict) -> None:
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Validation source provenance changed: {path}")
    else:
        _json(path, value)


def known_answer_cases(bench_source: str) -> list[dict]:
    """Read actual literal vectors/calls from the two pinned upstream benches."""
    source = re.sub(r"//[^\n]*|/\*.*?\*/", "", bench_source, flags=re.S)
    literals = {name: {"width": int(width), "hex": value.lower().zfill(int(width) // 4)}
                for name, width, value in re.findall(
                    r"\b(\w+)\s*=\s*(128|256)'h([0-9a-fA-F]+)\s*;", source)}
    calls = re.findall(
        r"ecb_mode_single_block_test\(\s*8'h([0-9a-fA-F]+)\s*,\s*"
        r"(AES_ENCIPHER|AES_DECIPHER)\s*,\s*(\w+)\s*,\s*"
        r"AES_(128|256)_BIT_KEY\s*,\s*(\w+)\s*,\s*(\w+)\s*\);", source)
    cases = []
    for case, operation, key, key_bits, block, expected in calls:
        if any(name not in literals for name in (key, block, expected)):
            raise ValueError("Upstream testbench vector reference has no literal assignment")
        cases.append({"case_id": int(case, 16),
                      "operation": "encrypt" if operation == "AES_ENCIPHER" else "decrypt",
                      "key_bits": int(key_bits), "key_input_hex_256": literals[key]["hex"],
                      "input_block_hex": literals[block]["hex"],
                      "expected_output_hex": literals[expected]["hex"],
                      "expected_output_kind": "ciphertext" if operation == "AES_ENCIPHER" else "plaintext"})
    if not cases or len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("No unambiguous known-answer cases found in upstream testbench")
    return cases


def parse_upstream_results(runtime_output: str, cases: list[dict], *, execution_complete: bool) -> dict:
    """A zero exit status or a reassuring substring is never sufficient."""
    successes = [int(x) for x in re.findall(r"^\*\*\* TC (\d+) successful\.\s*$", runtime_output, re.M)]
    failures = [int(x) for x in re.findall(r"^\*\*\* ERROR: TC (\d+) NOT successful\.\s*$", runtime_output, re.M)]
    started = [int(x) for x in re.findall(r"^\*\*\* TC (\d+) ECB mode test started\.\s*$", runtime_output, re.M)]
    successful_summaries = re.findall(r"^\*\*\* All (\d+) test cases completed successfully\s*$", runtime_output, re.M)
    failed_summaries = re.findall(r"^\*\*\* (\d+) tests completed - (\d+) test cases did not complete successfully\.\s*$", runtime_output, re.M)
    summaries = [(int(count), 0) for count in successful_summaries] + [tuple(map(int, x)) for x in failed_summaries]
    total, error_count = summaries[0] if len(summaries) == 1 else (None, None)
    expected_ids = [case["case_id"] for case in cases]
    reasons = []
    if not execution_complete:
        reasons.append("Compiler/simulator did not complete successfully")
    if len(summaries) != 1:
        reasons.append("Expected exactly one upstream error-counter summary")
    if total != len(cases):
        reasons.append("Upstream total does not match source-derived expected case count")
    if Counter(started) != Counter(expected_ids):
        reasons.append("Started test IDs do not exactly match the upstream vector list")
    if Counter(successes + failures) != Counter(expected_ids):
        reasons.append("Completed test IDs are missing, duplicated or unexpected")
    if error_count != len(failures):
        reasons.append("Upstream error counter disagrees with explicit failed cases")
    accounting_consistent = not reasons
    if error_count:
        reasons.append("Upstream known-answer checks detected incorrect results")
    if "ERROR:" in runtime_output and not failures:
        reasons.append("Unclassified error in simulator output")
        accounting_consistent = False
    checks = [{**case, "status": "passed" if case["case_id"] in successes else
               "failed" if case["case_id"] in failures else "not_completed",
               "comparison": "Upstream bench compares the full 128-bit result against this expected literal",
               "observed_output_hex": None} for case in cases]
    return {"passed": not reasons, "result_accounting_consistent": accounting_consistent,
            "expected_tests": len(cases), "reported_tests": total,
            "reported_error_counter": error_count, "passed_checks": len(successes),
            "failed_checks": len(failures), "reasons": reasons, "checks": checks,
            "reported_cycle_snapshots": [int(x, 16) for x in re.findall(r"^cycle: 0x([0-9a-fA-F]+)\s*$", runtime_output, re.M)],
            "workload_latency_cycles": None,
            "cycle_scope": "Diagnostic bench snapshots only; the upstream summaries do not report per-block latency or throughput."}


def _validation_sources(run_dir: Path, source_manifest: dict) -> tuple[dict, list[str]]:
    source = next((s for s in source_manifest["sources"] if s["source_id"] == "aes"), None)
    if (not source or source["commit"] != PROJECTS["aes"]["commit"] or source.get("augmentation")
            or not source.get("authentic_source")):
        raise ValueError("Authentic simulation requires the selected unchanged pinned secworks AES source")
    records = {record["relative_path"]: record for record in source["source_files"]}
    root = run_dir / "validation-sources" / "aes"
    if not root.resolve().is_relative_to(run_dir):
        raise ValueError("Validation sources escape the run directory through a symlink")
    selected = ["LICENSE"] + [f"src/tb/{top}.v" for top in BENCHES]
    copied = []
    for name in selected:
        original = records[name]
        data = Path(original["path"]).read_bytes()
        if (hashlib.sha256(data).hexdigest() != original["sha256"]
                or original["git_blob_sha1"] != PINNED_FILES["aes"][name]
                or _blob_hash(data) != PINNED_FILES["aes"][name]):
            raise ValueError(f"Authentic validation input changed: {original['path']}")
        copied.append(_acquire_file(root, name, original["source_url"], original["git_blob_sha1"],
                                    allow_download=True, fetch=lambda _, value=data: value))
    rtl = [row for name, row in records.items() if name.startswith("src/rtl/") and name.endswith(".v")]
    expected_rtl = {name for name in PINNED_FILES["aes"] if name.startswith("src/rtl/") and name.endswith(".v")}
    if {row["relative_path"] for row in rtl} != expected_rtl:
        raise ValueError("Baseline RTL must include the exact pinned AES dependency set")
    for row in rtl:
        data = Path(row["path"]).read_bytes()
        if (hashlib.sha256(data).hexdigest() != row["sha256"]
                or _blob_hash(data) != PINNED_FILES["aes"][row["relative_path"]]):
            raise ValueError(f"Authentic RTL changed: {row['path']}")
    provenance = {"version": VERSION, "source_id": "aes", "repo_url": source["repo_url"],
                  "commit": source["commit"], "license_spdx": source["license_spdx"],
                  "authenticity": "authentic_upstream_testbench", "augmentation": False,
                  "purpose": "Independent finite functional validation; never training examples or fabricated performance labels",
                  "retrieval": "Byte-verified copies of the already acquired pinned upstream files",
                  "files": copied, "baseline_rtl": rtl,
                  "training_manifest_path": source_manifest["manifest_path"]}
    _unchanged(run_dir / "validation-sources" / "manifest.json", provenance)
    return provenance, [row["path"] for row in rtl]


def _negative_control(run_dir: Path, files: list[str]) -> tuple[list[str], dict]:
    original = next(Path(path) for path in files if Path(path).name == "aes_core.v")
    content = original.read_text()
    marker = "assign result       = muxed_new_block;"
    if content.count(marker) != 1:
        raise ValueError("Pinned AES output assignment no longer matches negative-control specification")
    modified = ("// GENERATED WRONG-OUTPUT NEGATIVE CONTROL. NOT AUTHENTIC RTL OR TRAINING DATA.\n" +
                content.replace(marker, "assign result       = 128'd0; // intentional validation fault"))
    path = run_dir / "simulation" / "negative-control" / "generated" / "aes_core.v"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != modified:
        raise ValueError("Existing generated negative-control fixture changed")
    if not path.exists():
        path.write_text(modified)
    provenance = {"authentic_source": False, "quality_tier": "generated_negative_control",
                  "included_in_training": False, "mutation": "Force full 128-bit aes_core result to zero",
                  "original_path": str(original), "original_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
                  "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    _unchanged(path.parent / "provenance.json", provenance)
    return [str(path) if Path(item).name == "aes_core.v" else item for item in files], provenance


def _run_suite(run_dir: Path, suite_id: str, files: list[str], provenance: dict, validation: dict,
               *, resume: bool) -> dict:
    results = []
    for top in BENCHES:
        bench = next(row for row in validation["files"] if row["relative_path"] == f"src/tb/{top}.v")
        cases = known_answer_cases(Path(bench["path"]).read_text())
        job = simulate_iverilog(files + [bench["path"]], top,
                                run_dir / "simulation" / suite_id / top, timeout=120, resume=resume)
        log = Path(job["log_path"]).read_text()
        runtime_output = log.rsplit("COMMAND ", 1)[-1].partition("\n")[2] if job["tool_invocations"] == 2 else ""
        parsed = parse_upstream_results(runtime_output, cases, execution_complete=job["status"] == "complete")
        results.append({"top": top, "job": job, **parsed})
    return {"suite_id": suite_id, "provenance": provenance, "benches": results,
            "passed": all(row["passed"] for row in results),
            "expected_checks": sum(row["expected_tests"] for row in results),
            "passed_checks": sum(row["passed_checks"] for row in results),
            "failed_checks": sum(row["failed_checks"] for row in results)}


def run_authentic_simulation(run_dir, source_manifest, *, candidate_overrides=None, resume=True) -> dict:
    """Run original AES benches on baseline, negative control and optional RTL.

    ``candidate_overrides`` is a list of dictionaries containing ``candidate_id``
    and either a complete ``files`` list or ``replacements`` mapping original RTL
    basenames to replacement paths. Optional ``provenance`` is retained. Supplying
    a candidate does not claim its correctness; the same upstream tests decide.
    """
    root = Path(run_dir).resolve()
    manifest = json.loads(Path(source_manifest).read_text()) if isinstance(source_manifest, (str, Path)) else source_manifest
    validation, files = _validation_sources(root, manifest)
    baseline = _run_suite(root, "baseline", files, {"authentic_source": True,
                          "quality_tier": "authentic_rtl", "source_commit": validation["commit"]}, validation, resume=resume)
    negative_files, negative_provenance = _negative_control(root, files)
    negative = _run_suite(root, "negative-control", negative_files, negative_provenance, validation, resume=resume)
    candidates = []
    used = set()
    for candidate in candidate_overrides or []:
        name = candidate["candidate_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in used:
            raise ValueError("Candidate IDs must be unique safe names")
        used.add(name)
        replacements = candidate.get("replacements", {})
        if set(replacements) - {Path(path).name for path in files}:
            raise ValueError("Candidate replaces an RTL file outside the authentic AES design")
        candidate_files = candidate.get("files") or [str(replacements.get(Path(path).name, path)) for path in files]
        candidates.append(_run_suite(root, "candidate-" + name, list(map(str, candidate_files)),
                          {**candidate.get("provenance", {}), "authentic_source": False,
                           "quality_tier": "model_generated_candidate"}, validation, resume=resume))
    rejected = all(row["job"]["status"] == "complete" and row["reported_error_counter"] == row["expected_tests"]
                   and row["result_accounting_consistent"]
                   and row["failed_checks"] == row["expected_tests"] for row in negative["benches"])
    suites = [baseline, negative] + candidates
    jobs = [bench["job"] for suite in suites for bench in suite["benches"]]
    result = {"version": VERSION, "status": "complete" if baseline["passed"] and rejected else "failed",
              "baseline": baseline, "negative_control": negative, "negative_control_detected": rejected,
              "candidates": candidates, "validation_sources": str(root / "validation-sources" / "manifest.json"),
              "unique_known_answer_vectors": len({(c["operation"], c["key_bits"], c["key_input_hex_256"],
                  c["input_block_hex"], c["expected_output_hex"]) for b in baseline["benches"] for c in b["checks"]}),
              "tool_invocations": sum(job["tool_invocations"] for job in jobs),
              "new_tool_invocations": sum(job["new_tool_invocations"] for job in jobs),
              "simulation_job_seconds": sum(job["elapsed_seconds"] for job in jobs),
              "workload_latency_cycles": None, "physical_measurements": [], "training_labels_added": [],
              "interpretation": "Finite upstream AES known-answer checks on original RTL with an independent simulator. Two interfaces reuse the same 20 vectors; 40 checks are not 40 independent vectors. No timing, throughput, power, silicon or broad workload generalization claim.",
              "summary_path": str(root / "simulation" / "summary.json")}
    _json(Path(result["summary_path"]), result)
    return result
