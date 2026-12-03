"""Remeasure the two novel N=2 typed-decoder graphs with the opt-in v1 mux."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from monolith.architecture_evaluation import evaluate_architecture  # noqa: E402
from monolith.architecture_graph import architecture_fingerprint  # noqa: E402
from monolith.real_eda import discover_toolchain  # noqa: E402


RUN = ROOT / "runs/monolith-architecture-intelligence-v1/search/typed-edit-decoder-sampling-seed23"
FOLLOWUP = RUN / "v1-range-complete-read-mux"
VARIANT = "v1_range_complete_read_mux"
TARGETS = {
    "d719b59808e86d6bf1d3c2d7320ef68feca37fffe0655d3c12f5fd480a936490",
    "296e36b543c3de1f8dde2a72a94351b65f07a80c3d10fec1c2d1d0db744c8114",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path):
    with path.open() as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def strict_check(candidate_fingerprint: str, files: list[str]):
    directory = FOLLOWUP / "strict-check" / candidate_fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / "yosys.log"
    script = directory / "strict-check.ys"
    script.write_text("\n".join([
        f"read_verilog -sv {files[0]} {files[1]}",
        "hierarchy -check -top monolith_accelerator",
        "proc", "flatten", "async2sync", "memory_map", "opt", "dffunmap",
        "check -assert", "",
    ]))
    toolchain = discover_toolchain()
    yosys = toolchain.get("tools", {}).get("yosys")
    if not yosys:
        raise RuntimeError("Pinned Yosys is unavailable; strict check not run")
    process = subprocess.run([yosys, "-Q", "-T", "-l", str(log), "-s", str(script)],
                             cwd=ROOT, capture_output=True, text=True, timeout=120)
    if process.stdout:
        (directory / "stdout.log").write_text(process.stdout)
    if process.stderr:
        (directory / "stderr.log").write_text(process.stderr)
    return {
        "status": "pass" if process.returncode == 0 else "fail",
        "return_code": process.returncode,
        "yosys_version": toolchain.get("yosys_version"),
        "script": str(script),
        "script_sha256": sha(script),
        "log": str(log),
        "log_sha256": sha(log) if log.is_file() else None,
        "stderr": str(directory / "stderr.log") if process.stderr else None,
    }


def main():
    source_rows = list(rows(RUN / "candidate-evaluations.jsonl"))
    by_fingerprint = {}
    for row in source_rows:
        fingerprint = row.get("candidate_fingerprint")
        if fingerprint in TARGETS:
            by_fingerprint.setdefault(fingerprint, row)
    if set(by_fingerprint) != TARGETS:
        raise ValueError(f"Missing source architecture rows: {sorted(TARGETS - set(by_fingerprint))}")

    output = {
        "protocol": "monolith-v1-range-complete-read-mux-followup-v1",
        "compiler_variant": VARIANT,
        "source_candidates": str(RUN / "candidate-evaluations.jsonl"),
        "source_candidates_sha256": sha(RUN / "candidate-evaluations.jsonl"),
        "toolchain": discover_toolchain(),
        "evaluation_policy": {"seed": 23, "samples": 8, "timeout_seconds": 180},
        "candidates": [],
    }
    for fingerprint in sorted(TARGETS):
        source = by_fingerprint[fingerprint]
        evaluation = evaluate_architecture(
            source["architecture"], FOLLOWUP / "evaluation-cache", seed=23,
            samples=8, timeout=180, resume=True, compiler_variant=VARIANT)
        compilation = evaluation.get("compilation", {})
        strict = strict_check(fingerprint, compilation.get("rtl_files", [])) if compilation.get("status") == "complete" else {
            "status": "not_run", "reason": "v1 compilation did not complete"}
        current = {
            "candidate_fingerprint": fingerprint,
            "source_candidate_id": source["candidate_id"],
            "source_architecture_fingerprint_revalidated": architecture_fingerprint(source["architecture"]) == fingerprint,
            "legacy_evaluation_status": source.get("evaluation", {}).get("status"),
            "legacy_measured_metrics": source.get("measured"),
            "evaluation_status": evaluation.get("status"),
            "evaluation_metrics": evaluation.get("metrics"),
            "execution_metrics": evaluation.get("execution_metrics"),
            "compiler_variant": compilation.get("compiler_variant"),
            "compiler_protocol": compilation.get("protocol"),
            "compilation_receipt": str(Path(evaluation["artifacts"]["hardware_directory"]) / "compile" / "compile.json"),
            "rtl_files": compilation.get("rtl_files"),
            "rtl_sha256": {path: sha(Path(path)) for path in compilation.get("rtl_files", [])},
            "strict_structural_check": strict,
            "evaluation_receipt": evaluation.get("artifacts", {}).get("evaluation"),
            "evaluation_artifact_hashes": evaluation.get("artifact_hashes"),
            "evaluation_cost": evaluation.get("cost"),
            "training_eligible": False,
        }
        output["candidates"].append(current)
        write_json(FOLLOWUP / "summary.json", output)
    output["status"] = "complete" if all(
        row["evaluation_status"] == "complete" and row["strict_structural_check"]["status"] == "pass"
        for row in output["candidates"]
    ) else "incomplete"
    write_json(FOLLOWUP / "summary.json", output)


if __name__ == "__main__":
    main()
