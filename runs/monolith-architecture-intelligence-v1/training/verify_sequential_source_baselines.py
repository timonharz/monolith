#!/usr/bin/env python3
"""Prove frozen sequential RTL against its exact Nangate45 mapped baseline.

The proof is a bounded two-cycle SAT check after Yosys async2sync lowering.
It is evidence that mapped cells preserve the exact source top over that
bounded model; it is not an unbounded processor protocol or ISA proof.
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
sys.path.insert(0, str(ROOT))
from monolith.real_eda import discover_toolchain  # noqa: E402

TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
RECORDS = TRACK / "measurements/source-baselines/records.jsonl"
DEFAULT_OUTPUT = TRACK / "phase3-sequential-equivalence-2026-11-22"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def quote(path: Path) -> str:
    return '"' + str(path.resolve()).replace("\\", "\\\\").replace('"', '\\"') + '"'


def workspace_path(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def load_rows() -> dict[str, dict]:
    rows = [json.loads(line) for line in RECORDS.read_text().splitlines() if line.strip()]
    result = {row["source"]["design_id"]: row for row in rows}
    if len(rows) != 41 or len(result) != 41:
        raise ValueError("Expected the frozen 41-row Real-1 source baseline population")
    return result


def verify_one(design_id: str, row: dict, output: Path, timeout: int = 900) -> dict:
    if not row.get("mapped_state_cell_types"):
        raise ValueError(f"Selected source top is not sequential: {design_id}")
    synthesis_path = ROOT / row["synthesis_receipt"]
    if sha256(synthesis_path) != row["synthesis_receipt_sha256"]:
        raise ValueError(f"Pinned synthesis receipt changed: {design_id}")
    synthesis = json.loads(synthesis_path.read_text())
    spec = synthesis["specification"]
    top = row["source"]["top_module"]
    synthesis_dir = synthesis_path.parent
    filelist = synthesis_dir / "sources_0.f"
    mapped = Path(synthesis["mapped_verilog"])
    liberty = Path(spec["liberty"])
    for path in (filelist, mapped, liberty):
        if not path.is_file():
            raise FileNotFoundError(path)
    if sha256(mapped) != synthesis.get("output_sha256", {}).get("mapped.v"):
        raise ValueError(f"Pinned mapped Verilog changed: {design_id}")
    expected_top = spec.get("top")
    if top != expected_top:
        raise ValueError(f"Measured top differs from source row: {design_id}")
    for source in row["source"]["source_files"]:
        path = ROOT / source["path"]
        if sha256(path) != source["sha256"]:
            raise ValueError(f"Pinned RTL source changed: {path}")

    if output.exists():
        raise FileExistsError(f"Refusing to overwrite a proof directory: {output}")
    output.mkdir(parents=True, exist_ok=False)
    gold_name, gate_name, miter_name = "monolith_gold", "monolith_gate", "monolith_equiv"
    script = output / "equivalence.ys"
    script.write_text(
        f"design -reset\nread_liberty -ignore_miss_func {quote(liberty)}\n"
        "read_slang -F sources_0.f\n"
        f"hierarchy -check -top {top}\n"
        f"flatten\nproc\nopt\nrename {top} {gold_name}\ndesign -stash gold\n"
        f"design -reset\nread_liberty -ignore_miss_func {quote(liberty)}\n"
        f"read_verilog {quote(mapped)}\nhierarchy -check -top {top}\n"
        f"flatten\nproc\nopt\nrename {top} {gate_name}\ndesign -stash gate\n"
        f"design -reset\ndesign -copy-from gold {gold_name}\n"
        f"design -copy-from gate {gate_name}\n"
        f"miter -equiv -make_assert {gold_name} {gate_name} {miter_name}\n"
        f"hierarchy -check -top {miter_name}\nflatten\nproc\nopt\n"
        "async2sync\nopt\nsat -seq 2 -prove-asserts -set-init-zero -verify\nstat\n"
    )
    tool = discover_toolchain()["tools"]["yosys"]
    log = output / "yosys.log"
    try:
        run = subprocess.run([tool, "-ql", str(log), str(script)], cwd=synthesis_dir,
                             capture_output=True, text=True, timeout=timeout)
        return_code, stdout, stderr = run.returncode, run.stdout, run.stderr
    except subprocess.TimeoutExpired as exc:
        return_code = None
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    (output / "stdout.log").write_text(stdout)
    (output / "stderr.log").write_text(stderr)
    log_text = log.read_text(errors="replace") if log.exists() else ""
    status = ("pass" if return_code == 0 and "SAT proof finished - no model found" in log_text
              else "timeout" if return_code is None else "fail")
    receipt = {
        "protocol": "monolith-source-to-nangate45-sequential-equivalence-async2sync-v1",
        "design_id": design_id,
        "family": row["source"]["source_family"],
        "top": top,
        "status": status,
        "source_manifest_sha256": row["source"]["source_manifest_sha256"],
        "source_files": row["source"]["source_files"],
        "synthesis_receipt": workspace_path(synthesis_path),
        "synthesis_receipt_sha256": sha256(synthesis_path),
        "source_filelist": workspace_path(filelist),
        "source_filelist_sha256": sha256(filelist),
        "mapped_verilog": workspace_path(mapped),
        "mapped_verilog_sha256": sha256(mapped),
        "technology_library": workspace_path(liberty),
        "technology_library_sha256": sha256(liberty),
        "yosys_script": workspace_path(script),
        "yosys_script_sha256": sha256(script),
        "yosys_log": workspace_path(log),
        "yosys_log_sha256": sha256(log) if log.exists() else None,
        "yosys_return_code": return_code,
        "proof_method": "Exact source filelist and mapped Verilog; Liberty sequential models; output miter; async2sync; two-cycle SAT with zero initial state.",
        "proof_scope": "Bounded source-to-mapped equivalence for two cycles after async2sync. Does not prove arbitrary asynchronous reset pulses between clock edges, unbounded sequential equivalence, protocol correctness, or ISA behavior.",
    }
    result_path = output / "result.json"
    result_path.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "attempt-v1")
    parser.add_argument("--design-ids", nargs="+", required=True)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    rows = load_rows()
    if len(set(args.design_ids)) != len(args.design_ids):
        raise ValueError("Select each design ID at most once")
    unknown = set(args.design_ids) - rows.keys()
    if unknown:
        raise ValueError(f"Unknown source rows: {sorted(unknown)}")
    root = args.output_dir.resolve()
    receipts = []
    for index, did in enumerate(args.design_ids, 1):
        receipt = verify_one(did, rows[did], root / did, args.timeout)
        receipts.append(receipt)
        print(f"[{index}/{len(args.design_ids)}] {did}: {receipt['status']}", flush=True)
    summary = {
        "protocol": "monolith-source-to-nangate45-sequential-equivalence-campaign-v1",
        "design_count": len(receipts),
        "status_counts": {status: sum(row["status"] == status for row in receipts)
                          for status in sorted({row["status"] for row in receipts})},
        "records": [{"design_id": row["design_id"], "family": row["family"],
                     "status": row["status"], "result": workspace_path(root / row["design_id"] / "result.json"),
                     "result_sha256": sha256(root / row["design_id"] / "result.json")}
                    for row in receipts],
        "proof_scope": receipts[0]["proof_scope"] if receipts else None,
        "training_eligible": False,
        "interpretation": "Baseline synthesis fidelity only. These proofs do not establish correctness of an architecture modification or of the upstream chip specification.",
    }
    summary_path = root / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0 if all(row["status"] == "pass" for row in receipts) else 1


if __name__ == "__main__":
    raise SystemExit(main())
