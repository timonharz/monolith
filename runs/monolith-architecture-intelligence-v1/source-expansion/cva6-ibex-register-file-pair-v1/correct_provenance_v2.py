#!/usr/bin/env python3
"""Correct CVA6's repository URL without changing measured source or labels."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess

from run_hardware import CVA6, ROOT, RUN, TOPS


EXPECTED_ORIGIN = "https://github.com/openhwfoundation/cva6.git"
OLD_URL = "https://github.com/openhwgroup/cva6"
CORRECT_URL = "https://github.com/openhwfoundation/cva6"


def ref(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write_once(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main() -> None:
    origin = subprocess.run(["git", "-C", str(CVA6), "remote", "get-url", "origin"],
                            check=True, text=True, capture_output=True).stdout.strip()
    if origin != EXPECTED_ORIGIN:
        raise ValueError(f"CVA6 pinned checkout has unexpected origin: {origin}")
    old_pins_path = RUN / "source-pins-v1.json"
    old_pins = json.loads(old_pins_path.read_text())
    if old_pins["cva6"]["repository"] != OLD_URL:
        raise ValueError("The historical source-pins URL changed")
    corrected = deepcopy(old_pins)
    corrected["schema_version"] = "monolith-cva6-ibex-register-file-source-pins-v2"
    corrected["cva6"]["repository"] = CORRECT_URL
    corrected["provenance_correction"] = {
        "historical_receipt": ref(old_pins_path),
        "field": "cva6.repository",
        "old_url": OLD_URL,
        "correct_url": CORRECT_URL,
        "authoritative_pinned_git_remote": origin,
        "source_bytes_changed": False,
        "hardware_labels_changed": False,
    }
    pins_path = RUN / "source-pins-v2.json"
    write_once(pins_path, corrected)
    prior_qualification_path = RUN / "qualification-v1/result.json"
    qualification = deepcopy(json.loads(prior_qualification_path.read_text()))
    if qualification["status"] != "qualified" or qualification["source_pins"] != ref(old_pins_path):
        raise ValueError("Historical qualification receipt changed")
    for name, top in TOPS.items():
        base = RUN / "candidates" / name
        old_graph_path = base / "graph.json"
        graph = deepcopy(json.loads(old_graph_path.read_text()))
        if graph["top_modules"] != [top] or graph["provenance"]["source_manifest"] != ref(old_pins_path):
            raise ValueError(f"Historical graph provenance changed: {name}")
        graph["provenance"]["source_manifest"] = ref(pins_path)
        graph["provenance"]["provenance_correction"] = {
            "historical_graph": ref(old_graph_path),
            "field": "source_manifest",
            "netlist_or_architecture_changed": False,
        }
        graph_path = base / "graph-v2.json"
        write_once(graph_path, graph)
        if qualification["candidates"][name]["graph"] != ref(old_graph_path):
            raise ValueError(f"Historical qualification graph changed: {name}")
        qualification["candidates"][name]["graph"] = ref(graph_path)
    qualification["schema_version"] = "monolith-cva6-ibex-register-file-qualification-v2"
    qualification["source_pins"] = ref(pins_path)
    qualification["provenance_correction"] = {
        "historical_qualification": ref(prior_qualification_path),
        "old_cva6_url": OLD_URL,
        "correct_cva6_url": CORRECT_URL,
        "hardware_labels_changed": False,
        "formal_proofs_changed": False,
        "timing_receipts_changed": False,
    }
    audit = qualification["quality_audit"]
    audit["checks"].extend([
        "CVA6 repository URL matches the pinned checkout origin",
        "v2 source manifest retains all original source hashes",
        "v2 graphs retain source netlists and module definitions",
        "v2 qualification retains all formal and hardware outcome labels",
    ])
    audit["passed_check_count"] = len(audit["checks"])
    qualification["reproduction_commands"].append(
        f"./.venv/bin/python {Path(__file__).relative_to(ROOT)}")
    output = RUN / "qualification-v2/result.json"
    write_once(output, qualification)
    print(json.dumps({"status": qualification["status"],
                      "correct_url": CORRECT_URL,
                      "checks": audit["passed_check_count"],
                      "source_bytes_changed": False,
                      "hardware_labels_changed": False}, sort_keys=True))


if __name__ == "__main__":
    main()
