#!/usr/bin/env python3
"""Pin original register-file sources and extract hierarchical source graphs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

from run_hardware import CVA6, IBEX, LIBERTY, ROOT, RUN, TOPS

sys.path.insert(0, str(ROOT))
from monolith.rtl_graph import extract_yosys_graph  # noqa: E402


CVA6_COMMIT = "2ef1c1b1fca419354920c5487293bc605294904e"
IBEX_COMMIT = "f4515520c0045bb8ef1e72d46ed82499a6ac5f18"
IBEX_MANIFEST = ROOT / "runs/monolith-real-1/sources/manifest.json"


def ref(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def save_once(path: Path, data: dict) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def source_pins() -> dict:
    head = subprocess.run(["git", "-C", str(CVA6), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(CVA6), "status", "--porcelain",
                            "--untracked-files=no"], check=True,
                           capture_output=True, text=True).stdout.strip()
    if head != CVA6_COMMIT or dirty:
        raise ValueError(f"CVA6 checkout does not match the clean pin: {head}, {dirty}")
    manifest = json.loads(IBEX_MANIFEST.read_text())
    design = next((item for item in manifest["designs"]
                   if item.get("design_id") == "ibex__ibex_register_file_ff"), None)
    if not design or design["commit"] != IBEX_COMMIT or design["license_spdx"] != "Apache-2.0":
        raise ValueError("Pinned Ibex register-file manifest changed")
    for source in design["source_files"]:
        path = IBEX / source["relative_path"]
        if ref(path)["sha256"] != source["sha256"]:
            raise ValueError(f"Pinned Ibex source changed: {path}")
    return {
        "schema_version": "monolith-cva6-ibex-register-file-source-pins-v1",
        "cva6": {
            "repository": "https://github.com/openhwgroup/cva6",
            "commit": CVA6_COMMIT,
            "original_register_file": ref(CVA6 / "core/ariane_regfile_ff.sv"),
            "config_package": ref(CVA6 / "core/include/config_pkg.sv"),
            "license": ref(CVA6 / "LICENSE"),
            "register_file_license_spdx": "SHL-0.51",
            "config_package_license_spdx": "Apache-2.0 WITH SHL-2.0",
        },
        "ibex": {
            "repository": "https://github.com/lowRISC/ibex",
            "commit": IBEX_COMMIT,
            "source_manifest": ref(IBEX_MANIFEST),
            "original_source_files": [ref(IBEX / s["relative_path"])
                                      for s in design["source_files"]],
            "license": ref(IBEX / "LICENSE"),
            "license_spdx": "Apache-2.0",
        },
        "research_adapter": ref(RUN / "rf_contract.sv"),
        "research_adapter_contract": (
            "RV32I 32x32, x0 fixed zero, two asynchronous 32-bit read ports, "
            "one synchronous write port, active-low asynchronous reset. "
            "CVA6's original configuration type is set to one commit port; "
            "the original modules are unedited."
        ),
        "library": ref(LIBERTY),
    }


def main() -> None:
    pins = source_pins()
    manifest_path = RUN / "source-pins-v1.json"
    save_once(manifest_path, pins)
    for name, top in TOPS.items():
        base = RUN / "candidates" / name
        elaboration_path = base / "elaboration/result.json"
        elaboration = json.loads(elaboration_path.read_text())
        if elaboration["status"] != "complete":
            raise ValueError(f"Hierarchical elaboration is incomplete: {name}")
        graph = extract_yosys_graph(
            base / "elaboration/hierarchy.json",
            {
                "family": "cva6" if name == "cva6" else "ibex",
                "design_id": f"{name}__rv32i_ff_register_file_32x32",
                "source_id": f"{name}@{CVA6_COMMIT if name == 'cva6' else IBEX_COMMIT}",
                "authentic_source": True,
                "augmentation": False,
                "license_spdx": "SHL-0.51" if name == "cva6" else "Apache-2.0",
                "source_manifest": ref(manifest_path),
                "original_register_file": (pins["cva6"]["original_register_file"]
                                           if name == "cva6" else
                                           ref(IBEX / "rtl/ibex_register_file_ff.sv")),
                "research_adapter": ref(RUN / "rf_contract.sv"),
                "elaboration": ref(elaboration_path),
            },
            top=top,
        )
        graph_path = base / "graph.json"
        save_once(graph_path, graph)
        print(json.dumps({"candidate": name, "graph": ref(graph_path),
                          "counts": graph["counts"]}, sort_keys=True))


if __name__ == "__main__":
    main()
