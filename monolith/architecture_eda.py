"""Versioned v0.3 technology mapping with one shared ABC sizing policy.

This module intentionally leaves the earlier ``real_eda.synthesize_rtl`` policy
unchanged. Every reference and candidate receives the same mapping constraints.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re

from .real_eda import (_finish, _identifier, _quote, _read, _require,
                       _run_yosys, _sha, _sources, _validate_json_ports)
from .real_timing import default_liberty

SYNTHESIS_POLICY = "monolith-v03-constrained-abc-v1"


@lru_cache(maxsize=8)
def _liberty_catalog(path: str, sha256: str) -> dict[str, str]:
    """Read cell names and FF/latch groups, without estimating their behavior.

    The real Liberty parser in Yosys/ABC remains authoritative. This small
    lexical scan only verifies mapping coverage and labels cell counts. Quoted
    strings and comments cannot contribute braces or sequential-group tokens.
    """
    del sha256  # The content hash is part of the memoization key.
    text = Path(path).read_text()
    quoted = r'"(?:\\.|[^"\\])*"'
    text = re.sub(quoted + r'|/\*.*?\*/|//[^\n]*',
                  lambda match: match.group() if match.group().startswith('"') else " ",
                  text, flags=re.S)
    header = re.compile(r'\bcell\s*\(\s*(?:"([^"\\]+)"|([A-Za-z_][A-Za-z0-9_$]*))\s*\)\s*\{')
    tokens = re.compile(quoted + r'|[{}]')
    result = {}
    offset = 0
    while match := header.search(text, offset):
        depth, end = 1, None
        for token in tokens.finditer(text, match.end()):
            if token.group() == "{":
                depth += 1
            elif token.group() == "}":
                depth -= 1
                if depth == 0:
                    end = token.end()
                    break
        if end is None:
            raise ValueError("Unbalanced Liberty cell group")
        body = re.sub(quoted, '""', text[match.end():end])
        name = match.group(1) or match.group(2)
        if name in result:
            raise ValueError(f"Duplicate Liberty cell name: {name}")
        result[name] = ("flip_flop" if re.search(r'\b(?:ff|ff_bank)\s*\(', body)
                        else "latch" if re.search(r'\b(?:latch|latch_bank)\s*\(', body)
                        else "combinational")
        offset = end
    if not result:
        raise ValueError("Liberty contains no identifiable cells")
    return result


def synthesize_architecture(files, top: str, run_dir, *, include_dirs=(), defines=(),
                            parameters=None, frontend="slang", liberty=None,
                            netlist_json=None, driving_cell="BUF_X1", output_load_ff=5.0,
                            timeout=180, resume=True, tool_root=None) -> dict:
    """Map RTL under the fixed v0.3 constrained ABC default and retain artifacts.

    ``set_driving_cell`` and ``set_load`` guide mapping of each combinational
    partition, including register boundaries. Actual sequential timing and DRC
    closure require ``architecture_timing.run_sequential_timing`` afterward.
    No retiming option, candidate-specific script, or placement is introduced.
    """
    top, driving_cell = _identifier(top), _identifier(driving_cell)
    if (not isinstance(output_load_ff, (int, float)) or isinstance(output_load_ff, bool)
            or not math.isfinite(output_load_ff) or output_load_ff <= 0):
        raise ValueError("output_load_ff must be finite and positive")
    if (not isinstance(timeout, (int, float)) or isinstance(timeout, bool)
            or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("timeout must be finite and positive")
    if liberty is None:
        liberty = default_liberty()
    if liberty is None:
        raise RuntimeError("v0.3 synthesis requires an actual Liberty library; see docs/v0.3-eda.md")
    library = Path(liberty).resolve()
    library_sha = _sha(library)
    catalog = _liberty_catalog(str(library), library_sha)
    if catalog.get(driving_cell) != "combinational":
        raise ValueError(f"Driving cell {driving_cell!r} must be a combinational cell in the supplied Liberty")
    if netlist_json:
        _validate_json_ports(netlist_json)
    toolchain = _require(tool_root)
    abc = toolchain.get("tools", {}).get("yosys-abc")
    if not abc or not Path(abc).is_file() or not os.access(abc, os.X_OK):
        raise RuntimeError("v0.3 synthesis requires an executable yosys-abc in the selected toolchain; check tool_root or MONOLITH_EDA_ROOT")
    toolchain = {**toolchain, "mapping_executable_sha256": {}}
    for name in ("yosys", "yosys-abc"):
        launcher = Path(toolchain["tools"][name])
        payload = Path(toolchain["root"]) / "libexec" / name
        for path in (launcher, payload):
            if path.is_file():
                toolchain["mapping_executable_sha256"][str(path)] = _sha(path)
    source = _sources(([netlist_json] if netlist_json else list(files or [])) + [library], include_dirs)
    constraints_text = f"set_driving_cell {driving_cell}\nset_load {float(output_load_ff):.17g}\n"
    constraints = {"driving_cell": driving_cell, "output_load_ff": float(output_load_ff),
                   "scope": "ABC combinational partitions including FF boundaries",
                   "abc_script": "documented -liberty/-constr default: logic mapping; buffer; upsize; dnsize; stime -p",
                   "abc_delay_target_ps": None, "abc_maps_flip_flops": False,
                   "placement_or_routing": False}
    specification = {"kind": "architecture_synthesis", "policy": SYNTHESIS_POLICY,
                     "source": source, "top": top, "frontend": frontend,
                     "defines": list(defines), "parameters": parameters or {},
                     "liberty": str(library), "liberty_sha256": library_sha,
                     "netlist_json": str(Path(netlist_json).resolve()) if netlist_json else None,
                     "constraints": constraints,
                     "constraints_sha256": hashlib.sha256(constraints_text.encode()).hexdigest(),
                     "toolchain": toolchain}
    filelists = {"constraints.constr": constraints_text}
    script = (f"read_json {_quote(Path(netlist_json).resolve())}\n" if netlist_json else
              _read(files, top, include_dirs, defines, parameters, frontend, filelists=filelists))
    lib = _quote(library)
    script += (f"hierarchy -check -top {top}\nsynth -top {top} -flatten -noabc\n"
               "delete t:$scopeinfo\n"
               f"dfflibmap -liberty {lib}\n"
               f"abc -constr constraints.constr -liberty {lib}\nclean\n"
               f"tee -o statistics.json stat -json -liberty {lib}\n"
               "write_verilog -noattr mapped.v\nwrite_json mapped.json\n")
    result = _run_yosys(run_dir, specification, script,
                        ["statistics.json", "mapped.v", "mapped.json"], timeout, resume, toolchain, filelists)
    directory = Path(result["run_dir"])
    metrics = {"cell_count": None, "cell_area_library_units": None,
               "cell_counts_by_type": {}, "flip_flop_cell_count": None, "ff_count": None,
               "latch_cell_count": None, "critical_path_ns": None,
               "power_watts": None, "workload_latency_cycles": None}
    unmapped = result.get("unmapped_cell_types", [])
    measurement_error = result.get("measurement_error")
    if result["status"] == "complete":
        design = json.loads((directory / "mapped.json").read_text())["modules"][top]
        counts = Counter(cell["type"] for cell in design.get("cells", {}).values())
        unmapped = sorted(set(counts) - set(catalog))
        stats = json.loads((directory / "statistics.json").read_text())["design"]
        area = stats.get("area")
        if unmapped or not isinstance(area, (int, float)) or not math.isfinite(area) or area < 0:
            result["status"] = "failed"
            measurement_error = "Unmapped cells or missing/invalid complete Liberty area"
        else:
            ff_count = sum(count for name, count in counts.items() if catalog[name] == "flip_flop")
            metrics.update(cell_count=sum(counts.values()), cell_area_library_units=float(area),
                           cell_counts_by_type=dict(sorted(counts.items())),
                           flip_flop_cell_count=ff_count, ff_count=ff_count,
                           latch_cell_count=sum(count for name, count in counts.items() if catalog[name] == "latch"))
    return _finish(result, policy=SYNTHESIS_POLICY, constraints=constraints, metrics=metrics,
                   unmapped_cell_types=unmapped, measurement_error=measurement_error,
                   mapped_verilog=str(directory / "mapped.v"),
                   mapped_json=str(directory / "mapped.json"),
                   interpretation="Actual Liberty-mapped cell area/counts under the common v0.3 ABC sizing policy. Synthesis alone does not establish timing closure, functional equivalence, physical area, workload latency, or power.")
