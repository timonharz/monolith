"""Independent, local RTL elaboration, synthesis and formal verification.

These measurements never call Monolith's analytical simulator or neural model.
Each job retains its exact tool script, input/tool hashes, log and result. A
successful elaboration is not a functional correctness or silicon claim.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import time
import tarfile
import urllib.request
from typing import Sequence

EDA_VERSION = "monolith-real-eda-v1"
REPOSITORY = Path(__file__).resolve().parents[1]
OSS_RELEASE = "2026-11-01"
OSS_ARCHIVE = "oss-cad-suite-darwin-arm64-20261101.tgz"
OSS_SHA256 = "bb0be778d91691bec8406bd7c090db3ebbdbc05d09e52cf8f01a7f560808e1d9"


def bootstrap_toolchain(destination: str | Path | None = None) -> dict:
    """Install the pinned official native bundle locally, with a verified hash.

    This is an explicit setup operation, never a hidden dependency download
    triggered by training or evaluation. No global package manager is changed.
    """
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("This pinned bootstrap targets macOS arm64; provide a native OSS CAD Suite through MONOLITH_EDA_ROOT on other hosts")
    destination = Path(destination or REPOSITORY / ".tools").resolve()
    archives = destination / "archives"
    archives.mkdir(parents=True, exist_ok=True)
    archive = archives / OSS_ARCHIVE
    url = f"https://github.com/YosysHQ/oss-cad-suite-build/releases/download/{OSS_RELEASE}/{OSS_ARCHIVE}"
    if not archive.exists():
        temporary = archive.with_suffix(".partial")
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as stream:
            while block := response.read(1024 * 1024):
                stream.write(block)
        if _sha(temporary) != OSS_SHA256:
            raise ValueError("Downloaded official EDA archive checksum differs from the pinned release; refusing extraction")
        temporary.replace(archive)
    if _sha(archive) != OSS_SHA256:
        raise ValueError("Cached EDA archive checksum differs from the pinned release; refusing extraction")
    directory = destination / "oss-cad-suite-20261101"
    if not (directory / "oss-cad-suite/bin/yosys").is_file():
        directory.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as stream:
            stream.extractall(directory, filter="data")
    manifest = {"provider": "YosysHQ OSS CAD Suite", "release": OSS_RELEASE,
                "archive_url": url, "archive_sha256": OSS_SHA256,
                "archive_size_bytes": archive.stat().st_size,
                "root": str(directory / "oss-cad-suite"), "authentic_official_release": True}
    _json(destination / "eda-toolchain.json", manifest)
    return manifest


def _sha(path: str | Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _quote(value) -> str:
    value = str(value)
    if "\n" in value or "\r" in value or "\x00" in value:
        raise ValueError("EDA command arguments may not contain line breaks or NUL")
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", value):
        raise ValueError(f"Unsupported RTL identifier: {value!r}")
    return value


@lru_cache(maxsize=8)
def _version(executable: str, mtime_ns: int, size: int) -> str | None:
    completed = subprocess.run([executable, "-V"], text=True, capture_output=True, timeout=15)
    return completed.stdout.strip() if completed.returncode == 0 else None


def discover_toolchain(tool_root: str | Path | None = None) -> dict:
    """Find a project-local OSS CAD Suite without changing global PATH."""
    manifest_path = REPOSITORY / ".tools/eda-toolchain.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    chosen = tool_root or os.environ.get("MONOLITH_EDA_ROOT") or manifest.get("root")
    root = Path(chosen).resolve() if chosen else None
    uses_recorded_installation = bool(root and manifest.get("root") and root == Path(manifest["root"]).resolve())
    tools = {name: str(root / "bin" / name) if root and (root / "bin" / name).is_file() else None
             for name in ("yosys", "yosys-abc", "iverilog", "vvp", "verilator")}
    version = None
    if tools["yosys"]:
        info = Path(tools["yosys"]).stat()
        version = _version(tools["yosys"], info.st_mtime_ns, info.st_size)
    return {"available": bool(version), "root": str(root) if root else None,
            "tools": tools, "yosys_version": version,
            "yosys_launcher_sha256": _sha(tools["yosys"]) if tools["yosys"] else None,
            "official_release": manifest.get("release") if uses_recorded_installation else None,
            "official_archive_sha256": manifest.get("archive_sha256") if uses_recorded_installation else None,
            "manifest": str(manifest_path) if uses_recorded_installation else None}


def audit_toolchain_installation(destination: str | Path | None = None) -> dict:
    """Compare installed file bytes to the pinned official archive, offline.

    This supplementary provenance artifact does not change existing job cache
    identities or repeat any synthesis, solver, or simulator evaluations.
    """
    destination = Path(destination or REPOSITORY / ".tools").resolve()
    archive = destination / "archives" / OSS_ARCHIVE
    archive_sha256 = _sha(archive)
    if archive_sha256 != OSS_SHA256:
        raise ValueError("Toolchain archive does not match the pinned official checksum")
    root = destination / "oss-cad-suite-20261101"
    checked, mismatches = {}, []
    started = time.monotonic()
    with tarfile.open(archive, mode="r|gz") as stream:
        for member in stream:
            target = root / member.name
            if member.isfile():
                expected = hashlib.sha256()
                source = stream.extractfile(member)
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    expected.update(block)
                actual = _sha(target) if target.is_file() else None
                checked[member.name] = {"archive_sha256": expected.hexdigest(), "installed_sha256": actual}
                if actual != expected.hexdigest():
                    mismatches.append(member.name)
            elif member.issym():
                actual = os.readlink(target) if target.is_symlink() else None
                checked[member.name] = {"archive_symlink_target": member.linkname, "installed_symlink_target": actual}
                if actual != member.linkname:
                    mismatches.append(member.name)
    result = {"audit": "Installed file bytes and symlink targets compared to the pinned official archive",
              "archive": str(archive), "archive_sha256": archive_sha256,
              "installed_root": str(root / "oss-cad-suite"), "all_match": not mismatches,
              "checked_files_and_links": len(checked), "mismatches": mismatches,
              "files": checked, "wall_seconds": time.monotonic() - started,
              "eda_evaluation_calls": 0}
    _json(destination / "eda-toolchain-integrity.json", result)
    return result


def _require(tool_root=None) -> dict:
    toolchain = discover_toolchain(tool_root)
    if not toolchain["available"]:
        raise RuntimeError("A working local Yosys is required. See docs/real-1-eda.md or set MONOLITH_EDA_ROOT.")
    return toolchain


def _sources(files: Sequence[str | Path], include_dirs: Sequence[str | Path] = ()) -> dict:
    files = [Path(path).resolve() for path in files]
    directories = [Path(path).resolve() for path in include_dirs]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    # Hash included HDL headers as well as top-level source files. This is a
    # conservative dependency set: changing any HDL file in an include tree
    # invalidates reuse rather than silently keeping stale compiler results.
    dependencies = set(files)
    for directory in directories:
        if not directory.is_dir():
            raise NotADirectoryError(directory)
        dependencies.update(path for path in directory.rglob("*")
                            if path.is_file() and path.suffix.lower() in (".v", ".sv", ".vh", ".svh", ".mem", ".hex"))
    return {"files": [str(path) for path in files], "include_dirs": [str(path) for path in directories],
            "dependency_sha256": {str(path): _sha(path) for path in sorted(dependencies)}}


def _validate_json_ports(path: str | Path) -> None:
    """Reject ambiguous edits that Yosys read_json would silently reinterpret.

    Stock write_json gives every named port a matching netname. Yosys imports
    the netname connectivity, so editing only ``ports[name].bits`` can discard
    an intended mutation and make a broken negative control appear equivalent.
    """
    data = json.loads(Path(path).read_text())
    for module_name, module in data.get("modules", {}).items():
        for port_name, port in module.get("ports", {}).items():
            netname = module.get("netnames", {}).get(port_name, {})
            if port.get("bits") != netname.get("bits"):
                raise ValueError(f"Yosys JSON port/netname bit mismatch for {module_name}/{port_name}; update both connections")


def _read(files, top, include_dirs=(), defines=(), parameters=None, frontend="slang", keep_hierarchy=True,
          filelists=None) -> str:
    top = _identifier(top)
    files = [str(Path(path).resolve()) for path in files]
    parameters = parameters or {}
    if frontend not in ("slang", "verilog"):
        raise ValueError("frontend must be 'slang' or 'verilog'")
    if frontend == "slang":
        args = ["read_slang", "--top", top]
        if keep_hierarchy:
            args.append("--keep-hierarchy")
        for directory in include_dirs:
            args.extend(["-I", str(Path(directory).resolve())])
        for define in defines:
            args.extend(["-D", define])
        for name, value in sorted(parameters.items()):
            args.extend(["-G", f"{_identifier(name)}={value}"])
        if filelists is None:
            raise ValueError("Slang frontend requires a retained command file")
        name = f"sources_{len(filelists)}.f"
        # Yosys forwards literal quote characters to read_slang. Slang's own
        # command-file parser handles quoted paths correctly, including spaces.
        filelists[name] = "\n".join(_quote(arg) for arg in args[1:] + files) + "\n"
        return f"read_slang -F {name}\n"
    args = ["read_verilog", "-sv"]
    for directory in include_dirs:
        args.extend(["-I", _quote(Path(directory).resolve())])
    for define in defines:
        args.extend(["-D", _quote(define)])
    script = " ".join(args + [_quote(path) for path in files]) + "\n"
    for name, value in sorted(parameters.items()):
        script += f"chparam -set {_identifier(name)} {_quote(value)} {top}\n"
    return script


@contextmanager
def _lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".eda.lock").open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another EDA process holds {directory}") from exc
        yield


def _job(directory: str | Path, specification: dict, commands: list[list[str]],
         script: str, output_names: Sequence[str], timeout: float, resume: bool, filelists=None) -> dict:
    directory = Path(directory).resolve()
    if timeout <= 0:
        raise ValueError("EDA timeout must be positive")
    filelists = filelists or {}
    identity = _digest({"version": EDA_VERSION, "specification": specification, "frontend_filelists": filelists,
                        "script": script, "commands": commands})
    with _lock(directory):
        destination = directory / "result.json"
        reservation = directory / "reservation.json"
        if destination.exists() and resume:
            result = json.loads(destination.read_text())
            if result.get("input_digest") != identity:
                raise ValueError(f"EDA inputs/tool/options changed: {directory}; use a separate output directory")
            for name, expected in result.get("output_sha256", {}).items():
                path = directory / name
                if not path.exists() or _sha(path) != expected:
                    raise ValueError(f"EDA cached artifact changed or disappeared: {path}")
            return {**result, "reused": True, "new_tool_invocations": 0}
        if reservation.exists() and not destination.exists():
            raise RuntimeError(f"Interrupted EDA job at {directory}; its outcome/cost is unknown. Preserve it and use a separate output directory.")
        (directory / "script.ys").write_text(script)
        for name, contents in filelists.items():
            (directory / name).write_text(contents)
        _json(reservation, {"input_digest": identity, "status": "reserved", "specification": specification})
        log_path = directory / "tool.log"
        started = time.monotonic()
        code, timed_out, invoked = 0, False, 0
        with log_path.open("w") as log:
            for command in commands:
                invoked += 1
                log.write("COMMAND " + json.dumps(command) + "\n")
                log.flush()
                process = subprocess.Popen(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                try:
                    code = process.wait(timeout=max(.01, timeout - (time.monotonic() - started)))
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    code = process.wait()
                    timed_out = True
                if code or timed_out:
                    break
        status = "timeout" if timed_out else "complete" if code == 0 else "failed"
        missing = [name for name in output_names if not (directory / name).is_file()]
        if status == "complete" and missing:
            status = "failed"
        artifacts = ["script.ys", "tool.log"] + list(filelists) + [name for name in output_names if (directory / name).is_file()]
        result = {"protocol": EDA_VERSION, "status": status, "input_digest": identity,
                  "specification": specification, "run_dir": str(directory),
                  "log_path": str(log_path), "returncode": code, "timed_out": timed_out,
                  "missing_outputs": missing, "elapsed_seconds": time.monotonic() - started,
                  "tool_invocations": invoked, "new_tool_invocations": invoked, "reused": False,
                  "output_sha256": {name: _sha(directory / name) for name in artifacts}}
        _json(destination, result)
        reservation.unlink(missing_ok=True)
        return result


def _run_yosys(run_dir, specification, script, outputs, timeout, resume, toolchain, filelists=None):
    directory = Path(run_dir).resolve()
    command = [toolchain["tools"]["yosys"], "-Q", "-T", "-s", str(directory / "script.ys")]
    return _job(directory, specification, [command], script, outputs, timeout, resume, filelists)


def _finish(result: dict, **updates) -> dict:
    result.update(updates)
    result["job_id"] = result["input_digest"]
    result["new_tool_calls"] = result["new_tool_invocations"]
    result["tool_calls"] = result["tool_invocations"]
    result["tool_call_scope"] = "EDA job subprocesses; lightweight cached tool-version discovery probes are not synthesis, solver or simulation evaluations"
    if not result["reused"]:
        _json(Path(result["run_dir"]) / "result.json", result)
    return result


def elaborate_rtl(files, top: str, run_dir, *, include_dirs=(), defines=(), parameters=None,
                  frontend="slang", timeout=120, resume=True, tool_root=None) -> dict:
    """Retain module hierarchy, cell semantics, parameters and source locations."""
    toolchain = _require(tool_root)
    source = _sources(files, include_dirs)
    spec = {"kind": "elaboration", "source": source, "top": top, "defines": list(defines),
            "parameters": parameters or {}, "frontend": frontend, "toolchain": toolchain}
    filelists = {}
    script = (_read(files, top, include_dirs, defines, parameters, frontend, filelists=filelists) +
              f"hierarchy -check -top {_identifier(top)}\nproc\nopt_clean\ncheck -assert\n"
              "write_json hierarchy.json\nwrite_verilog -noattr elaborated.v\n")
    result = _run_yosys(run_dir, spec, script, ["hierarchy.json", "elaborated.v"], timeout, resume, toolchain, filelists)
    root = Path(result["run_dir"])
    return _finish(result, hierarchical_json=str(root / "hierarchy.json"), netlist_json=str(root / "hierarchy.json"),
                  rtl_path=str(root / "elaborated.v"),
                  interpretation="Successful parsing/elaboration only; not a functional, performance or physical validation claim.")


def export_rtl(netlist_json, top: str, run_dir, *, timeout=120, resume=True, tool_root=None) -> dict:
    """Export model-edited Yosys JSON through an independent HDL tool."""
    _validate_json_ports(netlist_json)
    toolchain = _require(tool_root)
    spec = {"kind": "json_to_rtl", "source": _sources([netlist_json]), "top": top, "toolchain": toolchain}
    script = (f"read_json {_quote(Path(netlist_json).resolve())}\nhierarchy -check -top {_identifier(top)}\n"
              "proc\nopt_clean\ncheck -assert\nwrite_verilog -noattr candidate.v\nwrite_json exported.json\n")
    result = _run_yosys(run_dir, spec, script, ["candidate.v", "exported.json"], timeout, resume, toolchain)
    return _finish(result, rtl_path=str(Path(result["run_dir"]) / "candidate.v"),
                  netlist_json=str(Path(result["run_dir"]) / "exported.json"))


def synthesize_rtl(files, top: str, run_dir, *, include_dirs=(), defines=(), parameters=None,
                   frontend="slang", liberty=None, netlist_json=None,
                   timeout=180, resume=True, tool_root=None) -> dict:
    """Map the same RTL under explicitly shared technology and tool settings.

    No estimated latency, power, or manufactured-chip performance is invented.
    With no Liberty file, only technology-independent cell/resource counts are
    reported. Cell area with a library is a synthesis estimate, not chip area.
    """
    if netlist_json:
        _validate_json_ports(netlist_json)
    toolchain = _require(tool_root)
    inputs = [netlist_json] if netlist_json else list(files or [])
    if liberty:
        inputs.append(liberty)
    source = _sources(inputs, include_dirs)
    spec = {"kind": "synthesis", "source": source, "top": top, "defines": list(defines),
            "parameters": parameters or {}, "frontend": frontend, "liberty": str(Path(liberty).resolve()) if liberty else None,
            "netlist_json": str(Path(netlist_json).resolve()) if netlist_json else None,
            "toolchain": toolchain, "constraints": "Yosys default synthesis; ABC delay optimization with supplied Liberty, no physical routing"}
    filelists = {}
    script = (f"read_json {_quote(Path(netlist_json).resolve())}\n" if netlist_json else
              _read(files, top, include_dirs, defines, parameters, frontend, filelists=filelists))
    script += f"hierarchy -check -top {_identifier(top)}\nsynth -top {top} -flatten -noabc\ndelete t:$scopeinfo\n"
    if liberty:
        lib = _quote(Path(liberty).resolve())
        script += f"dfflibmap -liberty {lib}\nabc -liberty {lib}\nclean\ntee -o statistics.json stat -json -liberty {lib}\n"
    else:
        script += "abc -g simple\nclean\ntee -o statistics.json stat -json\n"
    script += "write_verilog -noattr mapped.v\nwrite_json mapped.json\n"
    result = _run_yosys(run_dir, spec, script, ["statistics.json", "mapped.v", "mapped.json"], timeout, resume, toolchain, filelists)
    root = Path(result["run_dir"])
    metrics = {"cell_count": None, "cell_area_library_units": None, "critical_path_ns": None,
               "power_watts": None, "workload_latency_cycles": None}
    if result["status"] == "complete":
        stats = json.loads((root / "statistics.json").read_text())
        design = stats.get("design") or stats.get("modules", {}).get("\\" + top) or stats.get("modules", {}).get(top) or {}
        metrics.update(cell_count=design.get("num_cells"), wire_bits=design.get("num_wire_bits"),
                       cell_area_library_units=design.get("area") if liberty else None,
                       cell_types=design.get("num_cells_by_type", {}))
    return _finish(result, metrics=metrics, mapped_verilog=str(root / "mapped.v"), mapped_json=str(root / "mapped.json"),
                  stats_json=str(root / "statistics.json"), label_quality_tier="eda_synthesis_estimate",
                  limitations=["Cell area excludes floorplan, placement, routing, clock tree and parasitics.",
                               "Critical-path timing, power and workload latency are not inferred from cell counts.",
                               "A generic/open cell library is not evidence of fabricated silicon."])


def verify_equivalence(reference_files=None, reference_top=None, candidate_files=None,
                       candidate_top=None, run_dir=None, *, reference_json=None, candidate_json=None,
                       include_dirs=(), defines=(), parameters=None, frontend="slang",
                       timeout=120, resume=True, tool_root=None) -> dict:
    """SAT proof for all defined inputs of a combinational reference/candidate.

    Sequential/blackbox/unsupported designs remain unproven. No bounded test or
    unproven induction step is relabeled a complete equivalence proof.
    """
    if run_dir is None:
        raise ValueError("run_dir is required")
    reference_top, candidate_top = _identifier(reference_top), _identifier(candidate_top)
    for path in (reference_json, candidate_json):
        if path is not None:
            _validate_json_ports(path)
    toolchain = _require(tool_root)
    ref_inputs = [reference_json] if reference_json else list(reference_files or [])
    cand_inputs = [candidate_json] if candidate_json else list(candidate_files or [])
    if not ref_inputs or not cand_inputs:
        raise ValueError("Both reference and candidate RTL/JSON inputs are required")
    spec = {"kind": "combinational_equivalence", "reference": _sources(ref_inputs, include_dirs),
            "candidate": _sources(cand_inputs, include_dirs), "reference_top": reference_top,
            "candidate_top": candidate_top, "defines": list(defines), "parameters": parameters or {},
            "toolchain": toolchain, "proof_scope": "All defined primary inputs, two-state combinational SAT; no sequential/reset/workload proof"}
    script = ""
    filelists = {}
    for label, inputs, top, is_json in (("gold", ref_inputs, reference_top, reference_json is not None),
                                       ("gate", cand_inputs, candidate_top, candidate_json is not None)):
        script += "design -reset\n"
        script += (f"read_json {_quote(Path(inputs[0]).resolve())}\n" if is_json else
                   _read(inputs, top, include_dirs, defines, parameters, frontend, filelists=filelists))
        script += f"hierarchy -check -top {top}\nproc\nflatten\nmemory_map\nopt_clean\ncheck -assert\n"
        script += f"rename {top} {label}\ndesign -stash {label}\n"
    script += ("design -reset\ndesign -copy-from gold gold\ndesign -copy-from gate gate\n"
               "miter -equiv -flatten gold gate miter\nhierarchy -top miter\nopt_clean\n"
               "write_json miter.json\nsat -verify -prove trigger 0 -set-def-inputs -show-inputs -show-outputs -dump_json counterexample.json\n")
    # A counterexample is expected only when the proof fails, so it is not a
    # mandatory success artifact. The complete miter remains inspectable.
    result = _run_yosys(run_dir, spec, script, ["miter.json"], timeout, resume, toolchain, filelists)
    root = Path(result["run_dir"])
    log = (root / "tool.log").read_text()
    passed = result["status"] == "complete" and "SAT proof finished - no model found: SUCCESS!" in log
    counterexample = root / "counterexample.json"
    disproved = (counterexample.exists() and "proof did fail" in log)
    if counterexample.exists():
        result["output_sha256"]["counterexample.json"] = _sha(counterexample)
    return _finish(result, equivalent=True if passed else False if disproved else None,
                  proof_status="proven" if passed else "disproven" if disproved else "not_proven",
                  counterexample_path=str(counterexample) if counterexample.exists() else None,
                  proof_scope=spec["proof_scope"])


def simulate_iverilog(files, top: str, run_dir, *, include_dirs=(), defines=(),
                      expected_marker: str | None = None, timeout=120, resume=True, tool_root=None) -> dict:
    """Run an explicit HDL testbench; finite simulation never becomes a proof."""
    toolchain = _require(tool_root)
    compiler, runtime = (toolchain["tools"].get(name) for name in ("iverilog", "vvp"))
    if not compiler or not runtime:
        raise RuntimeError("Icarus Verilog and vvp are required for simulation")
    source = _sources(files, include_dirs)
    spec = {"kind": "simulation", "source": source, "top": _identifier(top),
            "defines": list(defines), "expected_marker": expected_marker, "toolchain": toolchain,
            "claim": "Finite testbench execution only; not formal equivalence or physical validation"}
    root = Path(run_dir).resolve()
    command = [compiler, "-g2012", "-s", top, "-o", str(root / "simulation.vvp")]
    for directory in include_dirs:
        command.extend(["-I", str(Path(directory).resolve())])
    command.extend("-D" + define for define in defines)
    command.extend(str(Path(path).resolve()) for path in files)
    result = _job(root, spec, [command, [runtime, str(root / "simulation.vvp")]],
                  "# Icarus simulation; exact argv retained in result/log.\n", ["simulation.vvp"], timeout, resume)
    log = Path(result["log_path"]).read_text()
    # Only the simulator output can satisfy a testbench marker, not a source
    # filename or compiler diagnostic that happens to contain the same words.
    runtime_output = log.rsplit("COMMAND ", 1)[-1].partition("\n")[2]
    marker_found = any(line.strip() == expected_marker for line in runtime_output.splitlines()) if expected_marker else None
    return _finish(result, expected_marker_found=marker_found,
                  simulation_passed=result["status"] == "complete" and (marker_found if expected_marker else True),
                  validation_scope=spec["claim"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="Explicitly install the pinned official macOS arm64 tool bundle locally")
    parser.add_argument("--audit-installation", action="store_true", help="Offline check of installed bytes against the pinned official archive")
    parser.add_argument("--destination", help="Local tool directory; defaults to the repository .tools directory")
    arguments = parser.parse_args()
    result = (bootstrap_toolchain(arguments.destination) if arguments.bootstrap else
              audit_toolchain_installation(arguments.destination) if arguments.audit_installation else discover_toolchain())
    print(json.dumps({key: value for key, value in result.items() if key != "files"}, indent=2))
