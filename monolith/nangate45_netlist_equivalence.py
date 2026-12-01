"""Boolean/sequential equivalence check for Nangate45 mapped netlists."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monolith.real_eda import discover_toolchain  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def yosys_quote(value: str | Path) -> str:
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def prove_equivalent(original: Path, repaired: Path, liberty: Path, output: Path,
                     *, top: str = "monolith_accelerator", timeout: int = 300) -> dict:
    for path in (original, repaired, liberty):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite equivalence run: {output}")
    output.mkdir(parents=True, exist_ok=False)
    texts = [original.read_text(), repaired.read_text()]
    renamed = []
    for body, name in zip(texts, ("monolith_gold", "monolith_gate")):
        pattern = re.compile(r"(?m)^(\s*module\s+)" + re.escape(top) + r"(?=\s*[\(#])")
        changed, count = pattern.subn(r"\g<1>" + name, body, count=1)
        if count != 1:
            raise ValueError(f"Could not rename mapped top {top} to {name}")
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
        "flatten\nproc\nopt\n"
        "sat -seq 2 -prove-asserts -set-init-zero -verify\n"
        "stat\n"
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
        "protocol": "monolith-nangate45-mapped-netlist-equivalence-v1",
        "status": status,
        "original_netlist": str(original.resolve()),
        "original_sha256": sha256(original),
        "repaired_netlist": str(repaired.resolve()),
        "repaired_sha256": sha256(repaired),
        "liberty": str(liberty.resolve()),
        "liberty_sha256": sha256(liberty),
        "yosys_script": str(script.resolve()),
        "yosys_script_sha256": sha256(script),
        "yosys_log": str(log.resolve()),
        "yosys_log_sha256": sha256(log) if log.exists() else None,
        "yosys_return_code": rc,
        "method": "Yosys output miter and sequential SAT with logic functions imported from the pinned Nangate45 Liberty; all top outputs are checked for two cycles with identical zero-initialized state.",
        "scope": "The original mapped netlist and post-map repaired netlist are compared; the only intended difference is added BUF_X1 cells and rewired fanout.",
    }
    (output / "result.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    if status != "pass":
        raise RuntimeError(f"Mapped-netlist equivalence failed; inspect {log}")
    return receipt


def prove_equivalent_async2sync(original: Path, repaired: Path, liberty: Path, output: Path,
                                *, top: str = "monolith_accelerator", timeout: int = 300,
                                seq_depth: int = 2,
                                protocol: str = "monolith-nangate45-async2sync-equivalence-v1") -> dict:
    """Compare two sequential netlists that contain asynchronous reset flops.

    Yosys' SAT engine cannot model native asynchronous FF cells directly. This
    uses the same explicit ``async2sync`` normalization used by the project's
    sequential-timing repair receipts, then proves all outputs for two cycles
    from the same zero-initialized state. Both inputs may be RTL or mapped
    Verilog, provided the top-level interface matches exactly.
    """
    for path in (original, repaired, liberty):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not isinstance(seq_depth, int) or seq_depth < 1:
        raise ValueError("seq_depth must be a positive integer")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite equivalence run: {output}")
    output.mkdir(parents=True, exist_ok=False)
    texts = [original.read_text(), repaired.read_text()]
    renamed = []
    for body, name in zip(texts, ("monolith_gold", "monolith_gate")):
        pattern = re.compile(r"(?m)^(\s*module\s+)" + re.escape(top) + r"(?=\s*[\(#])")
        changed, count = pattern.subn(r"\g<1>" + name, body, count=1)
        if count != 1:
            raise ValueError(f"Could not rename top {top} to {name} in {original if name == 'monolith_gold' else repaired}")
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
        f"sat -seq {seq_depth} -prove-asserts -set-init-zero -verify\n"
        "stat\n"
    )
    tool = discover_toolchain()["tools"]["yosys"]
    log = output / "yosys.log"
    started = __import__("time").monotonic()
    try:
        run = subprocess.run([tool, "-ql", str(log), str(script)], capture_output=True,
                             text=True, timeout=timeout)
        rc, stdout, stderr = run.returncode, run.stdout, run.stderr
    except subprocess.TimeoutExpired as exc:
        rc = None
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    elapsed = __import__("time").monotonic() - started
    (output / "stdout.log").write_text(stdout)
    (output / "stderr.log").write_text(stderr)
    status = "pass" if rc == 0 else "timeout" if rc is None else "fail"
    receipt = {
        "protocol": protocol,
        "status": status,
        "original_netlist": str(original.resolve()),
        "original_sha256": sha256(original),
        "repaired_netlist": str(repaired.resolve()),
        "repaired_sha256": sha256(repaired),
        "liberty": str(liberty.resolve()),
        "liberty_sha256": sha256(liberty),
        "yosys_script": str(script.resolve()),
        "yosys_script_sha256": sha256(script),
        "yosys_log": str(log.resolve()),
        "yosys_log_sha256": sha256(log) if log.exists() else None,
        "yosys_return_code": rc,
        "elapsed_seconds": elapsed,
        "method": f"Yosys output miter, async2sync normalization, and {seq_depth}-cycle SAT with zero initial state; Nangate45 cell functions are imported from the pinned Liberty.",
        "scope": f"The two sequential implementations are checked for matching top-level outputs for {seq_depth} cycles. Asynchronous reset controls are normalized to synchronous behavior for the SAT model; reset protocol behavior is separately exercised by finite RTL simulation.",
        "sequence_depth": seq_depth,
    }
    (output / "result.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    if status != "pass":
        raise RuntimeError(f"Async-reset sequential equivalence failed; inspect {log}")
    return receipt


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--repaired", type=Path, required=True)
    parser.add_argument("--liberty", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prove_equivalent(args.original, args.repaired, args.liberty, args.output),
                     indent=2, sort_keys=True))
