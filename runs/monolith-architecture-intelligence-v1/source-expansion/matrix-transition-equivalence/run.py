#!/usr/bin/env python3
"""Rebuild both N=4 transition systems and check their exhaustive case split."""

import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

from obligations import ENCODINGS, make_case
from transition import export_transition

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EDA = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin"
PARENT = HERE.parent / "bgordeev-matrix-comparison-requalification-v1/result.json"
PARENT_SHA = "772fca0fdff543aa38a26deb9292569fb64680d850380b00e56cdb72844b78f8"
TOPS = {"sequential": "sequential_matmul", "systolic": "matmul_controller"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(ref):
    path = ROOT / ref["path"]
    if digest(path) != ref["sha256"]:
        raise ValueError(f"Evidence changed: {path}")
    return path


def save(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")


def execute(cmd, folder, log, timeout):
    start = time.monotonic()
    with (folder / log).open("wb") as stream:
        try:
            ret = subprocess.run(cmd, cwd=folder, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
            status, code = ("finished" if ret.returncode == 0 else "tool_error"), ret.returncode
        except subprocess.TimeoutExpired:
            status, code = "timeout", None
    return {"command": [str(x) for x in cmd], "status": status, "exit_code": code,
            "elapsed_seconds": round(time.monotonic()-start, 3), "timeout_seconds": timeout,
            "log": log, "log_sha256": digest(folder / log)}


def prepare(folder, arch, parent):
    top = TOPS[arch]
    c = parent["candidates"][arch]
    sources = [checked(r) for r in c["source_files"]]
    liberty = checked(parent["technology"]["liberty"])
    netlist = checked(c["final_mapped_netlist"])
    flags = ["--top", top, "--keep-hierarchy", "-G", "ACC_WIDTH=32", "-G", "DATA_WIDTH=8",
             "-G", "MATRIX_SIZE=4", *map(str, sources)]
    (folder / "sources.f").write_text("".join(json.dumps(f) + "\n" for f in flags))
    front = {"gold": "read_slang -F sources.f",
             "gate": f'read_liberty -ignore_miss_func "{liberty}"\nread_verilog "{netlist}"'}
    info, shapes, unknown = {}, {}, {}
    for side, header in front.items():
        script = folder / f"{side}.ys"
        script.write_text(f"{header}\nhierarchy -check -top {top}\nproc\nflatten\nmemory_map\nopt\n"
                          f"dffunmap\nopt_clean\ncheck -assert\nwrite_json {side}-raw.json\n")
        res = execute([EDA / "yosys", "-s", script.name], folder, side + ".log", 90)
        if res["status"] != "finished":
            save(folder / "setup-error.json", res)
            raise RuntimeError(f"Elaboration failed: {folder}/{side}.log")
        raw, out = folder / f"{side}-raw.json", folder / f"{side}.json"
        shapes[side], unknown[side] = export_transition(raw, top, arch, side, out)
        info[side] = {"elaboration": res, "script_sha256": digest(script), "original_ir_sha256": digest(raw),
                      "edge_ir_sha256": digest(out), "fields": shapes[side],
                      "register_bits": sum(shapes[side].values()), "undefined_input_bits": unknown[side]}
    save(folder / "inputs.json", {"models": info, "sources": c["source_files"],
                                 "final_map": c["final_mapped_netlist"], "liberty": parent["technology"]["liberty"]})
    return shapes, unknown


def solve(folder, case, hdl, limit):
    out = folder / case
    out.mkdir()
    (out / "case.sv").write_text(hdl)
    script = ("read_json ../gold.json\nread_json ../gate.json\nread_verilog -sv case.sv\n"
              "hierarchy -check -top check_case\nsynth -top check_case -flatten -noabc\n"
              "check -assert\naigmap\nopt_clean\nwrite_aiger -symbols check.aig\n")
    (out / "case.ys").write_text(script)
    build = execute([EDA / "yosys", "-s", "case.ys"], out, "build.log", 90)
    res = {"case": case, "build": build, "case_sha256": digest(out / "case.sv"),
           "script_sha256": digest(out / "case.ys"), "status": build["status"]}
    if build["status"] == "finished":
        aig = out / "check.aig"
        with aig.open("rb") as f:
            kind, _, inputs, latches, outputs, gates = f.readline().decode().split()[:6]
        width = int(re.search(r"output \[(\d+):0\] bad", hdl)[1]) + 1
        if kind != "aig" or int(latches) or int(outputs) != width:
            raise ValueError("AIG shape differs from full combinational obligation")
        res.update(aig_sha256=digest(aig), inputs=int(inputs), violation_outputs=width, and_nodes=int(gates))
        proof = execute([EDA / "yosys-abc", "-c",
                         "read_aiger check.aig; &get; &cec -m; write_cex -a witness.aiw"],
                        out, "solver.log", limit)
        log = (out / "solver.log").read_text()
        status = proof["status"]
        if status == "finished":
            if re.search(r"Networks are equivalent\b|Miter is constant 0\b", log, re.I):
                status = "proved"
            elif re.search(r"Networks are NOT EQUIVALENT\b|Miter is not equivalent", log, re.I):
                status = "counterexample"
            else:
                status = "undecided"
        res.update(proof=proof, status=status)
        if (out / "witness.aiw").is_file():
            res["witness_sha256"] = digest(out / "witness.aiw")
    save(out / "result.json", res)
    print(folder.name, case, res["status"], flush=True)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new, empty result location")
    p.add_argument("--timeout", type=int, default=45)
    args = p.parse_args()
    if args.timeout <= 0 or digest(PARENT) != PARENT_SHA:
        raise ValueError("Invalid budget or changed frozen comparison")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    parent = json.loads(PARENT.read_text())
    report = {"parent_sha256": PARENT_SHA, "tool_hashes": {n: digest(EDA / n) for n in ("yosys", "yosys-abc")},
              "driver_hashes": {n: digest(HERE/n) for n in ("run.py", "transition.py", "obligations.py")},
              "reset_scope": "active low sampled at clock edges; independent power-up data",
              "timeout_per_abc_case_seconds": args.timeout, "architectures": {}}
    for arch, enc in ENCODINGS.items():
        folder = out / arch
        folder.mkdir()
        shapes, unknown = prepare(folder, arch, parent)
        cases = {}
        for phase in ["reset", *range(len(enc)), "output_mutation"]:
            mutant = phase == "output_mutation"
            num = len(enc)-1 if mutant else phase
            name = "state_" + str(phase) if isinstance(phase, int) else phase
            res = solve(folder, name, make_case(arch, num, shapes, unknown, mutant), args.timeout)
            cases[name] = {"status": res["status"], "receipt_sha256": digest(folder/name/"result.json")}
        report["architectures"][arch] = {"inputs_sha256": digest(folder/"inputs.json"), "cases": cases,
            "mapping_proved": all(r["status"] == ("counterexample" if n=="output_mutation" else "proved")
                                  for n, r in cases.items())}
        save(out / "result.json", report)


if __name__ == "__main__":
    main()
