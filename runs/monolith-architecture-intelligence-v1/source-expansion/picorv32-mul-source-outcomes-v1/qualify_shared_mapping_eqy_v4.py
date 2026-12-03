#!/usr/bin/env python3
"""Audit the complete inductive EQY proof for the pinned PCPI shared multiplier."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[4]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
PROOF = TRACK / "source-expansion/picorv32-mul-source-outcomes-v1/source-to-mapped-eqy-v4"
WORK = PROOF / "work"
OUT = PROOF / "qualification-v1.json"
EXPECTED_TOP_OUTPUTS = {"pcpi_wr", "pcpi_rd", "pcpi_wait", "pcpi_ready"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def main() -> None:
    proof = json.loads((PROOF / "result.json").read_text())
    if proof["status"] != "pass" or proof["return_code"] != 0:
        raise ValueError("Every EQY proof partition must pass")
    for key in ("source_filelist", "mapped", "liberty", "config", "log", "frozen_prior_receipt"):
        item = proof[key]
        path = ROOT / item["path"]
        if sha(path) != item["sha256"]:
            raise ValueError(f"EQY input or log hash changed: {path}")
    prior = json.loads((ROOT / proof["frozen_prior_receipt"]["path"]).read_text())
    if (proof["source_filelist"]["sha256"] != prior["source_filelist_sha256"] or
            proof["mapped"]["sha256"] != prior["mapped_verilog_sha256"] or
            proof["liberty"]["sha256"] != prior["technology_library_sha256"]):
        raise ValueError("Inductive EQY proof did not use the frozen mapped design")
    config = (PROOF / "equivalence.eqy").read_text()
    if config.count("sim -clock clk -resetn resetn -n 1 -w") != 2:
        raise ValueError("Gold and gate must both start from an explicit reset edge")
    log = (WORK / "logfile.txt").read_text()
    if "Successfully proved designs equivalent" not in log or "DONE (PASS, rc=0)" not in log:
        raise ValueError("EQY top-level summary did not pass")
    targets = [line.split("/")[1] for line in (WORK / "summary_targets.list").read_text().splitlines()]
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("Missing or duplicate EQY proof partitions")
    partitions = []
    all_outputs: set[str] = set()
    for target in targets:
        base = WORK / "strategies" / target / "simple"
        status = (base / "status").read_text().strip()
        script = (base / "run.ys").read_text()
        run_log = (base / "run.log").read_text()
        partition = (WORK / "partitions" / (target + ".sv")).read_text()
        if status != "PASS" or "Induction step proven" not in run_log:
            raise ValueError(f"Inductive partition did not pass: {target}")
        commands = re.findall(r"(?m)^sat (.+)$", script)
        if len(commands) != 1 or not all(flag in commands[0] for flag in
                                          ("-tempinduct", "-set-assumes", "-prove-asserts", "-maxsteps 4")):
            raise ValueError(f"Partition was not a four-step temporal-induction proof: {target}")
        outputs = sorted(set(re.findall(r"__po_([A-Za-z0-9_]+)__gold", partition)))
        if not outputs:
            raise ValueError(f"Partition has no compared output: {target}")
        all_outputs.update(outputs)
        partitions.append({"partition": target, "status": status, "matched_outputs": outputs,
                           "proof_script": ref(base / "run.ys"), "proof_log": ref(base / "run.log")})
    if not EXPECTED_TOP_OUTPUTS.issubset(all_outputs):
        raise ValueError(f"PCPI interface output missing from inductive proof: {EXPECTED_TOP_OUTPUTS - all_outputs}")
    result = {
        "schema_version": "monolith-picorv32-shared-mul-mapping-qualification-v1",
        "status": "pass",
        "proof_scope": "Compositional source-to-final-mapped equivalence after one active-low reset edge, using temporal induction over every matched state and PCPI output partition. This proves cycle-level mapping fidelity under the synchronous clock/reset model; it does not prove the RTL meets the RV32M specification or asynchronous reset pulses between edges.",
        "proof_method": "EQY state matching and temporal induction with at most four induction steps per partition; the maxsteps value is an induction bound, not a transaction-response horizon.",
        "partition_count": len(partitions),
        "partition_pass_count": len(partitions),
        "top_outputs_checked": sorted(EXPECTED_TOP_OUTPUTS),
        "partitions": partitions,
        "source_filelist": proof["source_filelist"],
        "mapped": proof["mapped"],
        "liberty": proof["liberty"],
        "eqy_result": ref(PROOF / "result.json"),
        "eqy_config": proof["config"],
        "eqy_log": proof["log"],
        "frozen_two_cycle_receipt": proof["frozen_prior_receipt"],
        "claim_limit": "Functional correctness, transaction ordering, reset abort, latency and initiation interval are evidenced separately by the frozen finite workload receipts; this receipt covers source-to-mapped fidelity only.",
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/picorv32-mul-source-outcomes-v1/qualify_shared_mapping_eqy_v4.py",
    }
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if OUT.exists():
        if OUT.read_text() != payload:
            raise FileExistsError(f"Refusing to overwrite an existing proof qualification: {OUT}")
    else:
        OUT.write_text(payload)
    print(json.dumps({key: result[key] for key in
                      ("status", "partition_count", "partition_pass_count", "top_outputs_checked")}, indent=2))


if __name__ == "__main__":
    main()
