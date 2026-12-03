#!/usr/bin/env python3
"""Freeze the four-cycle output-reaching mapping proof into a v2 receipt."""
from __future__ import annotations

import json
from pathlib import Path

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[3]
BASE = RUN / "result.json"
OUT = RUN / "result-v2.json"
PROOFS = {
    "alexdsp": RUN / "records/alexdsp/source-to-mapped-async2sync-v03/result.json",
    "picorv32": RUN / "records/picorv32/source-to-mapped-async2sync-v01/result.json",
}


def ref(path: Path) -> dict:
    import hashlib
    return {"path": str(path.resolve().relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite frozen qualification receipt: {OUT}")
    result = json.loads(BASE.read_text())
    if result.get("status") != "qualified":
        raise ValueError("Base campaign result is not qualified")
    history = []
    for candidate, proof_path in PROOFS.items():
        proof = json.loads(proof_path.read_text())
        if proof.get("status") != "pass":
            raise ValueError(f"Final mapping proof did not pass for {candidate}")
        if proof.get("sequence_depth") != (4 if candidate == "alexdsp" else 2):
            raise ValueError(f"Unexpected proof depth for {candidate}")
        result["candidates"][candidate]["source_to_mapped"] = {
            "status": "pass",
            "sequence_depth_cycles": proof["sequence_depth"],
            "receipt": ref(proof_path),
            "scope": proof["scope"],
        }
        history.append({"candidate": candidate, "status": "pass", "sequence_depth_cycles": proof["sequence_depth"],
                        "receipt": ref(proof_path)})
    result["result_revision"] = 2
    result["qualification_history"] = {
        "base_result": ref(BASE),
        "mapping_proofs": history,
        "excluded_attempts": [
            {"candidate": "alexdsp", "status": "timeout", "sequence_depth_cycles": 6,
             "receipt": ref(RUN / "records/alexdsp/source-to-mapped-async2sync-v1/result.json")},
            {"candidate": "alexdsp", "status": "failed_finite_simulation", "receipt": ref(RUN / "records/functional-simulation-v1/result.json")},
            {"candidate": "alexdsp", "status": "failed_finite_simulation", "receipt": ref(RUN / "records/functional-simulation-v02/result.json")},
        ],
        "claim_limit": "AlexDSP source-to-mapped SAT reaches the product response at four cycles; PicoRV32 is checked for two cycles. Both source RTL candidates pass 256 finite arithmetic transactions plus reset-abort flushing. No unbounded equivalence claim is made.",
    }
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "result": ref(OUT),
                      "alexdsp_mapping_depth": result["candidates"]["alexdsp"]["source_to_mapped"]["sequence_depth_cycles"],
                      "picorv32_mapping_depth": result["candidates"]["picorv32"]["source_to_mapped"]["sequence_depth_cycles"]}, indent=2))


if __name__ == "__main__":
    main()
