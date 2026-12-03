#!/usr/bin/env python3
"""Version and bounded-prove a one-output repair of pinned Anthony MAC RTL."""

from __future__ import annotations

import json
import subprocess
import time

from run_source_pilot import ANTHONY_BASE, ROOT, RUN, TOOL_ROOT, pin, ref, save, sha


def main() -> None:
    pin()
    if json.loads((RUN / "candidates/anthony/source-to-spec-v1/result.json").read_text())["status"] != "pass":
        raise ValueError("Original Anthony source proof is required")
    source = ANTHONY_BASE / "src/mac.sv"
    original = source.read_text()
    if original.count("module mac\n") != 1 or original.count("endmodule") != 1 or \
       "assign accum_valid_o" in original:
        raise ValueError("Original MAC source structure changed")
    out = RUN / "candidates/anthony/output-repair-v1"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite repair attempt: {out}")
    out.mkdir(parents=True)
    patched_text = original.replace("endmodule", "assign accum_valid_o = a_valid_o & b_valid_o;\n\nendmodule", 1)
    patched = out / "mac_repaired.sv"
    patched.write_text(patched_text)
    if patched_text.replace("assign accum_valid_o = a_valid_o & b_valid_o;\n\n", "", 1) != original:
        raise AssertionError("Repair changed more than one output assignment")
    gold_named = out / "mac_original_named.sv"
    gate_named = out / "mac_repaired_named.sv"
    gold_named.write_text(original.replace("module mac\n", "module mac_original\n", 1))
    gate_named.write_text(patched_text.replace("module mac\n", "module mac_repaired\n", 1))
    script = out / "proof.ys"
    script.write_text("\n".join([
        "read_slang -top mac_output_repair_equiv " + " ".join(map(str, (gold_named, gate_named, RUN / "repair_equiv.sv"))),
        "hierarchy -check -top mac_output_repair_equiv",
        "prep -top mac_output_repair_equiv -flatten", "memory_map", "async2sync", "opt", "chformal -lower",
        "sat -seq 16 -set-init-zero -set reset_i 0 -set-at 1 reset_i 1 -prove-asserts -verify",
        "stat", "",
    ]))
    started = time.monotonic()
    try:
        proc = subprocess.run([str(TOOL_ROOT / "yosys"), "-Q", "-T", "-s", str(script)],
                              cwd=out, capture_output=True, text=True, timeout=180)
        stdout, stderr, code = proc.stdout, proc.stderr, proc.returncode
        status = "pass" if code == 0 and "SUCCESS!" in stdout else "fail"
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        code, status = None, "timeout"
    (out / "yosys.log").write_text(stdout + stderr)
    receipt = {"schema_version": "monolith-anthony-mac-unused-output-repair-v1",
               "status": status, "returncode": code,
               "scope": "Only previously undriven accum_valid_o is assigned. All other top-level original outputs are compared to an unchanged original copy under arbitrary 8-bit operands and control patterns for 16 reset-initialized cycles. This is bounded equivalence, not an unbounded claim.",
               "original_source": ref(source), "repaired_source": ref(patched),
               "gold_named_source": ref(gold_named), "gate_named_source": ref(gate_named),
               "miter": ref(RUN / "repair_equiv.sv"), "proof_script": ref(script),
               "proof_log": ref(out / "yosys.log"),
               "elapsed_seconds": round(time.monotonic() - started, 3), "log_tail": (stdout + stderr)[-1000:]}
    save(out / "result.json", receipt)
    print(json.dumps({k: receipt[k] for k in ("status", "elapsed_seconds", "returncode", "log_tail")}))


if __name__ == "__main__":
    main()
