# Independent authentic AES workload validation

Real-1 executes unchanged upstream AES known-answer testbenches against the
original secworks RTL using native Icarus Verilog. This path does not use
Monolith's analytical simulator or compile baseline hardware through Yosys.
It checks functional encryption/decryption results independently of the model.

The executed baseline passed **40 of 40 checks**: 20 in `tb_aes_core`, and 20
through the `aes` register/bus interface in `tb_aes`. Both benches reuse the
same **20 distinct vectors**, with five encryption and five decryption cases
for each of AES-128 and AES-256. The full 128-bit output is compared against
the expected ciphertext or plaintext in each upstream test. The source cites
NIST SP 800-38A and FIPS-197 vectors. These are finite known-answer tests, not
an exhaustive proof of the cipher implementation.

The original [core testbench](https://github.com/secworks/aes/blob/80dc4718e1dcbbdb4b0dd1bdb393d8f7b98981dc/src/tb/tb_aes_core.v)
and [bus-interface testbench](https://github.com/secworks/aes/blob/80dc4718e1dcbbdb4b0dd1bdb393d8f7b98981dc/src/tb/tb_aes.v)
are pinned to the same commit as the corpus. Byte-verified validation copies
and the upstream BSD-2-Clause license live under `validation-sources/` with
URLs, Git blob IDs and SHA-256 hashes. The existing 82-file training source
manifest remains unchanged. Testbench vectors are not added as training data
or performance labels.

## Negative control and result accounting

A separately generated negative-control copy changes only the assignment to
`aes_core.result`, forcing the entire result to zero. It keeps the original
interface, internal state and ready behavior. Both unchanged upstream benches
execute all 20 cases and reject every result: **40 of 40 checks fail**. The
modified RTL is explicitly marked `generated_negative_control`, with mutation
provenance, and is excluded from training.

Both wrong-output simulations return process exit code zero because the
upstream benches print error counters and finish normally. Therefore the
Python harness requires all of the following for a passing baseline:

- Successful compilation and completed simulator execution.
- Exactly one upstream test-total/error-counter summary.
- Exactly the case IDs and total derived from the pinned testbench calls.
- Consistent individual success/failure lines and summary error count.
- Zero reported errors.

Missing, duplicate or contradictory case results fail closed. Expected values
are extracted from original literal assignments. Passing benches print only
success status, so `observed_output_hex` stays null rather than inventing a
printed ciphertext. The source's complete equality comparison supplies the
match evidence. Logs retain actual expected and observed values for failures.

## What was measured

The initial recorded baseline and negative-control runs used eight tool
invocations: four compilations and four simulator executions. Their combined
job wall time was approximately **1.71 seconds** on the local machine. This
measures tool execution cost, not hardware performance. Repeating the workflow
with unchanged inputs reuses the retained results and reports zero new tool
invocations; source/output hashes and recorded toolchain identity protect cached results.

The bus-interface bench prints diagnostic cycle-counter snapshots. These are
retained as snapshots. Neither upstream summary reports an isolated per-block
latency, so `workload_latency_cycles` remains null. No clock frequency,
throughput, chip power or silicon measurement is inferred from this test.

## Reproduction and optional generated candidates

From the repository root with the project environment and local OSS CAD Suite:

```bash
.venv/bin/python - <<'PY'
from monolith.real_simulation import run_authentic_simulation

result = run_authentic_simulation(
    "runs/monolith-real-1",
    "runs/monolith-real-1/sources/manifest.json",
)
print(result["status"], result["baseline"]["passed_checks"],
      result["negative_control_detected"], result["new_tool_invocations"])
PY
```

The machine-readable result is `simulation/summary.json`. Every bench record
contains parsed case metadata, counters, diagnostics and the independent EDA
job record; compiler/runtime commands and logs are retained in its directory.

`candidate_overrides` optionally accepts a list of dictionaries with
`candidate_id`, `provenance`, and either a complete `files` list or a
`replacements` mapping such as `{"aes_sbox.v": "/absolute/candidate.v"}`.
Candidates run through the identical original benches, receive separate
cached job directories and remain labeled model-generated. Inputs must retain
compatible module names/interfaces; these upstream benches also inspect some
internal signals. A successful finite test remains separate from formal
equivalence, synthesis quality and timing evidence. No generated candidate
is implicitly counted as validated just because the baseline passes.
