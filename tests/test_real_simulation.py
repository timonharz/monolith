"""Finite simulation accounting tests; fixture text is never training data."""
import json
from pathlib import Path

import pytest

from monolith.real_eda import discover_toolchain
from monolith.real_simulation import (
    known_answer_cases, parse_upstream_results, run_authentic_simulation,
)


SOURCE_FIXTURE = """
// Parser-only fixture, not an authentic training example.
k = 256'h1234;
p = 128'h12;
c = 128'h34;
ecb_mode_single_block_test(8'h01, AES_ENCIPHER, k, AES_128_BIT_KEY, p, c);
ecb_mode_single_block_test(8'h02, AES_DECIPHER, k, AES_128_BIT_KEY, c, p);
"""


def passing_output():
    return ("*** TC 1 ECB mode test started.\n*** TC 1 successful.\n"
            "*** TC 2 ECB mode test started.\n*** TC 2 successful.\n"
            "*** All 02 test cases completed successfully\n")


def test_vector_parser_preserves_128_bit_expected_comparisons():
    cases = known_answer_cases(SOURCE_FIXTURE)
    assert len(cases) == 2
    assert cases[0]["expected_output_hex"] == "0" * 30 + "34"
    assert cases[0]["expected_output_kind"] == "ciphertext"
    assert cases[1]["expected_output_kind"] == "plaintext"
    assert len(cases[0]["key_input_hex_256"]) == 64
    with pytest.raises(ValueError, match="unambiguous"):
        known_answer_cases("// ecb_mode_single_block_test(8'h01, AES_ENCIPHER, k, AES_128_BIT_KEY, p, c);")


def test_exit_zero_without_explicit_summary_and_case_results_is_not_success():
    parsed = parse_upstream_results("Everything fine\n", known_answer_cases(SOURCE_FIXTURE), execution_complete=True)
    assert not parsed["passed"]
    assert parsed["reported_error_counter"] is None
    assert not parsed["result_accounting_consistent"]


def test_explicit_error_counter_catches_wrong_outputs_with_exit_zero():
    output = passing_output().replace("*** TC 2 successful.", "*** ERROR: TC 2 NOT successful.")
    output = output.replace("*** All 02 test cases completed successfully",
                            "*** 02 tests completed - 01 test cases did not complete successfully.")
    parsed = parse_upstream_results(output, known_answer_cases(SOURCE_FIXTURE), execution_complete=True)
    assert not parsed["passed"]
    assert parsed["result_accounting_consistent"]
    assert parsed["reported_error_counter"] == 1
    assert parsed["passed_checks"] == parsed["failed_checks"] == 1


@pytest.mark.parametrize("change", [
    lambda x: x.replace("*** TC 2 successful.", "*** TC 1 successful."),
    lambda x: x.replace("*** All 02", "*** All 03"),
    lambda x: x + "*** All 02 test cases completed successfully\n",
    lambda x: x.replace("*** TC 2 ECB mode test started.\n", ""),
    lambda x: x + "ERROR: unrelated runtime fault\n",
])
def test_contradictory_or_incomplete_logs_are_rejected(change):
    parsed = parse_upstream_results(change(passing_output()), known_answer_cases(SOURCE_FIXTURE), execution_complete=True)
    assert not parsed["passed"]
    assert not parsed["result_accounting_consistent"]


def test_valid_case_counts_do_not_override_failed_execution_or_invent_cycles():
    cases = known_answer_cases(SOURCE_FIXTURE)
    parsed = parse_upstream_results(passing_output(), cases, execution_complete=False)
    assert not parsed["passed"]
    valid = parse_upstream_results("cycle: 0x00000010\n" + passing_output(), cases, execution_complete=True)
    assert valid["passed"]
    assert valid["reported_cycle_snapshots"] == [16]
    assert valid["workload_latency_cycles"] is None
    assert all(row["observed_output_hex"] is None for row in valid["checks"])


def test_real_upstream_aes_and_negative_control_resume_without_reexecution(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source_manifest = root / "runs/monolith-real-1/sources/manifest.json"
    toolchain = discover_toolchain()
    if not source_manifest.exists() or not toolchain["tools"].get("iverilog"):
        pytest.skip("Optional authentic source corpus and native Icarus are required")
    result = run_authentic_simulation(tmp_path, source_manifest)
    assert result["status"] == "complete"
    assert result["baseline"]["passed_checks"] == 40
    assert result["baseline"]["failed_checks"] == 0
    assert result["unique_known_answer_vectors"] == 20
    assert result["negative_control_detected"]
    assert result["negative_control"]["failed_checks"] == 40
    assert all(row["job"]["returncode"] == 0 for row in result["negative_control"]["benches"])
    assert not result["training_labels_added"]
    assert not result["physical_measurements"]
    assert result["new_tool_invocations"] == 8
    resumed = run_authentic_simulation(tmp_path, source_manifest)
    assert resumed["new_tool_invocations"] == 0
    assert resumed["baseline"]["passed"]
    validation = json.loads((tmp_path / "validation-sources/manifest.json").read_text())
    assert len(validation["files"]) == 3
    assert validation["authenticity"] == "authentic_upstream_testbench"
    forged = json.loads(source_manifest.read_text())
    aes = next(source for source in forged["sources"] if source["source_id"] == "aes")
    bench = next(row for row in aes["source_files"] if row["relative_path"] == "src/tb/tb_aes_core.v")
    bench["git_blob_sha1"] = "0" * 40
    with pytest.raises(ValueError, match="Authentic validation input changed"):
        run_authentic_simulation(tmp_path / "forged", forged)
