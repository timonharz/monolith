import json
import hashlib
import io
from pathlib import Path
import tarfile

import pytest

from monolith import real_eda


@pytest.fixture
def tools_available():
    toolchain = real_eda.discover_toolchain()
    if not toolchain["available"]:
        pytest.skip("Optional native OSS CAD Suite not installed")
    return toolchain


@pytest.fixture
def design(tmp_path):
    path = tmp_path / "authentic-shaped fixture with spaces.sv"
    path.write_text("""module leaf #(parameter W=4)(input [W-1:0] a,b, output [W-1:0] y);
      assign y = a+b;
    endmodule
    module example #(parameter W=4)(input [W-1:0] a,b, output [W-1:0] y);
      leaf #(.W(W)) u(.a(a),.b(b),.y(y));
    endmodule
    """)
    return path


def test_hierarchical_parameterized_roundtrip_and_real_sat(tools_available, design, tmp_path):
    result = real_eda.elaborate_rtl([design], "example", tmp_path / "elaboration", parameters={"W": 8})
    assert result["status"] == "complete", Path(result["log_path"]).read_text()
    netlist = json.loads(Path(result["netlist_json"]).read_text())
    assert len(netlist["modules"]) >= 2
    assert len(netlist["modules"]["example"]["ports"]["a"]["bits"]) == 8
    proof = real_eda.verify_equivalence([design], "example", None, "example", tmp_path / "proof",
                                        candidate_json=result["netlist_json"], parameters={"W": 8})
    assert proof["equivalent"] is True, Path(proof["log_path"]).read_text()
    assert proof["proof_status"] == "proven"
    assert json.loads((tmp_path / "proof/result.json").read_text())["equivalent"] is True


def test_deliberately_wrong_logic_gets_counterexample(tools_available, tmp_path):
    gold, gate = tmp_path / "gold.v", tmp_path / "gate.v"
    gold.write_text("module ref(input [3:0] a,b,output [3:0] y); assign y=a+b; endmodule")
    gate.write_text("module candidate(input [3:0] a,b,output [3:0] y); assign y=a-b; endmodule")
    result = real_eda.verify_equivalence([gold], "ref", [gate], "candidate", tmp_path / "proof", frontend="verilog")
    assert result["equivalent"] is False, Path(result["log_path"]).read_text()
    assert result["proof_status"] == "disproven"
    assert Path(result["counterexample_path"]).is_file()


def test_json_output_edit_must_match_netname_and_wrong_edit_is_disproven(tools_available, tmp_path):
    source = tmp_path / "reference.v"
    source.write_text("module example(input a, output y); assign y=a; endmodule")
    original = real_eda.elaborate_rtl([source], "example", tmp_path / "elaborate")
    data = json.loads(Path(original["netlist_json"]).read_text())
    module = data["modules"]["example"]
    # Deliberately drive the candidate output with zero. The conflicting port
    # and netname used to let read_json silently retain the original connection.
    module["ports"]["y"]["bits"] = ["0"]
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="port/netname bit mismatch"):
        real_eda.verify_equivalence([source], "example", None, "example", tmp_path / "ambiguous",
                                    candidate_json=candidate)
    assert not (tmp_path / "ambiguous").exists()
    module["netnames"]["y"]["bits"] = ["0"]
    candidate.write_text(json.dumps(data))
    result = real_eda.verify_equivalence([source], "example", None, "example", tmp_path / "wrong",
                                         candidate_json=candidate)
    assert result["proof_status"] == "disproven"
    assert result["equivalent"] is False


def test_sequential_logic_is_not_mislabeled_as_combinational_proof(tools_available, tmp_path):
    source = tmp_path / "register.v"
    source.write_text("module example(input clk,d,output reg q); always @(posedge clk) q<=d; endmodule")
    result = real_eda.verify_equivalence([source], "example", [source], "example", tmp_path / "proof")
    assert result["equivalent"] is None
    assert result["proof_status"] == "not_proven"
    assert "DFF" in Path(result["log_path"]).read_text().upper()


def test_completed_job_reuses_outputs_and_source_change_rejects(tools_available, design, tmp_path, monkeypatch):
    first = real_eda.elaborate_rtl([design], "example", tmp_path / "job")
    assert first["status"] == "complete"
    def forbidden(*args, **kwargs):
        raise AssertionError("completed EDA evaluation repeated")
    monkeypatch.setattr(real_eda.subprocess, "Popen", forbidden)
    second = real_eda.elaborate_rtl([design], "example", tmp_path / "job")
    assert second["reused"] and second["new_tool_calls"] == 0
    design.write_text(design.read_text() + "\n// changed source\n")
    with pytest.raises(ValueError, match="inputs/tool/options changed"):
        real_eda.elaborate_rtl([design], "example", tmp_path / "job")


def test_generic_synthesis_does_not_invent_physical_measurements(tools_available, design, tmp_path):
    result = real_eda.synthesize_rtl([design], "example", tmp_path / "synth")
    assert result["status"] == "complete", Path(result["log_path"]).read_text()
    assert result["metrics"]["cell_count"] > 0
    for key in ("cell_area_library_units", "critical_path_ns", "power_watts", "workload_latency_cycles"):
        assert result["metrics"][key] is None
    assert "$scopeinfo" not in result["metrics"]["cell_types"]


def test_nangate_mapping_records_area_and_technology_digest(tools_available, design, tmp_path):
    liberty = real_eda.REPOSITORY / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
    if not liberty.exists():
        pytest.skip("Optional pinned open cell library not installed")
    result = real_eda.synthesize_rtl([design], "example", tmp_path / "synth", liberty=liberty)
    assert result["status"] == "complete", Path(result["log_path"]).read_text()
    assert result["metrics"]["cell_area_library_units"] > 0
    assert str(liberty) in result["specification"]["source"]["dependency_sha256"]
    assert result["metrics"]["critical_path_ns"] is None


def test_actual_simulator_requires_success_marker_and_nonzero_exit_fails(tools_available, tmp_path):
    source = tmp_path / "PASS_filename_is_not_evidence.v"
    source.write_text('module tb; initial begin $display("REAL_TEST_PASS"); $finish; end endmodule')
    good = real_eda.simulate_iverilog([source], "tb", tmp_path / "good", expected_marker="REAL_TEST_PASS")
    assert good["simulation_passed"] and good["new_tool_calls"] == 2
    bad = tmp_path / "bad.v"
    bad.write_text('module tb; initial begin $display("REAL_TEST_PASS"); $fatal(1,"wrong"); end endmodule')
    failed = real_eda.simulate_iverilog([bad], "tb", tmp_path / "bad", expected_marker="REAL_TEST_PASS")
    assert not failed["simulation_passed"]
    quiet = tmp_path / "REAL_TEST_PASS.v"
    quiet.write_text('module tb; initial $finish; endmodule')
    missing = real_eda.simulate_iverilog([quiet], "tb", tmp_path / "quiet", expected_marker="REAL_TEST_PASS")
    assert not missing["simulation_passed"]


def test_interrupted_reservation_is_not_silently_replayed(tools_available, design, tmp_path):
    directory = tmp_path / "job"
    directory.mkdir()
    (directory / "reservation.json").write_text('{}')
    with pytest.raises(RuntimeError, match="outcome/cost is unknown"):
        real_eda.elaborate_rtl([design], "example", directory)


def test_command_identifier_rejects_script_injection():
    with pytest.raises(ValueError, match="identifier"):
        real_eda._identifier("top; shell echo wrong")


def test_offline_toolchain_audit_detects_changed_binary(tmp_path, monkeypatch):
    archive = tmp_path / "archives" / real_eda.OSS_ARCHIVE
    archive.parent.mkdir()
    name = "oss-cad-suite/libexec/yosys"
    payload = b"original executable bytes"
    with tarfile.open(archive, "w:gz") as stream:
        entry = tarfile.TarInfo(name)
        entry.size = len(payload)
        stream.addfile(entry, io.BytesIO(payload))
    monkeypatch.setattr(real_eda, "OSS_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    installed = tmp_path / "oss-cad-suite-20261101" / name
    installed.parent.mkdir(parents=True)
    installed.write_bytes(payload)
    assert real_eda.audit_toolchain_installation(tmp_path)["all_match"]
    installed.write_bytes(b"different executable bytes")
    result = real_eda.audit_toolchain_installation(tmp_path)
    assert not result["all_match"]
    assert result["mismatches"] == [name]
    assert result["eda_evaluation_calls"] == 0


def test_custom_tools_do_not_inherit_official_archive_provenance(tmp_path, monkeypatch):
    launcher = tmp_path / "bin/yosys"
    launcher.parent.mkdir()
    launcher.write_text("custom wrapper")
    monkeypatch.setattr(real_eda, "_version", lambda *args: "custom tool version")
    result = real_eda.discover_toolchain(tmp_path)
    assert result["available"]
    assert result["official_release"] is None
    assert result["official_archive_sha256"] is None
    assert result["manifest"] is None
