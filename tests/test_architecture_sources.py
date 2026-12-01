"""Pinned-source policy/integrity tests; mock bytes never enter training runs."""
import copy
import json
from pathlib import Path
import shutil

import pytest

import monolith.architecture_sources as sources
from monolith.real_eda import discover_toolchain
from monolith.real_sources import _blob_hash


def test_catalog_separates_three_admitted_families_from_two_external_references():
    catalog = sources.architecture_source_catalog()
    assert set(catalog) == {"tms_systolic", "voldemoriarty_matmul", "nvdla_cmac", "alexforencich_dsp", "bgordeev_int8_matmul"}
    assert {key for key, entry in catalog.items() if entry["training_eligible"]} == {
        "voldemoriarty_matmul", "nvdla_cmac", "alexforencich_dsp"}
    for entry in catalog.values():
        assert len(entry["commit"]) == 40
        assert all(path in entry["files"] for path in entry["license_paths"])
        assert all(len(blob) == 40 for blob in entry["files"].values())
    assert catalog["nvdla_cmac"]["license"] == "LicenseRef-NVIDIA-Open-NVDLA-1.0"
    assert "gemmini" not in catalog
    assert not catalog["bgordeev_int8_matmul"]["training_eligible"]
    assert not catalog["tms_systolic"]["training_eligible"]
    catalog["nvdla_cmac"]["files"].clear()
    assert sources.architecture_source_catalog()["nvdla_cmac"]["files"]


def fixture_catalog(monkeypatch, tmp_path):
    # Mock only acquisition plumbing. This temporary fixture is not hardware.
    payload = b"acquisition-unit-test-only\n"
    entry = {"repository": "invalid/test-only", "commit": "1" * 40, "directory": "fixture",
             "license": "test-only", "license_paths": ["LICENSE"], "scope": "unit test",
             "training_eligible": True, "admission_reason": "unit test fixture only",
             "authorship_evidence": "test fixture", "files": {"LICENSE": _blob_hash(payload)}}
    monkeypatch.setattr(sources, "CATALOG", {"fixture": entry})
    folder = tmp_path / "sources/fixture"
    folder.mkdir(parents=True)
    (folder / "LICENSE").write_bytes(payload)
    return entry, folder


def test_acquisition_fails_on_changed_bytes_and_never_silently_refreezes(tmp_path, monkeypatch):
    entry, folder = fixture_catalog(monkeypatch, tmp_path)
    manifest = sources.acquire_architecture_sources(tmp_path, allow_download=False)
    saved = Path(manifest["manifest_path"])
    before = saved.read_bytes()
    assert sources.acquire_architecture_sources(tmp_path, allow_download=False) == manifest
    assert saved.read_bytes() == before
    assert manifest["independent_source_families"] == 1
    assert manifest["measurement_labels"] == []
    assert manifest["sources"][0]["split_group"] == "fixture"
    (folder / "LICENSE").write_bytes(b"different")
    with pytest.raises(ValueError, match="pinned upstream bytes"):
        sources.acquire_architecture_sources(tmp_path, allow_download=False)
    assert saved.read_bytes() == before


def test_family_admission_revision_change_requires_another_run(tmp_path, monkeypatch):
    entry, _ = fixture_catalog(monkeypatch, tmp_path)
    sources.acquire_architecture_sources(tmp_path, allow_download=False)
    changed = copy.deepcopy(entry)
    changed["commit"] = "2" * 40
    monkeypatch.setattr(sources, "CATALOG", {"fixture": changed})
    with pytest.raises(ValueError, match="metadata changed"):
        sources.acquire_architecture_sources(tmp_path, allow_download=False)


def test_source_root_symlink_escape_is_rejected(tmp_path):
    run, outside = tmp_path / "run", tmp_path / "outside"
    run.mkdir()
    outside.mkdir()
    (run / "sources").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        sources.acquire_architecture_sources(run, allow_download=False)


def test_real_four_family_elaboration_and_resume(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    original = repository / "runs/monolith-v0.3/sources/manifest.json"
    if not original.exists() or not discover_toolchain()["available"]:
        pytest.skip("Optional authentic source corpus and native toolchain are required")
    manifest = json.loads(original.read_text())
    for source in manifest["sources"]:
        directory = sources.CATALOG[source["source_id"]]["directory"]
        for row in source["source_files"]:
            target = tmp_path / "sources" / directory / row["relative_path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(row["path"], target)
    result = sources.prepare_architecture_sources(tmp_path, allow_download=False)
    assert result["status"] == "complete"
    assert result["elaborated_source_families"] == 4
    assert result["elaborated_training_families"] == result["training_admitted_families"] == 3
    assert result["external_reference_families"] == 2
    assert result["elaborated_designs"] == 5
    assert result["new_tool_invocations"] == 5
    assert result["upstream_generator_build"]["new_preprocessor_invocations"] == 4
    nvdla = next(d for d in result["designs"] if d["source_id"] == "nvdla_cmac")
    raw = json.loads(Path(nvdla["hierarchical_json"]).read_text())
    cells = raw["modules"][nvdla["top"]]["cells"]
    multipliers = [c for c in cells.values() if c["type"] == "$mul"]
    assert len(multipliers) == 8
    assert sum(c["type"] == "$add" for c in cells.values()) == 7
    assert all(int(c["parameters"]["A_SIGNED"], 2) == 1 for c in multipliers)
    assert all(int(c["parameters"]["B_SIGNED"], 2) == 1 for c in multipliers)
    assert len(raw["modules"][nvdla["top"]]["ports"]["mac_out_data"]["bits"]) == 19
    assert all(d["labels"] == {} and not d["augmentation"] for d in result["designs"])
    assert not next(d for d in result["designs"] if d["source_id"] == "tms_systolic")["training_admitted"]
    assert result["fixed_research_split"]["validation"] == []
    resumed = sources.prepare_architecture_sources(tmp_path, allow_download=False)
    assert resumed["new_tool_invocations"] == 0
    assert resumed["upstream_generator_build"]["new_preprocessor_invocations"] == 0
    derived = Path(result["upstream_generator_build"]["rtl_path"])
    derived.write_text(derived.read_text() + "// changed after build\n")
    with pytest.raises(ValueError, match="derived build artifact changed"):
        sources.prepare_architecture_sources(tmp_path, allow_download=False)
