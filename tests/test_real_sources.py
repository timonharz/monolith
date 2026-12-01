"""Acquisition integrity tests; mock bytes below never enter a research corpus."""
import hashlib
import json
from pathlib import Path

import pytest

import monolith.real_sources as sources


def test_catalog_uses_four_fixed_parents_and_retains_licenses():
    catalog = sources.source_catalog()
    assert set(catalog) == {"ibex", "picorv32", "serv", "aes"}
    for info in catalog.values():
        assert len(info["commit"]) == 40
        assert all(path in info["files"] for path in info["license_paths"])
        assert all(len(blob) == 40 for blob in info["files"].values())
    catalog["ibex"]["files"].clear()
    assert sources.source_catalog()["ibex"]["files"]


def test_download_checks_git_blob_and_records_sha256(tmp_path):
    payload = b"unit test bytes only\n"
    record = sources._acquire_file(tmp_path, "rtl/example.v", "https://example.invalid/pinned",
                                   sources._blob_hash(payload), allow_download=True,
                                   fetch=lambda _: payload)
    assert Path(record["path"]).read_bytes() == payload
    assert record["sha256"] == hashlib.sha256(payload).hexdigest()
    assert record["relative_path"] == "rtl/example.v"
    again = sources._acquire_file(tmp_path, "rtl/example.v", record["source_url"],
                                  record["git_blob_sha1"], allow_download=False)
    assert again == record


def test_bad_download_is_not_committed_and_changed_cache_is_not_overwritten(tmp_path):
    expected = sources._blob_hash(b"original")
    with pytest.raises(ValueError, match="pinned Git blob"):
        sources._acquire_file(tmp_path, "a.v", "https://example.invalid", expected,
                              allow_download=True, fetch=lambda _: b"wrong")
    assert not (tmp_path / "a.v").exists()
    (tmp_path / "a.v").write_bytes(b"edited")
    with pytest.raises(ValueError, match="Existing source differs"):
        sources._acquire_file(tmp_path, "a.v", "https://example.invalid", expected,
                              allow_download=True, fetch=lambda _: b"original")
    assert (tmp_path / "a.v").read_bytes() == b"edited"


@pytest.mark.parametrize("path", ["../escape", "/absolute", "rtl/../../escape", "rtl\\escape", "."])
def test_source_paths_cannot_escape_project(tmp_path, path):
    with pytest.raises(ValueError, match="inside its project"):
        sources._destination(tmp_path, path)


def test_source_and_run_symlinks_cannot_escape(tmp_path):
    project = tmp_path / "project"
    outside = tmp_path / "outside"
    project.mkdir()
    outside.mkdir()
    (project / "rtl").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        sources._destination(project, "rtl/a.v")
    run = tmp_path / "run"
    run.mkdir()
    (run / "sources").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        sources.acquire_sources(run, allow_download=False)


def test_manifest_resume_is_stable_and_does_not_inflate_parent_count(tmp_path, monkeypatch):
    # A deliberately minimal mocked repository, isolated under pytest tmp_path.
    payloads = {"picorv32.v": b"unit test fixture, not authentic corpus\n",
                "COPYING": b"test-only mocked license\n"}
    monkeypatch.setattr(sources, "PROJECTS", {"picorv32": sources.PROJECTS["picorv32"]})
    monkeypatch.setattr(sources, "PINNED_FILES", {"picorv32": {
        name: sources._blob_hash(value) for name, value in payloads.items()}})
    project = tmp_path / "sources" / "picorv32"
    project.mkdir(parents=True)
    for name, value in payloads.items():
        (project / name).write_bytes(value)
    manifest = sources.acquire_sources(tmp_path, ["picorv32"], allow_download=False)
    saved = Path(manifest["manifest_path"])
    before = saved.read_bytes()
    assert sources.acquire_sources(tmp_path, ["picorv32"], allow_download=False) == manifest
    assert saved.read_bytes() == before
    assert manifest["source_count"] == manifest["independent_parent_design_count"] == 1
    assert manifest["module_top_count"] == 7
    assert {d["split_group"] for d in manifest["designs"]} == {"picorv32"}
    assert not manifest["measurement_labels"]
    assert all(not d["augmentation"] for d in manifest["designs"])
    modified = json.loads(before)
    modified["designs"][0]["parameters"] = {"invented": 1}
    saved.write_text(json.dumps(modified))
    with pytest.raises(ValueError, match="metadata changed"):
        sources.acquire_sources(tmp_path, ["picorv32"], allow_download=False)


def test_missing_cache_has_explicit_offline_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="requires network access"):
        sources._acquire_file(tmp_path, "a.v", "https://example.invalid", "0" * 40,
                              allow_download=False)


def test_serv_ram_configuration_is_traced_to_parent_defaults():
    # Use catalog paths only; no network or downloaded corpus is required.
    fields = ["source_id", "parent_design", "family", "split_group", "repo_url",
              "repository_url", "commit", "license", "license_spdx", "license_files",
              "authenticity", "authentic_source", "augmentation", "quality_tier", "evidence_tier"]
    source = dict.fromkeys(fields, "fixture")
    source["source_root"] = "/test-only/serv"
    files = {name: {"path": "/test-only/serv/" + name}
             for name in sources.PINNED_FILES["serv"]}
    designs = sources._designs("serv", source, files)
    ram = next(d for d in designs if d["top"] == "serv_rf_ram")
    assert ram["parameters"] == {"width": 2, "csr_regs": 4}
    assert "serv_rf_top.v" in ram["configuration_origin"]
    assert all(d["parameters"] == {} for d in designs if d is not ram)
