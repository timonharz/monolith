"""CLI integration and pre-training backend gate; no EDA or training here."""
import json
import pytest

from monolith.cli import build_parser
from monolith import architecture_pipeline as pipeline


def test_existing_and_new_cli_commands_keep_separate_defaults():
    parser = build_parser()
    for command, directory in (("train", "runs/monolith-v0"),
            ("validate-v0", "runs/monolith-v0.1"), ("real1-train", "runs/monolith-real-1"),
            ("train-architecture", "runs/monolith-v0.3")):
        args = parser.parse_args([command])
        assert str(args.run_dir) == directory
    args = parser.parse_args(["benchmark-architecture", "--budget", "6", "--seeds", "11", "23", "37", "--campaign", "main"])
    assert args.budget == 6 and args.seeds == [11, 23, 37] and args.campaign == "main"
    assert args.resume and args.baselines
    assert parser.parse_args(["verify-architecture", "--input", "/tmp/architecture.json"]).input.name == "architecture.json"


def test_failed_backend_gate_prevents_scientific_training(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("independent backend failed")
    monkeypatch.setattr(pipeline, "architecture_backend_smoke", fail)
    with pytest.raises(RuntimeError, match="independent backend failed"):
        pipeline.train_architectures(tmp_path, epochs=1, device="cpu")
    assert not (tmp_path / "architecture-checkpoints").exists()


def test_verify_requires_explicit_architecture_input(tmp_path):
    args = build_parser().parse_args(["verify-architecture", "--run-dir", str(tmp_path)])
    with pytest.raises(ValueError, match="--input"):
        pipeline.run_architecture_command(args)


def test_index_switch_does_not_mix_previous_campaign_evidence(tmp_path, monkeypatch):
    from monolith import cli
    monkeypatch.setattr(cli, "_runtime", lambda: {"test_only": True})
    (tmp_path / "architecture_index.json").write_text(json.dumps({
        "benchmark": {"status": "complete", "campaign_name": "old"},
        "sensitivity": {"campaign_name": "old"},
        "diagnostics": {"inspection": {"campaign_name": "old"}, "other": "retained"}}))
    result = pipeline.refresh_architecture_index(tmp_path, campaign_name="new")
    assert result["campaign_name"] == "new" and result["campaign_evidence_status"] == "missing_or_in_progress"
    assert "benchmark" not in result and "sensitivity" not in result
    assert result["diagnostics"] == {"other": "retained"}
