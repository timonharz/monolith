"""Strict v1 accelerator-selection behavior for neural training."""
from pathlib import Path
import sys

import pytest
import torch

TRAINING = (Path(__file__).resolve().parents[1] /
            "runs/monolith-architecture-intelligence-v1/training")
sys.path.insert(0, str(TRAINING))
from runtime_device import resolve_training_device  # noqa: E402
import train_source_performance_head  # noqa: E402


def test_mps_request_fails_instead_of_falling_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Refusing to fall back to CPU"):
        resolve_training_device("mps")


def test_auto_fails_when_no_accelerator_is_available(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="does not fall back to CPU"):
        resolve_training_device("auto")


def test_cpu_is_available_only_as_an_explicit_choice():
    assert resolve_training_device("cpu").type == "cpu"


def test_source_performance_head_aborts_before_writing_output_without_mps(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    output_dir = tmp_path / "blocked-before-training"
    with pytest.raises(RuntimeError, match="Refusing to fall back to CPU"):
        train_source_performance_head.train(output_dir=output_dir)
    assert not output_dir.exists()
