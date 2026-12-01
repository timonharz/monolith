"""Untrained-neural control creation without altering the v0 model architecture.

The untrained control uses the same input scaling fitted on training records.
It performs no optimizer updates and never invokes a learned performance guide.
Sharing conditioning statistics controls feature scale, not learned graph weights;
this limited data exposure is recorded explicitly in the checkpoint metadata.
"""
from __future__ import annotations

import copy
import hashlib
import os
from pathlib import Path
import random
import tempfile
from typing import Any

import numpy as np
import torch

from .learning import load_model, parameter_count
from .model import GraphVAE, ModelConfig


def _rng_snapshot() -> dict[str, Any]:
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch": torch.get_rng_state()}
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def _rng_restore(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "mps" in state:
        torch.mps.set_rng_state(state["mps"])


def _atomic_checkpoint(saved: dict, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    os.close(handle)
    try:
        torch.save(saved, temporary)
        # Synchronize complete payload before exposing it as a resumable result.
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def create_untrained_checkpoint(trained_checkpoint: str | Path, output_path: str | Path,
                                seed: int) -> dict:
    """Create or safely reuse a zero-update checkpoint with fresh initial weights.

    Architecture, vocabulary, schema and *training-only* normalizers match the
    source. A matching existing output is reused. A changed source/seed is an
    error rather than an overwrite, protecting reproducible resumed experiments.
    No v0 artifact is modified. Global RNG states are restored on every exit.
    """
    source, destination = Path(trained_checkpoint).resolve(), Path(output_path).resolve()
    if source == destination:
        raise ValueError("Untrained control output must differ from its trained checkpoint")
    if not source.is_file():
        raise FileNotFoundError(f"Trained checkpoint missing: {source}")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("Untrained initialization seed must be a nonnegative integer")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    prior_rng = _rng_snapshot()
    try:
        if destination.exists():
            _, saved = load_model(destination, "cpu")
            control = saved.get("untrained_control", {})
            if (saved.get("control") != "untrained" or
                    control.get("source_checkpoint_sha256") != source_hash or
                    control.get("initialization_seed") != seed or
                    saved.get("epoch") != 0 or saved.get("gradient_updates") != 0):
                raise ValueError("Existing untrained checkpoint does not match the requested source and seed")
            return {"checkpoint": str(destination), "seed": seed, "reused": True,
                    "parameter_count": saved["parameter_count"], "gradient_updates": 0,
                    "source_checkpoint_sha256": source_hash,
                    "checkpoint_sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}

        # Validation uses the ordinary loader so old checkpoints retain exactly
        # the same schema/vocabulary compatibility rules as every trained model.
        _, source_saved = load_model(source, "cpu")
        condition_stats = source_saved.get("normalizers", {}).get("condition", {})
        target_stats = source_saved.get("normalizers", {}).get("target", {})
        if condition_stats.get("fit_split") != "train" or target_stats.get("fit_split") != "train":
            raise ValueError("Untrained control requires normalizers fitted only on the training split")
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
        vocab = source_saved["vocabularies"]
        model = GraphVAE(ModelConfig(**source_saved["model_config"]),
                         vocab["node_types"], vocab["attributes"]).to(dtype=torch.float32)
        saved = copy.deepcopy(source_saved)
        saved.update({"state_dict": model.state_dict(), "optimizer_state": None,
                      "history": [], "epoch": 0, "seed": seed, "gradient_updates": 0,
                      "elapsed_training_seconds": 0.0,
                      "parameter_count": parameter_count(model), "device": "cpu",
                      "control": "untrained", "trained": False})
        # A zero-update control is intentionally not an optimizer-resume point.
        saved["training"] = {"optimizer": None, "gradient_updates": 0,
                             "purpose": "untrained decoder control; prediction guidance disabled"}
        saved["rng_state"] = _rng_snapshot()
        saved["rng_state"]["loader"] = torch.Generator().manual_seed(seed).get_state()
        saved["untrained_control"] = {
            "source_checkpoint": str(source), "source_checkpoint_sha256": source_hash,
            "initialization_seed": seed, "gradient_updates": 0,
            "shared_conditioning_statistics": "Condition normalization fitted on training split only; no graph weights transferred",
            "target_normalization": "Copied only for checkpoint compatibility; unused when predict=False",
            "performance_guidance": False,
        }
        _atomic_checkpoint(saved, destination)
        return {"checkpoint": str(destination), "seed": seed, "reused": False,
                "parameter_count": saved["parameter_count"], "gradient_updates": 0,
                "source_checkpoint_sha256": source_hash,
                "checkpoint_sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}
    finally:
        _rng_restore(prior_rng)
