"""Strict accelerator selection for v1 neural training.

Automatic selection may choose an available accelerator, but never silently
falls back to CPU. CPU remains available only when the caller explicitly asks
for it, for controlled reproduction of historical CPU runs.
"""
from __future__ import annotations

import torch


def resolve_training_device(requested: str = "mps") -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            requested = "mps"
        elif torch.cuda.is_available():
            requested = "cuda"
        else:
            raise RuntimeError(
                "No supported accelerator is available. Automatic device selection "
                "does not fall back to CPU; pass --device cpu only for an intentional CPU run."
            )

    try:
        chosen = torch.device(requested)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"Unsupported training device: {requested!r}") from exc

    if chosen.type == "mps" and not torch.backends.mps.is_available():
        built = torch.backends.mps.is_built()
        raise RuntimeError(
            "MPS was requested, but PyTorch cannot access a supported Metal GPU "
            f"in this process (MPS built={built}, available=False). Refusing to "
            "fall back to CPU. Run with native Metal access or explicitly select CPU."
        )
    if chosen.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; refusing CPU fallback.")
    if chosen.type not in {"cpu", "mps", "cuda"}:
        raise ValueError(f"Unsupported training device type: {chosen.type!r}")
    return chosen
