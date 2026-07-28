from __future__ import annotations

import torch


def resolve_device(requested: str = "auto") -> torch.device:
    req = (requested or "auto").lower()
    has_mps = bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()

    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    if req == "mps":
        if not has_mps:
            raise RuntimeError("MPS requested but not available.")
        return torch.device("mps")
    if req == "cpu":
        return torch.device("cpu")
    if req != "auto":
        raise ValueError(f"Unsupported device option: {requested}")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if has_mps:
        return torch.device("mps")
    return torch.device("cpu")
