from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import torch


def topk_accuracy(logits: torch.Tensor, target: torch.Tensor, ks: Sequence[int] = (1, 3, 5)) -> dict[int, float]:
    with torch.no_grad():
        max_k = max(ks)
        topk = logits.topk(max_k, dim=-1).indices
        target_exp = target.unsqueeze(-1)
        correct = topk.eq(target_exp)
        out = {}
        for k in ks:
            out[k] = float(correct[..., :k].any(dim=-1).float().mean().item())
        return out


def brier_score(probs: torch.Tensor, target: torch.Tensor) -> float:
    num_classes = probs.size(-1)
    one_hot = torch.nn.functional.one_hot(target, num_classes=num_classes).float()
    return float(((probs - one_hot) ** 2).sum(dim=-1).mean().item())


def expected_calibration_error(probs: torch.Tensor, target: torch.Tensor, n_bins: int = 15) -> float:
    conf, pred = probs.max(dim=-1)
    acc = pred.eq(target).float()
    bins = torch.linspace(0.0, 1.0, n_bins + 1, device=probs.device)
    ece = torch.tensor(0.0, device=probs.device)
    for i in range(n_bins):
        in_bin = (conf > bins[i]) & (conf <= bins[i + 1])
        if in_bin.any():
            ece = ece + torch.abs(acc[in_bin].mean() - conf[in_bin].mean()) * in_bin.float().mean()
    return float(ece.item())


def distance_based_accuracy(topk_idx: torch.Tensor, target: torch.Tensor, delta: float = 5.0) -> float:
    """
    Matches the normalized beam-index distance used in DeepSense beam-prediction challenge papers.
    `topk_idx`: [N,K]
    `target`:   [N]
    """
    target = target.unsqueeze(-1)
    dists = (topk_idx - target).abs().float()
    best_dist = dists.min(dim=-1).values
    score = 1.0 - torch.clamp(best_dist / delta, min=0.0, max=1.0)
    return float(score.mean().item())
