from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemperatureScaler(nn.Module):
    """
    Single global temperature shared across horizons.
    Fit on a held-out calibration split using NLL.
    """

    def __init__(self, init_temp: float = 1.0) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(torch.log(torch.tensor([init_temp], dtype=torch.float32)))

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temp.exp().clamp(min=1e-3, max=100.0)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(self, logits: torch.Tensor, targets: torch.Tensor, max_iter: int = 100, lr: float = 0.05) -> float:
        self.train()
        opt = torch.optim.LBFGS([self.log_temp], lr=lr, max_iter=max_iter)

        def closure() -> torch.Tensor:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.forward(logits).reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
            return loss

        opt.step(closure)
        self.eval()
        return float(self.temperature.item())
