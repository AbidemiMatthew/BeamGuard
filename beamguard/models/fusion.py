from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        self.pos_embed = nn.Embedding(max_len, d_model)

    def forward(self, length: int, device: torch.device) -> torch.Tensor:
        positions = torch.arange(length, device=device)
        return self.pos_embed(positions)


@dataclass(frozen=True)
class FusionConfig:
    d_model: int = 256
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.1
    modality_names: Tuple[str, ...] = ("image", "radar", "lidar", "gps", "power")


class ModalityFusionTransformer(nn.Module):
    """
    Token-based fusion over modalities available at one time step.
    Missing modalities are simply omitted from the token list.
    """

    def __init__(self, cfg: FusionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.modality_embed = nn.ParameterDict(
            {name: nn.Parameter(torch.randn(cfg.d_model) * 0.02) for name in cfg.modality_names}
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.num_heads,
            dim_feedforward=4 * cfg.d_model,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.num_layers)
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, step_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        if not step_features:
            raise ValueError("step_features must contain at least one modality.")

        batch_size = next(iter(step_features.values())).shape[0]
        device = next(iter(step_features.values())).device

        tokens: List[torch.Tensor] = [self.cls_token.expand(batch_size, -1, -1)]
        for name, feat in step_features.items():
            if feat.ndim != 2:
                raise ValueError(f"Expected feature tensor [B,d] for {name}, got {feat.shape}")
            tok = feat + self.modality_embed[name].unsqueeze(0)
            tokens.append(tok.unsqueeze(1))
        x = torch.cat(tokens, dim=1)
        x = self.encoder(x)
        return self.norm(x[:, 0])


class TemporalHistoryEncoder(nn.Module):
    def __init__(self, d_model: int = 256, num_heads: int = 4, num_layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.pos = PositionalEncoding(d_model=d_model, max_len=64)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,H,d]
        bsz, seq_len, d_model = x.shape
        x = x + self.pos(seq_len, x.device).unsqueeze(0)
        return self.norm(self.encoder(x))
