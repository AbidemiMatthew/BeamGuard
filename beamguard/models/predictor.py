from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import EncoderConfig, MultimodalEncoderBank
from .fusion import FusionConfig, ModalityFusionTransformer, TemporalHistoryEncoder


@dataclass(frozen=True)
class PredictorConfig:
    num_beams: int = 64
    history: int = 8
    horizon: int = 5
    d_model: int = 256
    gps_dim: int = 4
    radar_channels: int = 1
    lidar_channels: int = 1
    num_heads: int = 4
    num_layers_fusion: int = 2
    num_layers_history: int = 2
    num_layers_decoder: int = 2
    dropout: float = 0.1
    pretrained_backbones: bool = True
    power_loss_weight: float = 1.0
    dist_loss_weight: float = 0.25
    dist_sigma: float = 2.0
    use_power_observation_mask: bool = False


class MultiStepLabelSmoothingLoss(nn.Module):
    def __init__(self, num_beams: int, sigma: float = 2.0) -> None:
        super().__init__()
        self.num_beams = num_beams
        self.sigma = sigma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bsz, horizon, num_beams = logits.shape
        device = logits.device
        beam_positions = torch.arange(num_beams, device=device).float().view(1, 1, -1)
        target_pos = target.float().unsqueeze(-1)
        dist = torch.exp(-0.5 * ((beam_positions - target_pos) / self.sigma) ** 2)
        dist = dist / dist.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        log_probs = F.log_softmax(logits, dim=-1)
        return -(dist * log_probs).sum(dim=-1).mean()


class MultimodalAutoregressiveForecaster(nn.Module):
    def __init__(self, cfg: PredictorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder_bank = MultimodalEncoderBank(
            EncoderConfig(
                d_model=cfg.d_model,
                gps_dim=cfg.gps_dim,
                power_dim=cfg.num_beams,
                radar_channels=cfg.radar_channels,
                lidar_channels=cfg.lidar_channels,
                pretrained_backbones=cfg.pretrained_backbones,
                use_power_observation_mask=cfg.use_power_observation_mask,
            )
        )
        self.fusion = ModalityFusionTransformer(
            FusionConfig(
                d_model=cfg.d_model,
                num_heads=cfg.num_heads,
                num_layers=cfg.num_layers_fusion,
                dropout=cfg.dropout,
            )
        )
        self.history_encoder = TemporalHistoryEncoder(
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            num_layers=cfg.num_layers_history,
            dropout=cfg.dropout,
        )
        self.beam_embed = nn.Embedding(cfg.num_beams + 1, cfg.d_model)
        self.future_pos = nn.Embedding(cfg.horizon + 1, cfg.d_model)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.num_heads,
            dim_feedforward=4 * cfg.d_model,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=False,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.num_layers_decoder)
        self.decoder_norm = nn.LayerNorm(cfg.d_model)
        self.beam_head = nn.Linear(cfg.d_model, cfg.num_beams)
        self.power_head = nn.Linear(cfg.d_model, cfg.num_beams)
        self.distance_loss = MultiStepLabelSmoothingLoss(num_beams=cfg.num_beams, sigma=cfg.dist_sigma)

    def encode_history(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        steps = []
        for step in range(self.cfg.history):
            step_feats = self.encoder_bank.forward_step(batch, step)
            step_repr = self.fusion(step_feats)
            steps.append(step_repr.unsqueeze(1))
        history = torch.cat(steps, dim=1)
        return self.history_encoder(history)

    def _decode(self, memory: torch.Tensor, future_beams: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = memory.size(0)
        device = memory.device
        sos_id = self.cfg.num_beams
        generated = [torch.full((batch_size,), sos_id, dtype=torch.long, device=device)]
        beam_logits_steps = []
        power_steps = []
        for t in range(self.cfg.horizon):
            tokens = torch.stack(generated, dim=1)
            dec_in = self.beam_embed(tokens)
            dec_in = dec_in + self.future_pos(torch.arange(dec_in.size(1), device=device)).unsqueeze(0)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(dec_in.size(1), device=device)
            hidden = self.decoder(dec_in, memory, tgt_mask=tgt_mask)
            hidden_last = self.decoder_norm(hidden[:, -1])
            beam_logits = self.beam_head(hidden_last)
            power_pred = self.power_head(hidden_last)
            beam_logits_steps.append(beam_logits.unsqueeze(1))
            power_steps.append(power_pred.unsqueeze(1))
            next_token = future_beams[:, t] if (future_beams is not None and self.training) else beam_logits.argmax(dim=-1)
            generated.append(next_token)
        return torch.cat(beam_logits_steps, dim=1), torch.cat(power_steps, dim=1)

    def forward(self, batch: Dict[str, torch.Tensor], future_beams: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        memory = self.encode_history(batch)
        beam_logits, power_pred = self._decode(memory=memory, future_beams=future_beams)
        return {"beam_logits": beam_logits, "power_pred": power_pred, "memory": memory}

    def loss(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        beam_logits = outputs["beam_logits"]
        power_pred = outputs["power_pred"]
        target_beams = batch["beam_future"]
        target_power = batch["power_future"]
        ce = F.cross_entropy(beam_logits.reshape(-1, self.cfg.num_beams), target_beams.reshape(-1))
        dist = self.distance_loss(beam_logits, target_beams)
        power = F.smooth_l1_loss(power_pred, target_power)
        total = ce + self.cfg.dist_loss_weight * dist + self.cfg.power_loss_weight * power
        return {"loss": total, "ce": ce.detach(), "dist": dist.detach(), "power": power.detach()}

    @torch.no_grad()
    def predict(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        was_training = self.training
        self.eval()
        out = self.forward(batch, future_beams=None)
        probs = torch.softmax(out["beam_logits"], dim=-1)
        if was_training:
            self.train()
        return {"beam_logits": out["beam_logits"], "beam_probs": probs, "power_pred": out["power_pred"], "memory": out["memory"]}
