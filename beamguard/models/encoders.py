from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
try:
    from torchvision.models import ResNet18_Weights, resnet18
except Exception:  # pragma: no cover
    ResNet18_Weights = None  # type: ignore[assignment]
    resnet18 = None  # type: ignore[assignment]


class SmallConvBackbone(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.out_dim = 128

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x)
        return y.flatten(1)


def _make_backbone(in_channels: int, pretrained: bool = True) -> nn.Module:
    if resnet18 is None:
        return SmallConvBackbone(in_channels=in_channels)
    try:
        weights = ResNet18_Weights.DEFAULT if (pretrained and ResNet18_Weights is not None) else None
        model = resnet18(weights=weights)
        conv1 = model.conv1
        if conv1.in_channels != in_channels:
            new_conv = nn.Conv2d(
                in_channels,
                conv1.out_channels,
                kernel_size=conv1.kernel_size,
                stride=conv1.stride,
                padding=conv1.padding,
                bias=False,
            )
            with torch.no_grad():
                mean_weight = conv1.weight.mean(dim=1, keepdim=True)
                new_conv.weight.copy_(mean_weight.repeat(1, in_channels, 1, 1) / float(in_channels))
            model.conv1 = new_conv
        model.fc = nn.Identity()
        model.out_dim = 512  # type: ignore[attr-defined]
        return model
    except Exception:
        return SmallConvBackbone(in_channels=in_channels)


class ImageEncoder(nn.Module):
    def __init__(self, d_model: int = 256, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = _make_backbone(3, pretrained=pretrained)
        self.proj = nn.Linear(getattr(self.backbone, "out_dim", 512), d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone(x))


class MapEncoder(nn.Module):
    def __init__(self, in_channels: int, d_model: int = 256, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = _make_backbone(in_channels, pretrained=pretrained)
        self.proj = nn.Linear(getattr(self.backbone, "out_dim", 512), d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone(x))


class VectorEncoder(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        hidden = max(128, 2 * d_model)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass(frozen=True)
class EncoderConfig:
    d_model: int = 256
    gps_dim: int = 4
    power_dim: int = 64
    radar_channels: int = 1
    lidar_channels: int = 1
    pretrained_backbones: bool = True
    use_power_observation_mask: bool = False


class MultimodalEncoderBank(nn.Module):
    def __init__(self, cfg: EncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.image = ImageEncoder(d_model=cfg.d_model, pretrained=cfg.pretrained_backbones)
        self.radar = MapEncoder(cfg.radar_channels, d_model=cfg.d_model, pretrained=cfg.pretrained_backbones)
        self.lidar = MapEncoder(cfg.lidar_channels, d_model=cfg.d_model, pretrained=cfg.pretrained_backbones)
        self.gps = VectorEncoder(cfg.gps_dim, d_model=cfg.d_model)
        power_in_dim = cfg.power_dim * (2 if cfg.use_power_observation_mask else 1)
        self.power = VectorEncoder(power_in_dim, d_model=cfg.d_model)

    def forward_step(self, batch: Dict[str, torch.Tensor], step: int) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        if "image_hist" in batch:
            out["image"] = self.image(batch["image_hist"][:, step])
        if "radar_hist" in batch:
            out["radar"] = self.radar(batch["radar_hist"][:, step])
        if "lidar_hist" in batch:
            out["lidar"] = self.lidar(batch["lidar_hist"][:, step])
        if "gps_hist" in batch:
            out["gps"] = self.gps(batch["gps_hist"][:, step])
        if "power_hist" in batch:
            power_step = batch["power_hist"][:, step]
            if self.cfg.use_power_observation_mask:
                mask_step = batch.get("power_hist_mask")
                if mask_step is None:
                    mask = torch.ones_like(power_step)
                else:
                    mask = mask_step[:, step]
                power_step = torch.cat([power_step, mask], dim=-1)
            out["power"] = self.power(power_step)
        return out
