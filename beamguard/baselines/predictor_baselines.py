from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


PREDICTOR_BASELINE_NAMES = [
    'last_beam_persistence',
    'power_only_mlp',
    'gps_power_gru',
    'gps_power_lstm',
    'sensor_only_temporal_cnn',
    'transformer_hybrid',
]


def predictor_baseline_names() -> List[str]:
    return list(PREDICTOR_BASELINE_NAMES)


def _circular_distance(idx: torch.Tensor, center: torch.Tensor, num_beams: int) -> torch.Tensor:
    d = (idx[None, :] - center[:, None]).abs()
    return torch.minimum(d, num_beams - d)


class BaselinePredictorBase(nn.Module):
    def __init__(self, num_beams: int, horizon: int) -> None:
        super().__init__()
        self.num_beams = int(num_beams)
        self.horizon = int(horizon)

    def predict(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        was_training = self.training
        self.eval()
        out = self.forward(batch)
        probs = torch.softmax(out['beam_logits'], dim=-1)
        if was_training:
            self.train()
        return {'beam_logits': out['beam_logits'], 'beam_probs': probs, 'power_pred': out['power_pred']}

    def compute_loss(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], power_loss_weight: float = 1.0) -> Dict[str, torch.Tensor]:
        beam_logits = outputs['beam_logits']
        power_pred = outputs['power_pred']
        target_beams = batch['beam_future']
        target_power = batch['power_future']
        ce = F.cross_entropy(beam_logits.reshape(-1, self.num_beams), target_beams.reshape(-1))
        power = F.smooth_l1_loss(power_pred, target_power)
        loss = ce + float(power_loss_weight) * power
        return {'loss': loss, 'ce': ce.detach(), 'power': power.detach()}


class LastBeamPersistence(BaselinePredictorBase):
    def __init__(self, num_beams: int, horizon: int, sigma: float = 1.5) -> None:
        super().__init__(num_beams=num_beams, horizon=horizon)
        self.sigma = float(sigma)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        best_beam_hist = batch['best_beam_hist']  # [B,H]
        bsz = best_beam_hist.size(0)
        device = best_beam_hist.device
        last_beam = best_beam_hist[:, -1]
        idx = torch.arange(self.num_beams, device=device, dtype=torch.float32)
        dist = _circular_distance(idx, last_beam.float(), self.num_beams)
        logits_1 = -(dist ** 2) / (2.0 * self.sigma * self.sigma)
        beam_logits = logits_1[:, None, :].repeat(1, self.horizon, 1)

        if 'power_hist' in batch:
            last_power = batch['power_hist'][:, -1, :]
            power_pred = last_power[:, None, :].repeat(1, self.horizon, 1)
        else:
            power_pred = torch.softmax(beam_logits, dim=-1)
        return {'beam_logits': beam_logits, 'power_pred': power_pred}


class PowerOnlyMLP(BaselinePredictorBase):
    def __init__(self, num_beams: int, history: int, horizon: int, hidden_dim: int = 256, use_mask: bool = False) -> None:
        super().__init__(num_beams=num_beams, horizon=horizon)
        in_dim = history * num_beams * (2 if use_mask else 1)
        self.use_mask = bool(use_mask)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.beam_head = nn.Linear(hidden_dim, horizon * num_beams)
        self.power_head = nn.Linear(hidden_dim, horizon * num_beams)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        x = batch['power_hist']
        if self.use_mask and 'power_hist_mask' in batch:
            x = torch.cat([x, batch['power_hist_mask'].float()], dim=-1)
        x = x.reshape(x.size(0), -1)
        h = self.net(x)
        beam_logits = self.beam_head(h).reshape(x.size(0), self.horizon, self.num_beams)
        power_pred = self.power_head(h).reshape(x.size(0), self.horizon, self.num_beams)
        return {'beam_logits': beam_logits, 'power_pred': power_pred}


class GPSPowerRNN(BaselinePredictorBase):
    def __init__(
        self,
        num_beams: int,
        history: int,
        horizon: int,
        gps_dim: int,
        hidden_dim: int = 128,
        rnn_type: str = 'gru',
        use_mask: bool = False,
    ) -> None:
        super().__init__(num_beams=num_beams, horizon=horizon)
        self.use_mask = bool(use_mask)
        in_dim = gps_dim + num_beams + (num_beams if use_mask else 0)
        if rnn_type.lower() == 'lstm':
            self.rnn = nn.LSTM(input_size=in_dim, hidden_size=hidden_dim, batch_first=True)
        else:
            self.rnn = nn.GRU(input_size=in_dim, hidden_size=hidden_dim, batch_first=True)
        self.rnn_type = rnn_type.lower()
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.beam_head = nn.Linear(hidden_dim, horizon * num_beams)
        self.power_head = nn.Linear(hidden_dim, horizon * num_beams)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        feats = [batch['gps_hist'], batch['power_hist']]
        if self.use_mask and 'power_hist_mask' in batch:
            feats.append(batch['power_hist_mask'].float())
        x = torch.cat(feats, dim=-1)
        out, hidden = self.rnn(x)
        if self.rnn_type == 'lstm':
            hidden = hidden[0]
        h = self.head(hidden[-1])
        beam_logits = self.beam_head(h).reshape(x.size(0), self.horizon, self.num_beams)
        power_pred = self.power_head(h).reshape(x.size(0), self.horizon, self.num_beams)
        return {'beam_logits': beam_logits, 'power_pred': power_pred}


class _SpatialFeat(nn.Module):
    def __init__(self, in_ch: int, out_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 8, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, out_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SensorOnlyTemporalCNN(BaselinePredictorBase):
    def __init__(self, num_beams: int, history: int, horizon: int, gps_dim: int, radar_channels: int, lidar_channels: int, hidden_dim: int = 128) -> None:
        super().__init__(num_beams=num_beams, horizon=horizon)
        self.image_enc = _SpatialFeat(3, 16)
        self.radar_enc = _SpatialFeat(radar_channels, 16)
        self.lidar_enc = _SpatialFeat(lidar_channels, 16)
        self.gps_enc = nn.Sequential(nn.Linear(gps_dim, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU())
        feat_dim = 16 * 4
        self.temporal = nn.Sequential(
            nn.Conv1d(feat_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.beam_head = nn.Linear(hidden_dim, horizon * num_beams)
        self.power_head = nn.Linear(hidden_dim, horizon * num_beams)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        img = batch['image_hist']
        radar = batch['radar_hist']
        lidar = batch['lidar_hist']
        gps = batch['gps_hist']
        B, H = img.shape[0], img.shape[1]
        img_f = self.image_enc(img.reshape(B * H, *img.shape[2:])).reshape(B, H, -1)
        radar_f = self.radar_enc(radar.reshape(B * H, *radar.shape[2:])).reshape(B, H, -1)
        lidar_f = self.lidar_enc(lidar.reshape(B * H, *lidar.shape[2:])).reshape(B, H, -1)
        gps_f = self.gps_enc(gps.reshape(B * H, -1)).reshape(B, H, -1)
        feats = torch.cat([img_f, radar_f, lidar_f, gps_f], dim=-1)  # [B,H,F]
        h = self.temporal(feats.transpose(1, 2))[:, :, -1]
        h = self.head(h)
        beam_logits = self.beam_head(h).reshape(B, self.horizon, self.num_beams)
        power_pred = self.power_head(h).reshape(B, self.horizon, self.num_beams)
        return {'beam_logits': beam_logits, 'power_pred': power_pred}


def build_baseline_predictor(name: str, cfg: Dict) -> BaselinePredictorBase:
    name = name.lower()
    num_beams = int(cfg['num_beams'])
    history = int(cfg['history'])
    horizon = int(cfg['horizon'])
    gps_dim = int(cfg.get('gps_dim', 4))
    radar_channels = int(cfg.get('radar_channels', 1))
    lidar_channels = int(cfg.get('lidar_channels', 1))
    use_mask = bool(cfg.get('use_power_observation_mask', False))

    if name == 'last_beam_persistence':
        return LastBeamPersistence(num_beams=num_beams, horizon=horizon)
    if name == 'power_only_mlp':
        return PowerOnlyMLP(num_beams=num_beams, history=history, horizon=horizon, use_mask=use_mask)
    if name == 'gps_power_gru':
        return GPSPowerRNN(num_beams=num_beams, history=history, horizon=horizon, gps_dim=gps_dim, rnn_type='gru', use_mask=use_mask)
    if name == 'gps_power_lstm':
        return GPSPowerRNN(num_beams=num_beams, history=history, horizon=horizon, gps_dim=gps_dim, rnn_type='lstm', use_mask=use_mask)
    if name == 'sensor_only_temporal_cnn':
        return SensorOnlyTemporalCNN(num_beams=num_beams, history=history, horizon=horizon, gps_dim=gps_dim, radar_channels=radar_channels, lidar_channels=lidar_channels)
    raise ValueError(f'Unsupported baseline predictor: {name}')
