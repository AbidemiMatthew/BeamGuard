#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, Any

# Make repo imports work when called as scripts/foo.py
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from beamguard.data import WindowedForecastDataset, make_protocol_splits


def choose_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def flatten(prefix: str, obj: Any, out: Dict[str, Any]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            flatten(key, v, out)
    else:
        out[prefix] = obj


class GPSPowerTemporalCNN(nn.Module):
    """Temporal CNN baseline for GPS + mmWave power histories.

    Input per time step:
      GPS vector + 64-beam power vector (+ optional 64-dim mask).
    Output:
      beam logits [B,T,M] and auxiliary power prediction [B,T,M].
    """

    def __init__(
        self,
        gps_dim: int,
        num_beams: int,
        horizon: int,
        use_power_mask: bool,
        hidden_dim: int = 256,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.gps_dim = int(gps_dim)
        self.num_beams = int(num_beams)
        self.horizon = int(horizon)
        self.use_power_mask = bool(use_power_mask)

        in_dim = self.gps_dim + self.num_beams + (self.num_beams if self.use_power_mask else 0)

        self.input_proj = nn.Conv1d(in_dim, hidden_dim, kernel_size=1)
        self.temporal = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )

        feat_dim = 2 * hidden_dim
        self.beam_head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.horizon * self.num_beams),
        )
        self.power_head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.horizon * self.num_beams),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        gps = batch["gps_hist"].float()
        power = batch["power_hist"].float()

        parts = [gps, power]
        if self.use_power_mask:
            if "power_hist_mask" not in batch:
                raise KeyError("use_power_mask=True but batch has no power_hist_mask.")
            parts.append(batch["power_hist_mask"].float())

        x = torch.cat(parts, dim=-1)        # [B,H,D]
        x = x.transpose(1, 2).contiguous() # [B,D,H]

        z = self.input_proj(x)
        z = self.temporal(z)               # [B,C,H]

        z_last = z[:, :, -1]
        z_avg = z.mean(dim=-1)
        feat = torch.cat([z_last, z_avg], dim=-1)

        logits = self.beam_head(feat).view(-1, self.horizon, self.num_beams)
        power_pred = F.softplus(self.power_head(feat).view(-1, self.horizon, self.num_beams))

        return {"logits": logits, "power": power_pred}


def build_dataset(manifest: pd.DataFrame, cfg: Dict[str, Any]) -> WindowedForecastDataset:
    return WindowedForecastDataset(
        manifest=manifest,
        root_dir=cfg["data_root"],
        history=int(cfg["history"]),
        horizon=int(cfg["horizon"]),
        stride=int(cfg.get("stride", 1)),
        include_modalities=("gps", "power"),
        image_size=tuple(cfg.get("image_size", [224, 224])),
        radar_size=tuple(cfg.get("radar_size", [128, 128])),
        lidar_size=tuple(cfg.get("lidar_size", [128, 128])),
        power_budget_L=int(cfg.get("power_budget_L", cfg.get("num_beams", 64))),
        power_sampling_policy=str(cfg.get("power_sampling_policy", "full")),
        use_power_observation_mask=bool(cfg.get("use_power_observation_mask", False)),
    )


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


def ece_score(probs: torch.Tensor, y: torch.Tensor, n_bins: int = 15) -> float:
    conf, pred = probs.max(dim=-1)
    correct = (pred == y).float()
    ece = torch.zeros((), device=probs.device)
    bins = torch.linspace(0.0, 1.0, n_bins + 1, device=probs.device)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf < hi if i < n_bins - 1 else conf <= hi)
        if mask.any():
            ece += mask.float().mean() * torch.abs(correct[mask].mean() - conf[mask].mean())
    return float(ece.detach().cpu())


def circular_distance(a: torch.Tensor, b: torch.Tensor, m: int) -> torch.Tensor:
    d = torch.abs(a - b)
    return torch.minimum(d, m - d)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, temperature: float = 1.0) -> Dict[str, float]:
    model.eval()
    all_logits = []
    all_y = []
    total_power_abs = 0.0
    total_power_n = 0

    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch)
        logits = out["logits"] / float(temperature)
        y = batch["beam_future"].long()

        all_logits.append(logits.detach().cpu())
        all_y.append(y.detach().cpu())

        if "power_future" in batch and "power" in out:
            total_power_abs += torch.abs(out["power"] - batch["power_future"].float()).sum().item()
            total_power_n += int(batch["power_future"].numel())

    logits = torch.cat(all_logits, dim=0)
    y = torch.cat(all_y, dim=0)
    B, T, M = logits.shape

    flat_logits = logits.reshape(-1, M)
    flat_y = y.reshape(-1)

    probs = F.softmax(flat_logits, dim=-1)
    nll = F.cross_entropy(flat_logits, flat_y).item()

    top1 = (probs.argmax(dim=-1) == flat_y).float().mean().item()
    top3 = torch.topk(probs, k=3, dim=-1).indices.eq(flat_y[:, None]).any(dim=1).float().mean().item()
    top5 = torch.topk(probs, k=5, dim=-1).indices.eq(flat_y[:, None]).any(dim=1).float().mean().item()

    onehot = F.one_hot(flat_y, num_classes=M).float()
    brier = torch.mean(torch.sum((probs - onehot) ** 2, dim=-1)).item()
    ece = ece_score(probs, flat_y)

    pred = probs.argmax(dim=-1)
    d = circular_distance(pred, flat_y, M)
    dba3 = (d <= 3).float().mean().item()

    power_mae = total_power_abs / max(total_power_n, 1)

    return {
        "nll": nll,
        "top1": top1,
        "top3": top3,
        "top5": top5,
        "brier": brier,
        "ece": ece,
        "dba3": dba3,
        "power_mae": power_mae,
    }


@torch.no_grad()
def collect_logits_labels(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits_list, y_list = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch)
        logits_list.append(out["logits"].detach().cpu())
        y_list.append(batch["beam_future"].long().detach().cpu())
    logits = torch.cat(logits_list, dim=0)
    y = torch.cat(y_list, dim=0)
    return logits.reshape(-1, logits.shape[-1]), y.reshape(-1)


def fit_temperature(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    logits, y = collect_logits_labels(model, loader, device)
    logits = logits.to(device)
    y = y.to(device)

    log_temp = torch.nn.Parameter(torch.zeros((), device=device))
    opt = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(0.05, 10.0)
        loss = F.cross_entropy(logits / temp, y)
        loss.backward()
        return loss

    try:
        opt.step(closure)
        temp = float(torch.exp(log_temp).clamp(0.05, 10.0).detach().cpu())
    except Exception:
        temp = 1.0
    return temp


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    device: torch.device,
    power_loss_weight: float,
) -> float:
    model.train()
    losses = []
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch)

        logits = out["logits"]
        y = batch["beam_future"].long()

        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))

        if "power_future" in batch and "power" in out:
            loss = loss + power_loss_weight * F.l1_loss(out["power"], batch["power_future"].float())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))

    return float(np.mean(losses)) if losses else math.nan


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GPS+power temporal CNN baseline for L=64 or masked budgets.")
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--baseline_name", default="gps_power_temporal_cnn")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.cfg))
    device = choose_device(str(cfg.get("device", "auto")))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(cfg["manifest_csv"])
    splits = make_protocol_splits(
        manifest=manifest,
        protocol=str(cfg["protocol"]),
        target_shot_frac=cfg.get("target_shot_frac"),
    )

    train_ds = build_dataset(splits["train"], cfg)
    val_ds = build_dataset(splits["val"], cfg)
    calib_ds = build_dataset(splits["calib"], cfg)
    test_ds = build_dataset(splits["test"], cfg)

    loader_kwargs = {
        "batch_size": int(cfg.get("batch_size", 2)),
        "num_workers": int(cfg.get("num_workers", 0)),
        "pin_memory": bool(device.type == "cuda"),
    }

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    calib_loader = DataLoader(calib_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    model = GPSPowerTemporalCNN(
        gps_dim=int(cfg.get("gps_dim", 4)),
        num_beams=int(cfg.get("num_beams", 64)),
        horizon=int(cfg["horizon"]),
        use_power_mask=bool(cfg.get("use_power_observation_mask", False)),
        hidden_dim=int(cfg.get("cnn_hidden_dim", 256)),
        dropout=float(cfg.get("dropout", 0.1)),
    ).to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 1e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )

    epochs = int(cfg.get("epochs", 12))
    patience = int(cfg.get("patience", 4))
    power_loss_weight = float(cfg.get("power_loss_weight", 1.0))

    best_nll = float("inf")
    best_epoch = -1
    bad = 0
    ckpt_path = output_dir / "predictor_best.pt"

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, opt, device, power_loss_weight)
        val_metrics = evaluate(model, val_loader, device, temperature=1.0)

        print(
            f"[baseline={args.baseline_name}] [epoch {epoch:03d}] "
            f"train_loss={train_loss:.4f} val_nll={val_metrics['nll']:.4f} "
            f"val_top1={val_metrics['top1']:.4f} val_top3={val_metrics['top3']:.4f} "
            f"val_top5={val_metrics['top5']:.4f}"
        )

        if val_metrics["nll"] < best_nll:
            best_nll = val_metrics["nll"]
            best_epoch = epoch
            bad = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "cfg": cfg,
                    "baseline": args.baseline_name,
                    "best_epoch": best_epoch,
                    "best_val_nll": best_nll,
                },
                ckpt_path,
            )
        else:
            bad += 1
            if bad >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    saved = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(saved["state_dict"])

    temperature = fit_temperature(model, calib_loader, device)

    metrics = {
        "baseline": args.baseline_name,
        "cfg": args.cfg,
        "modalities": "gps+power",
        "power_budget_L": int(cfg.get("power_budget_L", 64)),
        "power_sampling_policy": str(cfg.get("power_sampling_policy", "full")),
        "use_power_observation_mask": bool(cfg.get("use_power_observation_mask", False)),
        "best_epoch": int(saved.get("best_epoch", best_epoch)),
        "val_uncalibrated": evaluate(model, val_loader, device, temperature=1.0),
        "val_calibrated": evaluate(model, val_loader, device, temperature=temperature),
        "test_uncalibrated": evaluate(model, test_loader, device, temperature=1.0),
        "test_calibrated": evaluate(model, test_loader, device, temperature=temperature),
        "temperature": temperature,
        "checkpoint": str(ckpt_path),
        "n_windows_train": len(train_ds),
        "n_windows_val": len(val_ds),
        "n_windows_calib": len(calib_ds),
        "n_windows_test": len(test_ds),
    }

    metrics_path = output_dir / "predictor_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))

    torch.save({"temperature": temperature}, output_dir / "temperature_scaler.pt")

    row = {}
    flatten("", metrics, row)
    row["baseline"] = args.baseline_name
    row["output_dir"] = str(output_dir)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(out_csv, index=False)

    print(json.dumps(metrics, indent=2))
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
