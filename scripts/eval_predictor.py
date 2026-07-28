#!/usr/bin/env python
from __future__ import annotations

import argparse
import json

import pandas as pd
import torch
from torch.utils.data import DataLoader

from beamguard.data import make_protocol_splits
from beamguard.models import MultimodalAutoregressiveForecaster, PredictorConfig
from beamguard.train.train_predictor import evaluate_predictor
from beamguard.utils import build_window_dataset, load_predictor_metrics_near_checkpoint, load_yaml_config, maybe_load_scaler, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained predictor.")
    parser.add_argument("--cfg", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--scaler", type=str, default=None)
    args = parser.parse_args()

    cfg = load_yaml_config(args.cfg)
    device = resolve_device(str(cfg.get("device", "auto")))

    manifest = pd.read_csv(cfg["manifest_csv"])
    splits = make_protocol_splits(manifest=manifest, protocol=str(cfg["protocol"]), target_shot_frac=cfg.get("target_shot_frac"))
    test_ds = build_window_dataset(splits["test"], cfg)
    pin_memory = bool(device.type == "cuda")
    test_loader = DataLoader(test_ds, batch_size=int(cfg.get("batch_size", 8)), shuffle=False, num_workers=int(cfg.get("num_workers", 4)), pin_memory=pin_memory)

    model_cfg = PredictorConfig(
        num_beams=int(cfg["num_beams"]),
        history=int(cfg["history"]),
        horizon=int(cfg["horizon"]),
        d_model=int(cfg["d_model"]),
        gps_dim=int(cfg["gps_dim"]),
        radar_channels=int(cfg["radar_channels"]),
        lidar_channels=int(cfg["lidar_channels"]),
        num_heads=int(cfg["num_heads"]),
        num_layers_fusion=int(cfg["num_layers_fusion"]),
        num_layers_history=int(cfg["num_layers_history"]),
        num_layers_decoder=int(cfg["num_layers_decoder"]),
        dropout=float(cfg["dropout"]),
        pretrained_backbones=bool(cfg["pretrained_backbones"]),
        power_loss_weight=float(cfg["power_loss_weight"]),
        dist_loss_weight=float(cfg["dist_loss_weight"]),
        dist_sigma=float(cfg["dist_sigma"]),
        use_power_observation_mask=bool(cfg.get("use_power_observation_mask", False)),
    )
    model = MultimodalAutoregressiveForecaster(model_cfg).to(device)
    saved = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(saved["state_dict"])

    predictor_metrics = load_predictor_metrics_near_checkpoint(args.ckpt)
    scaler = None
    selected_mode = "raw"
    if args.scaler:
        scaler, selected_mode = maybe_load_scaler(cfg, device, args.scaler, predictor_metrics=predictor_metrics)

    metrics = evaluate_predictor(model, test_loader, device, scaler=scaler)
    metrics["selected_calibration_mode"] = selected_mode
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
