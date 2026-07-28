#!/usr/bin/env python
from __future__ import annotations

import argparse
import json

import pandas as pd
import torch
from torch.utils.data import DataLoader

from beamguard.data import make_protocol_splits
from beamguard.eval import evaluate_planner
from beamguard.models import (
    MultimodalAutoregressiveForecaster,
    PlannerConfig,
    PredictorConfig,
    RiskAwareBeamPlanner,
)
from beamguard.utils import (
    build_window_dataset,
    load_predictor_metrics_near_checkpoint,
    load_yaml_config,
    maybe_load_scaler,
    resolve_device,
)


def move_batch(batch, device):
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if isinstance(v, torch.Tensor) else v
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the risk-aware planner on a trained predictor.")
    parser.add_argument("--cfg", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--scaler", type=str, required=True)
    args = parser.parse_args()

    cfg = load_yaml_config(args.cfg)
    device = resolve_device(str(cfg.get("device", "auto")))

    manifest = pd.read_csv(cfg["manifest_csv"])
    splits = make_protocol_splits(manifest=manifest, protocol=str(cfg["protocol"]), target_shot_frac=cfg.get("target_shot_frac"))
    test_ds = build_window_dataset(splits["test"], cfg)
    pin_memory = bool(device.type == "cuda")
    loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=int(cfg.get("num_workers", 4)), pin_memory=pin_memory)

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
    model.eval()

    predictor_metrics = load_predictor_metrics_near_checkpoint(args.ckpt)
    scaler, selected_mode = maybe_load_scaler(cfg, device, args.scaler, predictor_metrics=predictor_metrics)

    planner = RiskAwareBeamPlanner(
        PlannerConfig(
            num_beams=int(cfg["num_beams"]),
            widths=tuple(int(w) for w in cfg["planner"]["widths"]),
            width_gain=tuple(float(a) for a in cfg["planner"]["width_gain"]),
            top_k_centers=int(cfg["planner"]["top_k_centers"]),
            outage_threshold=float(cfg["planner"]["outage_threshold"]),
            risk_budget=float(cfg["planner"]["risk_budget"]),
            switch_penalty=float(cfg["planner"]["switch_penalty"]),
            width_penalty=float(cfg["planner"]["width_penalty"]),
            risk_penalty=float(cfg["planner"]["risk_penalty"]),
            hard_risk_cap=float(cfg["planner"]["hard_risk_cap"]),
        )
    )

    summary = evaluate_planner(model, loader, device, planner, scaler=scaler)
    summary["selected_calibration_mode"] = selected_mode
    summary["modalities_active"] = list(cfg.get("modalities_active", cfg.get("modalities", [])))
    summary["power_budget_L"] = int(cfg.get("power_budget_L", cfg.get("num_beams", 64)))
    summary["power_sampling_policy"] = str(cfg.get("power_sampling_policy", "full"))
    summary["use_power_observation_mask"] = bool(cfg.get("use_power_observation_mask", False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
