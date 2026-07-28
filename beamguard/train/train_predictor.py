from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from beamguard.data import make_protocol_splits
from beamguard.eval.metrics import brier_score, distance_based_accuracy, expected_calibration_error, topk_accuracy
from beamguard.models import MultimodalAutoregressiveForecaster, PredictorConfig, TemperatureScaler
from beamguard.utils import build_window_dataset, choose_calibration_mode, resolve_device, set_seed


def _move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            x = v.to(device)
            if x.is_floating_point():
                x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            out[k] = x
        else:
            out[k] = v
    return out


@torch.no_grad()
def evaluate_predictor(
    model: MultimodalAutoregressiveForecaster,
    loader: DataLoader,
    device: torch.device,
    scaler: Optional[TemperatureScaler] = None,
) -> Dict[str, float]:
    model.eval()
    losses = []
    logits_all = []
    probs_all = []
    target_all = []
    power_mae = []
    for batch in loader:
        batch = _move_batch(batch, device)
        outputs = model.predict(batch)
        logits = outputs["beam_logits"]
        if scaler is not None:
            logits = scaler(logits)
        probs = torch.softmax(logits, dim=-1)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch["beam_future"].reshape(-1))
        losses.append(float(loss.item()))
        logits_all.append(logits.reshape(-1, logits.size(-1)).cpu())
        probs_all.append(probs.reshape(-1, probs.size(-1)).cpu())
        target_all.append(batch["beam_future"].reshape(-1).cpu())
        power_mae.append(float(torch.mean(torch.abs(outputs["power_pred"] - batch["power_future"])).item()))
    logits_cat = torch.cat(logits_all, dim=0)
    probs_cat = torch.cat(probs_all, dim=0)
    target_cat = torch.cat(target_all, dim=0)
    topk = topk_accuracy(logits_cat, target_cat, ks=(1, 3, 5))
    dba = distance_based_accuracy(logits_cat.topk(3, dim=-1).indices, target_cat, delta=5.0)
    return {
        "nll": float(np.mean(losses)),
        "top1": topk[1],
        "top3": topk[3],
        "top5": topk[5],
        "brier": brier_score(probs_cat, target_cat),
        "ece": expected_calibration_error(probs_cat, target_cat),
        "dba3": dba,
        "power_mae": float(np.mean(power_mae)),
    }


def train_predictor(cfg: Dict[str, Any]) -> Dict[str, Any]:
    set_seed(int(cfg.get("seed", 7)))
    device = resolve_device(str(cfg.get("device", "auto")))
    manifest = pd.read_csv(cfg["manifest_csv"])
    splits = make_protocol_splits(manifest=manifest, protocol=str(cfg["protocol"]), target_shot_frac=cfg.get("target_shot_frac"))

    train_ds = build_window_dataset(splits["train"], cfg)
    val_ds = build_window_dataset(splits["val"], cfg)
    calib_ds = build_window_dataset(splits["calib"], cfg)
    test_ds = build_window_dataset(splits["test"], cfg)

    pin_memory = bool(device.type == "cuda")
    loader_kwargs = dict(batch_size=int(cfg.get("batch_size", 8)), num_workers=int(cfg.get("num_workers", 4)), pin_memory=pin_memory)
    tr_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    calib_loader = DataLoader(calib_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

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

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 1e-4)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cfg["epochs"]))
    best_val = float("inf")
    patience = int(cfg.get("patience", 6))
    bad_epochs = 0
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "predictor_best.pt"
    last_ckpt_path = output_dir / "predictor_last.pt"

    for epoch in range(int(cfg["epochs"])):
        model.train()
        epoch_losses = []
        skipped_nonfinite = 0
        for batch in tr_loader:
            batch = _move_batch(batch, device)
            outputs = model(batch, future_beams=batch["beam_future"])
            loss_dict = model.loss(outputs, batch)
            loss = loss_dict["loss"]
            if not torch.isfinite(loss):
                skipped_nonfinite += 1
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(cfg.get("grad_clip", 1.0)))
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        scheduler.step()
        val_metrics = evaluate_predictor(model, val_loader, device)
        train_loss_mean = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        print(
            f"[epoch {epoch+1:03d}] train_loss={train_loss_mean:.4f} "
            f"val_nll={val_metrics['nll']:.4f} val_top1={val_metrics['top1']:.4f} "
            f"val_top3={val_metrics['top3']:.4f} val_top5={val_metrics['top5']:.4f} "
            f"skipped_nonfinite={skipped_nonfinite}"
        )
        torch.save({"state_dict": model.state_dict(), "config": asdict(model_cfg)}, last_ckpt_path)
        if np.isfinite(val_metrics["nll"]) and val_metrics["nll"] < best_val:
            best_val = val_metrics["nll"]
            bad_epochs = 0
            torch.save({"state_dict": model.state_dict(), "config": asdict(model_cfg)}, ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch+1}.")
                break

    if not ckpt_path.exists():
        print("Warning: no finite best checkpoint was saved; using last checkpoint as fallback.")
        if last_ckpt_path.exists():
            ckpt_path = last_ckpt_path
        else:
            raise RuntimeError("No checkpoint was saved. Training produced only non-finite losses.")

    saved = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(saved["state_dict"])

    logits_list = []
    target_list = []
    model.eval()
    with torch.no_grad():
        for batch in calib_loader:
            batch = _move_batch(batch, device)
            outputs = model.predict(batch)
            logits_list.append(outputs["beam_logits"])
            target_list.append(batch["beam_future"])
    calib_logits = torch.cat(logits_list, dim=0)
    calib_targets = torch.cat(target_list, dim=0)
    scaler = TemperatureScaler().to(device)
    temp = scaler.fit(calib_logits, calib_targets)

    val_metrics_uncal = evaluate_predictor(model, val_loader, device, scaler=None)
    val_metrics_cal = evaluate_predictor(model, val_loader, device, scaler=scaler)
    test_metrics_uncal = evaluate_predictor(model, test_loader, device, scaler=None)
    test_metrics_cal = evaluate_predictor(model, test_loader, device, scaler=scaler)

    recommended_mode = choose_calibration_mode(cfg, val_metrics_uncal, val_metrics_cal)

    scaler_path = output_dir / "temperature_scaler.pt"
    torch.save({"state_dict": scaler.state_dict(), "temperature": temp}, scaler_path)

    metrics = {
        "val_uncalibrated": val_metrics_uncal,
        "val_calibrated": val_metrics_cal,
        "test_uncalibrated": test_metrics_uncal,
        "test_calibrated": test_metrics_cal,
        "temperature": temp,
        "recommended_calibration_mode": recommended_mode,
        "checkpoint": str(ckpt_path),
        "scaler_checkpoint": str(scaler_path),
        "n_windows_train": len(train_ds),
        "n_windows_val": len(val_ds),
        "n_windows_calib": len(calib_ds),
        "n_windows_test": len(test_ds),
        "modalities_active": list(cfg.get("modalities_active", cfg.get("modalities", []))),
        "power_budget_L": int(cfg.get("power_budget_L", cfg.get("num_beams", 64))),
        "power_sampling_policy": str(cfg.get("power_sampling_policy", "full")),
        "use_power_observation_mask": bool(cfg.get("use_power_observation_mask", False)),
    }

    metrics_path = output_dir / "predictor_metrics.json"
    import json
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics
