from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import torch

from beamguard.data import WindowedForecastDataset
from beamguard.models import TemperatureScaler

DEFAULT_MODALITIES: Tuple[str, ...] = ("image", "radar", "lidar", "gps", "power")
FOCUSED_MODALITY_SETS: List[Tuple[str, ...]] = [
    ("gps",),
    ("image",),
    ("radar",),
    ("lidar",),
    ("power",),
    ("gps", "power"),
    ("lidar", "power"),
    ("radar", "power"),
    ("image", "power"),
    ("radar", "lidar"),
    ("image", "lidar"),
    ("image", "gps"),
    ("gps", "lidar", "power"),
    ("radar", "lidar", "power"),
    ("image", "lidar", "gps"),
    ("image", "radar", "lidar", "gps", "power"),
]


def get_active_modalities(cfg: Dict[str, Any]) -> Tuple[str, ...]:
    mods = cfg.get("modalities_active", cfg.get("modalities", DEFAULT_MODALITIES))
    if isinstance(mods, str):
        mods = [m.strip() for m in mods.split(",") if m.strip()]
    mods_tuple = tuple(str(m) for m in mods)
    if not mods_tuple:
        raise ValueError("At least one active modality is required.")
    return mods_tuple


def normalize_power_budget(power_budget: Optional[int], num_beams: int, active_modalities: Sequence[str]) -> int:
    if "power" not in active_modalities:
        return 0
    if power_budget is None:
        return int(num_beams)
    return int(max(0, min(int(power_budget), int(num_beams))))


def get_power_budget(cfg: Dict[str, Any], active_modalities: Optional[Sequence[str]] = None) -> int:
    mods = tuple(active_modalities or get_active_modalities(cfg))
    raw = cfg.get("power_budget_L", cfg.get("num_beams", 64))
    return normalize_power_budget(int(raw), int(cfg.get("num_beams", 64)), mods)


def power_overhead_ratio(power_budget: int, num_beams: int) -> float:
    if num_beams <= 0:
        return 0.0
    return float(power_budget) / float(num_beams)


def build_window_dataset(manifest: pd.DataFrame, cfg: Dict[str, Any]) -> WindowedForecastDataset:
    active_modalities = get_active_modalities(cfg)
    return WindowedForecastDataset(
        manifest=manifest,
        root_dir=cfg["data_root"],
        history=int(cfg["history"]),
        horizon=int(cfg["horizon"]),
        stride=int(cfg.get("stride", 1)),
        include_modalities=active_modalities,
        image_size=tuple(cfg.get("image_size", [224, 224])),
        radar_size=tuple(cfg.get("radar_size", [128, 128])),
        lidar_size=tuple(cfg.get("lidar_size", [128, 128])),
        power_budget_L=get_power_budget(cfg, active_modalities),
        power_sampling_policy=str(cfg.get("power_sampling_policy", "full")),
        use_power_observation_mask=bool(cfg.get("use_power_observation_mask", False)),
    )


def choose_calibration_mode(
    cfg: Dict[str, Any],
    val_uncalibrated: Optional[Dict[str, float]] = None,
    val_calibrated: Optional[Dict[str, float]] = None,
) -> str:
    mode = str(cfg.get("calibration_mode", "temp")).lower()
    if mode in {"raw", "none", "identity"}:
        return "raw"
    if mode in {"temp", "temperature", "calibrated"}:
        return "temp"
    if mode != "auto":
        raise ValueError(f"Unknown calibration_mode={mode!r}. Expected raw, temp, or auto.")
    if val_uncalibrated is None or val_calibrated is None:
        return "raw"
    better_nll = float(val_calibrated.get("nll", float("inf"))) < float(val_uncalibrated.get("nll", float("inf")))
    better_ece = float(val_calibrated.get("ece", float("inf"))) <= float(val_uncalibrated.get("ece", float("inf")))
    return "temp" if (better_nll and better_ece) else "raw"


def load_predictor_metrics_near_checkpoint(ckpt_path: str | Path) -> Optional[Dict[str, Any]]:
    metrics_path = Path(ckpt_path).with_name("predictor_metrics.json")
    if not metrics_path.exists():
        return None
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


def maybe_load_scaler(
    cfg: Dict[str, Any],
    device: torch.device,
    scaler_path: str | Path,
    predictor_metrics: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[TemperatureScaler], str]:
    selected_mode = choose_calibration_mode(
        cfg,
        predictor_metrics.get("val_uncalibrated") if predictor_metrics else None,
        predictor_metrics.get("val_calibrated") if predictor_metrics else None,
    )
    if predictor_metrics is not None and isinstance(predictor_metrics.get("recommended_calibration_mode"), str):
        if str(cfg.get("calibration_mode", "temp")).lower() == "auto":
            selected_mode = str(predictor_metrics["recommended_calibration_mode"]) or selected_mode
    if selected_mode != "temp":
        return None, selected_mode
    scaler = TemperatureScaler().to(device)
    saved_scaler = torch.load(scaler_path, map_location=device)
    scaler.load_state_dict(saved_scaler["state_dict"])
    scaler.eval()
    return scaler, selected_mode
