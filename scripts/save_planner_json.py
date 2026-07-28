#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import torch
from torch.utils.data import DataLoader

from beamguard.data import WindowedForecastDataset, make_protocol_splits
from beamguard.eval import evaluate_planner
from beamguard.models import (
    MultimodalAutoregressiveForecaster,
    PlannerConfig,
    PredictorConfig,
    RiskAwareBeamPlanner,
    TemperatureScaler,
)
from beamguard.utils import load_yaml_config, resolve_device


def _build_window_dataset(manifest: pd.DataFrame, root_dir: str, cfg: Dict[str, Any]) -> WindowedForecastDataset:
    include = tuple(cfg.get('modalities_active', cfg['modalities']))
    return WindowedForecastDataset(
        manifest=manifest,
        root_dir=root_dir,
        history=int(cfg['history']),
        horizon=int(cfg['horizon']),
        stride=int(cfg.get('stride', 1)),
        include_modalities=include,
        image_size=tuple(cfg.get('image_size', [224, 224])),
        radar_size=tuple(cfg.get('radar_size', [128, 128])),
        lidar_size=tuple(cfg.get('lidar_size', [128, 128])),
        power_budget_L=int(cfg.get('power_budget_L', cfg.get('num_beams', 64))),
        power_sampling_policy=str(cfg.get('power_sampling_policy', 'full')),
        use_power_observation_mask=bool(cfg.get('use_power_observation_mask', False)),
    )


def _infer_use_power_observation_mask(cfg: Dict[str, Any], state_dict: Dict[str, torch.Tensor] | None) -> bool:
    cfg_flag = bool(cfg.get('use_power_observation_mask', False))
    if state_dict is None:
        return cfg_flag
    w = state_dict.get('encoder_bank.power.net.0.weight')
    if w is None:
        return cfg_flag
    in_dim = int(w.shape[1])
    num_beams = int(cfg['num_beams'])
    if in_dim == 2 * num_beams:
        return True
    if in_dim == num_beams:
        return False
    return cfg_flag


def _build_transformer_model(
    cfg: Dict[str, Any],
    device: torch.device,
    state_dict: Dict[str, torch.Tensor] | None = None,
) -> MultimodalAutoregressiveForecaster:
    use_mask = _infer_use_power_observation_mask(cfg, state_dict)
    model_cfg = PredictorConfig(
        num_beams=int(cfg['num_beams']),
        history=int(cfg['history']),
        horizon=int(cfg['horizon']),
        d_model=int(cfg['d_model']),
        gps_dim=int(cfg['gps_dim']),
        radar_channels=int(cfg['radar_channels']),
        lidar_channels=int(cfg['lidar_channels']),
        num_heads=int(cfg['num_heads']),
        num_layers_fusion=int(cfg['num_layers_fusion']),
        num_layers_history=int(cfg['num_layers_history']),
        num_layers_decoder=int(cfg['num_layers_decoder']),
        dropout=float(cfg['dropout']),
        pretrained_backbones=bool(cfg['pretrained_backbones']),
        power_loss_weight=float(cfg['power_loss_weight']),
        dist_loss_weight=float(cfg['dist_loss_weight']),
        dist_sigma=float(cfg['dist_sigma']),
        use_power_observation_mask=use_mask,
    )
    model = MultimodalAutoregressiveForecaster(model_cfg).to(device)
    return model


def _planner_from_cfg(cfg: Dict[str, Any]) -> RiskAwareBeamPlanner:
    return RiskAwareBeamPlanner(
        PlannerConfig(
            num_beams=int(cfg['num_beams']),
            widths=tuple(int(w) for w in cfg['planner']['widths']),
            width_gain=tuple(float(a) for a in cfg['planner']['width_gain']),
            top_k_centers=int(cfg['planner']['top_k_centers']),
            outage_threshold=float(cfg['planner']['outage_threshold']),
            risk_budget=float(cfg['planner']['risk_budget']),
            switch_penalty=float(cfg['planner']['switch_penalty']),
            width_penalty=float(cfg['planner']['width_penalty']),
            risk_penalty=float(cfg['planner']['risk_penalty']),
            hard_risk_cap=float(cfg['planner']['hard_risk_cap']),
        )
    )


def choose_calibration_mode(predictor_metrics_path: Path | None, requested: str) -> str:
    if requested in {'raw', 'temp'}:
        return requested
    if predictor_metrics_path is None or not predictor_metrics_path.exists() or predictor_metrics_path.is_dir():
        return 'temp'
    with open(predictor_metrics_path, 'r', encoding='utf-8') as f:
        metrics = json.load(f)
    v_raw = metrics.get('val_uncalibrated', {})
    v_cal = metrics.get('val_calibrated', {})
    raw_score = (float(v_raw.get('nll', 1e9)), float(v_raw.get('ece', 1e9)))
    cal_score = (float(v_cal.get('nll', 1e9)), float(v_cal.get('ece', 1e9)))
    return 'temp' if cal_score < raw_score else 'raw'


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate current risk-aware planner and save JSON summary.')
    parser.add_argument('--cfg', required=True)
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--scaler', default=None)
    parser.add_argument('--predictor_metrics', default=None, help='predictor_metrics.json used when calibration_mode=auto')
    parser.add_argument('--calibration_mode', default='auto', choices=['raw', 'temp', 'auto'])
    parser.add_argument('--out_json', required=True)
    args = parser.parse_args()

    cfg = load_yaml_config(args.cfg)
    device = resolve_device(str(cfg.get('device', 'auto')))
    manifest = pd.read_csv(cfg['manifest_csv'])
    splits = make_protocol_splits(manifest=manifest, protocol=str(cfg['protocol']), target_shot_frac=cfg.get('target_shot_frac'))
    test_ds = _build_window_dataset(splits['test'], cfg['data_root'], cfg)
    loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=int(cfg.get('num_workers', 0)), pin_memory=bool(device.type == 'cuda'))

    saved = torch.load(args.ckpt, map_location=device)
    state_dict = saved['state_dict']
    model = _build_transformer_model(cfg, device, state_dict=state_dict)
    model.load_state_dict(state_dict)
    model.eval()

    pm_path = Path(args.predictor_metrics).expanduser() if args.predictor_metrics else None
    selected = choose_calibration_mode(pm_path, args.calibration_mode)
    scaler = None
    if selected == 'temp':
        if not args.scaler:
            raise ValueError('calibration_mode=temp requires --scaler')
        scaler = TemperatureScaler().to(device)
        scaler.load_state_dict(torch.load(args.scaler, map_location=device)['state_dict'])
        scaler.eval()

    planner = _planner_from_cfg(cfg)
    summary = evaluate_planner(model, loader, device, planner, scaler=scaler)
    summary['selected_calibration_mode'] = selected
    summary['config'] = str(Path(args.cfg).resolve())
    summary['checkpoint'] = args.ckpt
    summary['scaler_checkpoint'] = args.scaler
    summary['checkpoint_use_power_observation_mask'] = _infer_use_power_observation_mask(cfg, state_dict)

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
