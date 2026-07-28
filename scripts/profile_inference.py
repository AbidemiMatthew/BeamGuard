#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import torch
from torch.utils.data import DataLoader

from beamguard.baselines import build_baseline_predictor, predictor_baseline_names
from beamguard.data import WindowedForecastDataset, make_protocol_splits
from beamguard.eval.planner_eval import _move_batch
from beamguard.models import MultimodalAutoregressiveForecaster, PlannerConfig, PredictorConfig, RiskAwareBeamPlanner, TemperatureScaler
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


def _build_transformer_model(cfg: Dict[str, Any], device: torch.device, state_dict: Dict[str, torch.Tensor] | None = None) -> MultimodalAutoregressiveForecaster:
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
        use_power_observation_mask=_infer_use_power_observation_mask(cfg, state_dict),
    )
    return MultimodalAutoregressiveForecaster(model_cfg).to(device)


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


def _load_model(cfg: Dict[str, Any], predictor: str, ckpt: str | None, device: torch.device) -> torch.nn.Module:
    state_dict = None
    if ckpt:
        saved = torch.load(ckpt, map_location=device)
        state_dict = saved['state_dict']
    if predictor == 'transformer_hybrid':
        model = _build_transformer_model(cfg, device, state_dict=state_dict)
    else:
        model = build_baseline_predictor(predictor, cfg).to(device)
    if state_dict is not None:
        model.load_state_dict(state_dict)
    model.eval()
    return model


def _maybe_sync(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description='Profile predictor and planner inference latency.')
    parser.add_argument('--cfg', required=True)
    parser.add_argument('--predictor', default='transformer_hybrid', choices=predictor_baseline_names())
    parser.add_argument('--ckpt', default=None)
    parser.add_argument('--scaler', default=None)
    parser.add_argument('--device', default=None, help='Override config device.')
    parser.add_argument('--batches', type=int, default=50)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--out_json', default=None)
    args = parser.parse_args()

    cfg = load_yaml_config(args.cfg)
    if args.device:
        cfg['device'] = args.device
    device = resolve_device(str(cfg.get('device', 'auto')))

    manifest = pd.read_csv(cfg['manifest_csv'])
    splits = make_protocol_splits(manifest=manifest, protocol=str(cfg['protocol']), target_shot_frac=cfg.get('target_shot_frac'))
    ds = _build_window_dataset(splits['test'], cfg['data_root'], cfg)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=int(cfg.get('num_workers', 0)), pin_memory=bool(device.type == 'cuda'))

    model = _load_model(cfg, args.predictor, args.ckpt, device)
    scaler = None
    if args.scaler:
        scaler = TemperatureScaler().to(device)
        scaler.load_state_dict(torch.load(args.scaler, map_location=device)['state_dict'])
        scaler.eval()
    planner = _planner_from_cfg(cfg)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_size_mb = None
    if args.ckpt and Path(args.ckpt).exists():
        model_size_mb = Path(args.ckpt).stat().st_size / (1024 ** 2)

    pred_times = []
    planner_times = []
    end2end_times = []

    for i, batch in enumerate(loader):
        if i >= args.batches + args.warmup:
            break
        batch = _move_batch(batch, device)
        _maybe_sync(device)
        t0 = time.perf_counter()
        pred = model.predict(batch)
        logits = pred['beam_logits']
        if scaler is not None:
            logits = scaler(logits)
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu()
        power_pred = pred['power_pred'][0].detach().cpu()
        _maybe_sync(device)
        t1 = time.perf_counter()
        prev_center = int(batch['best_beam_hist'][0, -1].item())
        _ = planner.plan(probs, power_pred, prev_center=prev_center)
        _maybe_sync(device)
        t2 = time.perf_counter()

        if i >= args.warmup:
            pred_times.append((t1 - t0) * 1000.0)
            planner_times.append((t2 - t1) * 1000.0)
            end2end_times.append((t2 - t0) * 1000.0)

    summary = {
        'predictor': args.predictor,
        'device': str(device),
        'batches_profiled': len(end2end_times),
        'params_total': int(total_params),
        'params_trainable': int(trainable_params),
        'checkpoint_size_mb': model_size_mb,
        'predictor_latency_ms_mean': float(sum(pred_times) / max(len(pred_times), 1)),
        'predictor_latency_ms_std': float(pd.Series(pred_times).std(ddof=0)) if pred_times else float('nan'),
        'planner_latency_ms_mean': float(sum(planner_times) / max(len(planner_times), 1)),
        'planner_latency_ms_std': float(pd.Series(planner_times).std(ddof=0)) if planner_times else float('nan'),
        'end2end_latency_ms_mean': float(sum(end2end_times) / max(len(end2end_times), 1)),
        'end2end_latency_ms_std': float(pd.Series(end2end_times).std(ddof=0)) if end2end_times else float('nan'),
        'throughput_windows_per_s': float(1000.0 / max(sum(end2end_times) / max(len(end2end_times), 1), 1e-9)),
    }
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
