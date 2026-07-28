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
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from beamguard.baselines import build_baseline_predictor, evaluate_planner_baselines, predictor_baseline_names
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


def _load_predictor(cfg: Dict[str, Any], predictor: str, ckpt: str, device: torch.device) -> torch.nn.Module:
    predictor = predictor.lower()
    saved = torch.load(ckpt, map_location=device)
    if predictor == 'transformer_hybrid':
        model = _build_transformer_model(cfg, device, state_dict=saved['state_dict'])
        model.load_state_dict(saved['state_dict'])
        return model
    model = build_baseline_predictor(predictor, cfg).to(device)
    model.load_state_dict(saved['state_dict'])
    return model


def _load_scaler(scaler_path: str | None, device: torch.device) -> TemperatureScaler | None:
    if not scaler_path:
        return None
    saved = torch.load(scaler_path, map_location=device)
    scaler = TemperatureScaler().to(device)
    scaler.load_state_dict(saved['state_dict'])
    return scaler


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate planner baselines using a trained predictor.')
    parser.add_argument('--cfg', required=True)
    parser.add_argument('--predictor', required=True, choices=predictor_baseline_names())
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--scaler', default=None)
    parser.add_argument('--planner_set', default='greedy_top1_width1,greedy_top1_fixed_width3,widest_safe_heuristic,no_risk_greedy,risk_aware_planner')
    parser.add_argument('--out_json', default=None)
    parser.add_argument('--out_csv', default=None)
    args = parser.parse_args()

    cfg = load_yaml_config(args.cfg)
    device = resolve_device(str(cfg.get('device', 'auto')))
    manifest = pd.read_csv(cfg['manifest_csv'])
    splits = make_protocol_splits(manifest=manifest, protocol=str(cfg['protocol']), target_shot_frac=cfg.get('target_shot_frac'))
    test_ds = _build_window_dataset(splits['test'], cfg['data_root'], cfg)
    loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=int(cfg.get('num_workers', 0)), pin_memory=bool(device.type == 'cuda'))

    model = _load_predictor(cfg, args.predictor, args.ckpt, device)
    model.eval()
    scaler = _load_scaler(args.scaler, device)
    planner = _planner_from_cfg(cfg)
    planner_names = [x.strip() for x in args.planner_set.split(',') if x.strip()]

    summaries: Dict[str, Dict[str, float]] = {}
    predictor_top1 = []

    with torch.no_grad():
        realized_collect: Dict[str, List[Dict[str, float]]] = {name: [] for name in planner_names}
        for batch in loader:
            batch = _move_batch(batch, device)
            pred = model.predict(batch)
            logits = pred['beam_logits']
            if scaler is not None:
                logits = scaler(logits)
            probs = torch.softmax(logits, dim=-1)[0].detach().cpu()
            power_pred = pred['power_pred'][0].detach().cpu()
            power_true = batch['power_future'][0].detach().cpu()
            prev_center = int(batch['best_beam_hist'][0, -1].item())
            predictor_top1.append(1.0 if int(probs[0].argmax().item()) == int(batch['beam_future'][0, 0].item()) else 0.0)
            res = evaluate_planner_baselines(planner_names, probs, power_pred, power_true, prev_center, planner)
            for name, metrics in res.items():
                realized_collect[name].append(metrics)

    for name in planner_names:
        ms = realized_collect[name]
        summaries[name] = {
            'n_windows_test': len(test_ds),
            'predictor_top1_step1': float(np.mean(predictor_top1)) if predictor_top1 else float('nan'),
            'planner_outage': float(np.mean([m['planner_outage'] for m in ms])) if ms else float('nan'),
            'planner_longest_outage_streak_slots': float(np.mean([m.get('planner_longest_outage_streak_slots', float('nan')) for m in ms])) if ms else float('nan'),
            'planner_longest_outage_streak_ms': float(np.mean([m.get('planner_longest_outage_streak_ms', float('nan')) for m in ms])) if ms else float('nan'),
            'planner_gain_ratio': float(np.mean([m['planner_gain_ratio'] for m in ms])) if ms else float('nan'),
            'planner_switch_rate': float(np.mean([m['planner_switch_rate'] for m in ms])) if ms else float('nan'),
        }

    payload = {
        'predictor': args.predictor,
        'checkpoint': args.ckpt,
        'scaler': args.scaler,
        'planner_summaries': summaries,
    }
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2)
    if args.out_csv:
        rows = []
        for name, summ in summaries.items():
            row = {'predictor': args.predictor, 'planner_baseline': name, 'checkpoint': args.ckpt}
            row.update(summ)
            rows.append(row)
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
