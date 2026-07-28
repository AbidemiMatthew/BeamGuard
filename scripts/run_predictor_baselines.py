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

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from beamguard.baselines import build_baseline_predictor, predictor_baseline_names
from beamguard.data import WindowedForecastDataset, make_protocol_splits
from beamguard.models import TemperatureScaler
from beamguard.train.train_predictor import evaluate_predictor, train_predictor
from beamguard.utils import load_yaml_config, resolve_device
from beamguard.utils.seed import set_seed


def move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if isinstance(v, torch.Tensor) else v
    return out


def build_window_dataset(manifest: pd.DataFrame, root_dir: str, cfg: Dict[str, Any]) -> WindowedForecastDataset:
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


def fit_temperature(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[TemperatureScaler, float]:
    logits_list = []
    target_list = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            pred = model.predict(batch)
            logits_list.append(pred['beam_logits'])
            target_list.append(batch['beam_future'])
    logits = torch.cat(logits_list, dim=0)
    target = torch.cat(target_list, dim=0)
    scaler = TemperatureScaler().to(device)
    temp = scaler.fit(logits, target)
    return scaler, temp


def train_baseline(cfg: Dict[str, Any], baseline: str) -> Dict[str, Any]:
    if baseline == 'transformer_hybrid':
        return train_predictor(cfg)

    set_seed(int(cfg.get('seed', 7)))
    device = resolve_device(str(cfg.get('device', 'auto')))
    manifest = pd.read_csv(cfg['manifest_csv'])
    splits = make_protocol_splits(
        manifest=manifest,
        protocol=str(cfg['protocol']),
        target_shot_frac=cfg.get('target_shot_frac'),
    )
    train_ds = build_window_dataset(splits['train'], cfg['data_root'], cfg)
    val_ds = build_window_dataset(splits['val'], cfg['data_root'], cfg)
    calib_ds = build_window_dataset(splits['calib'], cfg['data_root'], cfg)
    test_ds = build_window_dataset(splits['test'], cfg['data_root'], cfg)

    pin_memory = bool(device.type == 'cuda')
    loader_kwargs = dict(batch_size=int(cfg.get('batch_size', 8)), num_workers=int(cfg.get('num_workers', 0)), pin_memory=pin_memory)
    tr_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    calib_loader = DataLoader(calib_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    model = build_baseline_predictor(baseline, cfg).to(device)
    output_dir = Path(cfg['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / 'predictor_best.pt'
    last_path = output_dir / 'predictor_last.pt'

    if baseline == 'last_beam_persistence':
        torch.save({'baseline': baseline, 'config': cfg, 'state_dict': model.state_dict()}, ckpt_path)
        torch.save({'baseline': baseline, 'config': cfg, 'state_dict': model.state_dict()}, last_path)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get('lr', 1e-4)), weight_decay=float(cfg.get('weight_decay', 1e-4)))
        best_val = float('inf')
        bad_epochs = 0
        patience = int(cfg.get('patience', 4))
        for epoch in range(int(cfg.get('epochs', 12))):
            model.train()
            losses = []
            for batch in tr_loader:
                batch = move_batch(batch, device)
                outputs = model(batch)
                loss_dict = model.compute_loss(outputs, batch, power_loss_weight=float(cfg.get('power_loss_weight', 1.0)))
                opt.zero_grad(set_to_none=True)
                loss_dict['loss'].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(cfg.get('grad_clip', 1.0)))
                opt.step()
                losses.append(float(loss_dict['loss'].item()))
            val_metrics = evaluate_predictor(model, val_loader, device, scaler=None)
            print(f"[baseline={baseline}] [epoch {epoch+1:03d}] train_loss={np.mean(losses):.4f} val_nll={val_metrics['nll']:.4f} val_top1={val_metrics['top1']:.4f} val_top3={val_metrics['top3']:.4f} val_top5={val_metrics['top5']:.4f}")
            torch.save({'baseline': baseline, 'config': cfg, 'state_dict': model.state_dict()}, last_path)
            if val_metrics['nll'] < best_val:
                best_val = val_metrics['nll']
                bad_epochs = 0
                torch.save({'baseline': baseline, 'config': cfg, 'state_dict': model.state_dict()}, ckpt_path)
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    print(f"Early stopping at epoch {epoch+1}.")
                    break

        saved = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(saved['state_dict'])

    scaler, temp = fit_temperature(model, calib_loader, device)
    scaler_path = output_dir / 'temperature_scaler.pt'
    torch.save({'state_dict': scaler.state_dict(), 'temperature': temp}, scaler_path)

    val_uncal = evaluate_predictor(model, val_loader, device, scaler=None)
    val_cal = evaluate_predictor(model, val_loader, device, scaler=scaler)
    test_uncal = evaluate_predictor(model, test_loader, device, scaler=None)
    test_cal = evaluate_predictor(model, test_loader, device, scaler=scaler)

    metrics = {
        'baseline': baseline,
        'val_uncalibrated': val_uncal,
        'val_calibrated': val_cal,
        'test_uncalibrated': test_uncal,
        'test_calibrated': test_cal,
        'temperature': temp,
        'checkpoint': str(ckpt_path),
        'scaler_checkpoint': str(scaler_path),
        'n_windows_train': len(train_ds),
        'n_windows_val': len(val_ds),
        'n_windows_calib': len(calib_ds),
        'n_windows_test': len(test_ds),
    }
    with open(output_dir / 'predictor_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description='Train and evaluate BeamGuard predictor baselines.')
    parser.add_argument('--cfg', required=True, help='Path to YAML config.')
    parser.add_argument('--baseline', required=True, choices=predictor_baseline_names(), help='Predictor baseline name.')
    parser.add_argument('--output_dir', default=None, help='Override output directory.')
    parser.add_argument('--out_csv', default=None, help='Optional path to save one-row flat summary CSV.')
    args = parser.parse_args()

    cfg = load_yaml_config(args.cfg)
    if args.output_dir:
        cfg['output_dir'] = args.output_dir
    metrics = train_baseline(cfg, args.baseline)
    if args.out_csv:
        row = {'baseline': metrics.get('baseline', args.baseline)}
        for k, v in metrics.items():
            if isinstance(v, dict):
                for kk, vv in v.items():
                    row[f'{k}.{kk}'] = vv
            else:
                row[k] = v
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_csv(out_csv, index=False)


if __name__ == '__main__':
    main()
