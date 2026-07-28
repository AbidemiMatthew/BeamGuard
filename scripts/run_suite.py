#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch
from torch.utils.data import DataLoader

from beamguard.data import make_protocol_splits
from beamguard.eval import evaluate_planner
from beamguard.models import (
    MultimodalAutoregressiveForecaster,
    PlannerConfig,
    PredictorConfig,
)
from beamguard.train import train_predictor
from beamguard.utils import (
    FOCUSED_MODALITY_SETS,
    build_window_dataset,
    get_power_budget,
    load_predictor_metrics_near_checkpoint,
    load_yaml_config,
    maybe_load_scaler,
    power_overhead_ratio,
    resolve_device,
)


def _parse_list(arg: str | None, cast=str) -> List[Any]:
    if not arg:
        return []
    return [cast(x.strip()) for x in arg.split(",") if x.strip()]


def _parse_modality_sets(arg: str | None) -> List[List[str]]:
    if not arg:
        return [list(x) for x in FOCUSED_MODALITY_SETS]
    return [[s.strip() for s in chunk.split("+") if s.strip()] for chunk in arg.split(",") if chunk.strip()]


def _build_model(cfg: Dict[str, Any], device: torch.device) -> MultimodalAutoregressiveForecaster:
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
    return MultimodalAutoregressiveForecaster(model_cfg).to(device)


def _planner_from_cfg(cfg: Dict[str, Any]):
    from beamguard.models import RiskAwareBeamPlanner
    return RiskAwareBeamPlanner(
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


def _evaluate_planner_from_ckpt(cfg: Dict[str, Any], ckpt: str, scaler_path: str) -> Dict[str, float]:
    device = resolve_device(str(cfg.get("device", "auto")))
    manifest = pd.read_csv(cfg["manifest_csv"])
    splits = make_protocol_splits(manifest=manifest, protocol=str(cfg["protocol"]), target_shot_frac=cfg.get("target_shot_frac"))
    ds = build_window_dataset(splits["test"], cfg)
    pin_memory = bool(device.type == "cuda")
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=int(cfg.get("num_workers", 4)), pin_memory=pin_memory)
    model = _build_model(cfg, device)
    saved = torch.load(ckpt, map_location=device)
    model.load_state_dict(saved["state_dict"])
    predictor_metrics = load_predictor_metrics_near_checkpoint(ckpt)
    scaler, selected_mode = maybe_load_scaler(cfg, device, scaler_path, predictor_metrics=predictor_metrics)
    out = evaluate_planner(model, loader, device, _planner_from_cfg(cfg), scaler=scaler)
    out["selected_calibration_mode"] = selected_mode
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run focused protocol / modality / risk-budget / beam-budget ablation suite.")
    parser.add_argument("--cfg", type=str, required=True)
    parser.add_argument("--protocols", type=str, default="joint_day_night,in_domain_32,in_domain_33,zero_shot_32_to_33,zero_shot_33_to_32")
    parser.add_argument("--few_shot_fracs", type=str, default="0.05,0.10,0.20")
    parser.add_argument("--seeds", type=str, default="7")
    parser.add_argument("--modality_sets", type=str, default=None)
    parser.add_argument("--power_budgets", type=str, default="0,8,16,32,64")
    parser.add_argument("--risk_budgets", type=str, default="0.10")
    parser.add_argument("--suite_out", type=str, default=None)
    args = parser.parse_args()

    base_cfg = load_yaml_config(args.cfg)
    protocols = _parse_list(args.protocols, str)
    few_shot_fracs = _parse_list(args.few_shot_fracs, float)
    seeds = _parse_list(args.seeds, int)
    modality_sets = _parse_modality_sets(args.modality_sets)
    power_budgets = _parse_list(args.power_budgets, int)
    risk_budgets = _parse_list(args.risk_budgets, float)
    suite_out = Path(args.suite_out or Path(base_cfg["output_dir"]).parent / "suite")
    suite_out.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    expanded_protocols: List[tuple[str, float | None]] = []
    for p in protocols:
        if p in {"few_shot_32_to_33", "few_shot_33_to_32"}:
            expanded_protocols.extend((p, frac) for frac in few_shot_fracs)
        else:
            expanded_protocols.append((p, None))

    for protocol, shot_frac in expanded_protocols:
        for seed in seeds:
            for mods in modality_sets:
                effective_budgets = [0] if "power" not in mods else [b for b in power_budgets if b > 0]
                for power_budget in effective_budgets:
                    for risk_budget in risk_budgets:
                        cfg = copy.deepcopy(base_cfg)
                        cfg["protocol"] = protocol
                        cfg["seed"] = int(seed)
                        cfg["modalities_active"] = list(mods)
                        cfg["modalities"] = list(mods)
                        cfg["target_shot_frac"] = shot_frac
                        cfg["planner"]["risk_budget"] = float(risk_budget)
                        cfg["power_budget_L"] = int(power_budget)
                        full_budget = int(cfg.get("num_beams", 64))
                        if "power" in mods:
                            if power_budget in {0, full_budget}:
                                cfg["power_sampling_policy"] = "full"
                                cfg["use_power_observation_mask"] = bool(cfg.get("use_power_observation_mask", False) and power_budget != 0)
                            else:
                                cfg["power_sampling_policy"] = str(cfg.get("power_sampling_policy_ablation", "uniform"))
                                cfg["use_power_observation_mask"] = True
                        else:
                            cfg["power_sampling_policy"] = "full"
                            cfg["use_power_observation_mask"] = False
                        exp_name = (
                            f"protocol={protocol}__shot={shot_frac}__mods={'+'.join(mods)}"
                            f"__L={power_budget}__risk={risk_budget:.2f}__seed={seed}"
                        )
                        cfg["output_dir"] = str(suite_out / exp_name)
                        print(f"\n=== Running {exp_name} ===")
                        metrics = train_predictor(cfg)
                        planner_metrics = _evaluate_planner_from_ckpt(cfg, metrics["checkpoint"], metrics["scaler_checkpoint"])
                        rec: Dict[str, Any] = {
                            "protocol": protocol,
                            "target_shot_frac": shot_frac,
                            "seed": seed,
                            "modalities": "+".join(mods),
                            "power_budget_L": int(power_budget),
                            "power_overhead_ratio": power_overhead_ratio(int(power_budget), int(cfg.get("num_beams", 64))) if "power" in mods else 0.0,
                            "power_sampling_policy": str(cfg.get("power_sampling_policy", "full")),
                            "use_power_observation_mask": bool(cfg.get("use_power_observation_mask", False)),
                            "risk_budget": risk_budget,
                            "output_dir": cfg["output_dir"],
                        }
                        for prefix, block in metrics.items():
                            if isinstance(block, dict):
                                for k, v in block.items():
                                    rec[f"{prefix}.{k}"] = v
                            else:
                                rec[prefix] = block
                        rec.update(planner_metrics)
                        records.append(rec)
                        pd.DataFrame(records).to_csv(suite_out / "suite_summary.csv", index=False)

    df = pd.DataFrame(records)
    df.to_csv(suite_out / "suite_summary.csv", index=False)
    print(f"Saved {len(df)} experiment rows to {suite_out / 'suite_summary.csv'}")


if __name__ == "__main__":
    main()
