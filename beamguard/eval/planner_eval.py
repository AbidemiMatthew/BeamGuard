from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from beamguard.models import RiskAwareBeamPlanner, TemperatureScaler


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
def evaluate_planner(
    model: Any,
    loader: DataLoader,
    device: torch.device,
    planner: RiskAwareBeamPlanner,
    scaler: Optional[TemperatureScaler] = None,
) -> Dict[str, float]:
    model.eval()
    if scaler is not None:
        scaler.eval()

    realized_metrics = []
    predicted_first_top1 = []
    plan_risks = []

    for batch in loader:
        batch = _move_batch(batch, device)
        pred = model.predict(batch)
        logits = pred["beam_logits"]
        if scaler is not None:
            logits = scaler(logits)
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu()
        power_pred = pred["power_pred"][0].detach().cpu()
        prev_center = int(batch["best_beam_hist"][0, -1].item())
        plan = planner.plan(beam_probs=probs, power_pred=power_pred, prev_center=prev_center)
        realized = planner.evaluate_realized(plan["sequence"], batch["power_future"][0].detach().cpu())
        realized_metrics.append(realized)
        plan_risks.extend(plan["risk_per_step"].tolist())
        predicted_first_top1.append(1.0 if int(probs[0].argmax().item()) == int(batch["beam_future"][0, 0].item()) else 0.0)

    outage = np.mean([m["outage"] for m in realized_metrics]) if realized_metrics else float("nan")
    longest_slots = np.mean([m["longest_outage_streak"] for m in realized_metrics]) if realized_metrics else float("nan")
    gain_ratio = np.mean([m["gain_ratio"] for m in realized_metrics]) if realized_metrics else float("nan")
    switch_rate = np.mean([m["switch_rate"] for m in realized_metrics]) if realized_metrics else float("nan")

    return {
        "n_windows_test": float(len(loader.dataset)),
        "predictor_top1_step1": float(np.mean(predicted_first_top1)) if predicted_first_top1 else float("nan"),
        "planner_outage": float(outage),
        "planner_longest_outage_streak": float(longest_slots),
        "planner_longest_outage_streak_slots": float(longest_slots),
        "planner_longest_outage_streak_ms": float(100.0 * longest_slots),
        "planner_gain_ratio": float(gain_ratio),
        "planner_switch_rate": float(switch_rate),
        "planner_mean_predicted_risk": float(np.mean(plan_risks)) if plan_risks else float("nan"),
    }
