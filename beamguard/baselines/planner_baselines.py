from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch

from beamguard.models.planner import RiskAwareBeamPlanner, ordered_cover


PLANNER_BASELINE_NAMES = [
    "greedy_top1_width1",
    "greedy_top1_fixed_width3",
    "widest_safe_heuristic",
    "no_risk_greedy",
    "risk_aware_planner",
]


def planner_baseline_names() -> list[str]:
    return list(PLANNER_BASELINE_NAMES)


def _to_numpy(x: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _action_risk(
    q_t: np.ndarray,
    center: int,
    width: int,
    num_beams: int,
) -> float:
    cover = ordered_cover(center=center, width=width, num_beams=num_beams)
    return float(np.clip(1.0 - q_t[cover].sum(), 0.0, 1.0))


def _action_gain(
    p_t: np.ndarray,
    center: int,
    width: int,
    planner: RiskAwareBeamPlanner,
) -> float:
    return planner._action_gain(p_t, center, width)


def _choose_widest_safe(
    q_t: np.ndarray,
    center: int,
    planner: RiskAwareBeamPlanner,
) -> int:
    for width in sorted(planner.cfg.widths, reverse=True):
        if (
            _action_risk(q_t, center, width, planner.cfg.num_beams)
            <= planner.cfg.hard_risk_cap
        ):
            return int(width)
    return int(max(planner.cfg.widths))


def _choose_best_no_risk(
    q_t: np.ndarray,
    p_t: np.ndarray,
    prev_center: int | None,
    planner: RiskAwareBeamPlanner,
) -> tuple[int, int]:
    # Keep the same posterior/power candidate union as BeamGuard so this
    # baseline isolates removal of the risk term rather than changing inputs.
    centers = planner._candidate_centers(q_t, p_t)
    candidates = [
        (int(center), int(width))
        for center in centers
        for width in planner.cfg.widths
    ]
    if not candidates:
        raise RuntimeError("no candidates available for no-risk baseline")

    def score(action: tuple[int, int]) -> tuple[float, int, int]:
        center, width = action
        value = _action_gain(p_t, center, width, planner)
        value -= planner.cfg.width_penalty * float(width - 1)
        if prev_center is not None and center != prev_center:
            value -= planner.cfg.switch_penalty
        return value, -width, -center

    return max(candidates, key=score)


def _simple_sequence(
    name: str,
    beam_probs: np.ndarray,
    power_pred: np.ndarray,
    prev_center: int | None,
    planner: RiskAwareBeamPlanner,
) -> list[tuple[int, int]]:
    q = _to_numpy(beam_probs)
    p = _to_numpy(power_pred)
    seq: list[tuple[int, int]] = []
    current_prev = prev_center

    for step in range(q.shape[0]):
        top1 = int(np.argmax(q[step]))
        if name == "greedy_top1_width1":
            action = (top1, 1)
        elif name == "greedy_top1_fixed_width3":
            width = (
                3
                if 3 in planner.cfg.widths
                else min(planner.cfg.widths, key=lambda item: abs(item - 3))
            )
            action = (top1, int(width))
        elif name == "widest_safe_heuristic":
            action = (top1, _choose_widest_safe(q[step], top1, planner))
        elif name == "no_risk_greedy":
            action = _choose_best_no_risk(
                q[step],
                p[step],
                current_prev,
                planner,
            )
        else:
            raise ValueError(f"Unsupported planner baseline: {name}")

        seq.append(action)
        current_prev = action[0]

    return seq


def evaluate_planner_baselines(
    planner_names: Sequence[str],
    beam_probs: np.ndarray | torch.Tensor,
    power_pred: np.ndarray | torch.Tensor,
    power_true: np.ndarray | torch.Tensor,
    prev_center: int | None,
    planner: RiskAwareBeamPlanner,
) -> Dict[str, Dict[str, float]]:
    q = _to_numpy(beam_probs)
    p_pred = _to_numpy(power_pred)
    p_true = _to_numpy(power_true)
    out: Dict[str, Dict[str, float]] = {}

    for name in planner_names:
        if name == "risk_aware_planner":
            plan = planner.plan(q, p_pred, prev_center=prev_center)
            seq = plan["sequence"]
        else:
            seq = _simple_sequence(name, q, p_pred, prev_center, planner)

        realized = planner.evaluate_realized(seq, p_true)
        out[name] = {
            "planner_outage": float(realized["outage"]),
            "planner_longest_outage_streak_slots": float(
                realized["longest_outage_streak"]
            ),
            "planner_longest_outage_streak_ms": float(
                realized["longest_outage_streak"] * 100.0
            ),
            "planner_gain_ratio": float(realized["gain_ratio"]),
            "planner_switch_rate": float(realized["switch_rate"]),
        }

    return out
