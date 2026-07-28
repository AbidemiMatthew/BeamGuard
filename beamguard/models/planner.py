from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class PlannerConfig:
    num_beams: int = 64
    widths: Tuple[int, ...] = (1, 3, 5)
    width_gain: Tuple[float, ...] = (1.0, 0.95, 0.90)
    top_k_centers: int = 10
    outage_threshold: float = 0.40
    risk_budget: float = 0.10
    switch_penalty: float = 0.02
    width_penalty: float = 0.01
    risk_penalty: float = 0.50
    hard_risk_cap: float = 0.50  # if no action satisfies budget, we still allow up to this cap before fallback


def circular_cover(center: int, width: int, num_beams: int) -> List[int]:
    if width <= 0 or width % 2 == 0:
        raise ValueError("width must be a positive odd integer.")
    radius = width // 2
    return [int((center + offset) % num_beams) for offset in range(-radius, radius + 1)]


class RiskAwareBeamPlanner:
    """
    Receding-horizon deterministic planner. It consumes:
      - calibrated beam posterior q[t, m]
      - predicted power vector p_hat[t, m]
    and selects a sequence (center, width) maximizing gain while respecting a risk budget.

    This replaces the RL stage with an explicit, reproducible optimizer.
    """

    def __init__(self, cfg: PlannerConfig) -> None:
        self.cfg = cfg

    def _candidate_centers(self, probs_t: np.ndarray, power_t: np.ndarray) -> List[int]:
        k = min(self.cfg.top_k_centers, self.cfg.num_beams)
        from_probs = np.argsort(-probs_t)[:k].tolist()
        from_power = np.argsort(-power_t)[:k].tolist()
        seen = []
        for x in from_probs + from_power:
            if x not in seen:
                seen.append(int(x))
        return seen[: max(k, len(seen))]

    def _action_risk(self, probs_t: np.ndarray, center: int, width: int) -> float:
        cover = circular_cover(center=center, width=width, num_beams=self.cfg.num_beams)
        covered = float(probs_t[cover].sum())
        return max(0.0, min(1.0, 1.0 - covered))

    def _action_gain(self, power_t: np.ndarray, center: int, width: int) -> float:
        cover = circular_cover(center=center, width=width, num_beams=self.cfg.num_beams)
        width_idx = self.cfg.widths.index(width)
        gain_scale = self.cfg.width_gain[width_idx]
        return gain_scale * float(power_t[cover].max())

    def plan(
        self,
        beam_probs: np.ndarray | torch.Tensor,
        power_pred: np.ndarray | torch.Tensor,
        prev_center: Optional[int] = None,
    ) -> Dict[str, np.ndarray | List[Tuple[int, int]]]:
        q = beam_probs.detach().cpu().numpy() if isinstance(beam_probs, torch.Tensor) else np.asarray(beam_probs)
        p = power_pred.detach().cpu().numpy() if isinstance(power_pred, torch.Tensor) else np.asarray(power_pred)
        if q.ndim != 2 or p.ndim != 2:
            raise ValueError(f"Expected [T,M] arrays, got q={q.shape}, p={p.shape}")
        horizon, num_beams = q.shape
        if num_beams != self.cfg.num_beams:
            raise ValueError(f"Planner configured for {self.cfg.num_beams} beams, but got {num_beams}")

        candidate_actions: List[List[Tuple[int, int]]] = []
        for t in range(horizon):
            centers = self._candidate_centers(q[t], p[t])
            step_actions: List[Tuple[int, int]] = []
            for center in centers:
                for width in self.cfg.widths:
                    risk = self._action_risk(q[t], center, width)
                    if risk <= self.cfg.risk_budget:
                        step_actions.append((center, width))
            if not step_actions:
                # Relax to the least risky action up to the hard cap; if still none, use widest beam on the most likely center.
                all_actions = [(c, w) for c in centers for w in self.cfg.widths]
                all_actions = sorted(all_actions, key=lambda a: self._action_risk(q[t], a[0], a[1]))
                relaxed = [a for a in all_actions if self._action_risk(q[t], a[0], a[1]) <= self.cfg.hard_risk_cap]
                step_actions = relaxed or [(int(np.argmax(q[t])), max(self.cfg.widths))]
            candidate_actions.append(step_actions)

        # Dynamic programming over the short horizon.
        dp: List[Dict[Tuple[int, int], float]] = [{} for _ in range(horizon)]
        nxt: List[Dict[Tuple[int, int], Optional[Tuple[int, int]]]] = [{} for _ in range(horizon)]

        for action in candidate_actions[-1]:
            center, width = action
            utility = self._action_gain(p[-1], center, width)
            utility -= self.cfg.width_penalty * (width - 1)
            utility -= self.cfg.risk_penalty * max(0.0, self._action_risk(q[-1], center, width) - self.cfg.risk_budget)
            dp[-1][action] = utility
            nxt[-1][action] = None

        for t in range(horizon - 2, -1, -1):
            for action in candidate_actions[t]:
                center, width = action
                base_utility = self._action_gain(p[t], center, width)
                base_utility -= self.cfg.width_penalty * (width - 1)
                base_utility -= self.cfg.risk_penalty * max(0.0, self._action_risk(q[t], center, width) - self.cfg.risk_budget)

                best_value = -1e18
                best_next: Optional[Tuple[int, int]] = None
                for future_action, future_value in dp[t + 1].items():
                    switch_cost = self.cfg.switch_penalty if future_action[0] != center else 0.0
                    value = base_utility - switch_cost + future_value
                    if value > best_value:
                        best_value = value
                        best_next = future_action
                dp[t][action] = best_value
                nxt[t][action] = best_next

        first_actions = candidate_actions[0]
        scored_first = []
        for action in first_actions:
            initial_switch = self.cfg.switch_penalty if (prev_center is not None and action[0] != prev_center) else 0.0
            scored_first.append((dp[0][action] - initial_switch, action))
        _, best_action = max(scored_first, key=lambda x: x[0])

        sequence = [best_action]
        cur = best_action
        for t in range(horizon - 1):
            cur = nxt[t][cur]
            if cur is None:
                break
            sequence.append(cur)

        risks = np.array([self._action_risk(q[t], a[0], a[1]) for t, a in enumerate(sequence)], dtype=np.float32)
        pred_gain = np.array([self._action_gain(p[t], a[0], a[1]) for t, a in enumerate(sequence)], dtype=np.float32)

        return {
            "sequence": sequence,
            "risk_per_step": risks,
            "pred_gain_per_step": pred_gain,
            "first_action": sequence[0],
        }

    def evaluate_realized(
        self,
        sequence: Sequence[Tuple[int, int]],
        power_true: np.ndarray | torch.Tensor,
    ) -> Dict[str, float | np.ndarray]:
        p = power_true.detach().cpu().numpy() if isinstance(power_true, torch.Tensor) else np.asarray(power_true)
        gains = []
        outages = []
        centers = []
        for t, (center, width) in enumerate(sequence):
            cover = circular_cover(center=center, width=width, num_beams=self.cfg.num_beams)
            width_idx = self.cfg.widths.index(width)
            gain_scale = self.cfg.width_gain[width_idx]
            gain = gain_scale * float(p[t, cover].max())
            oracle = float(p[t].max())
            gains.append(gain / max(oracle, 1e-8))
            outages.append(1.0 if gain < self.cfg.outage_threshold * oracle else 0.0)
            centers.append(center)

        longest = 0
        streak = 0
        for flag in outages:
            if flag > 0.5:
                streak += 1
                longest = max(longest, streak)
            else:
                streak = 0

        switch_rate = 0.0
        if len(centers) > 1:
            switch_rate = float(np.mean([1.0 if centers[i] != centers[i - 1] else 0.0 for i in range(1, len(centers))]))

        return {
            "outage": float(np.mean(outages)),
            "longest_outage_streak": float(longest),
            "gain_ratio": float(np.mean(gains)),
            "switch_rate": switch_rate,
            "outage_flags": np.asarray(outages, dtype=np.float32),
            "gain_ratios": np.asarray(gains, dtype=np.float32),
        }
