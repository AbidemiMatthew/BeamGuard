from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class PlannerConfig:
    """Configuration for the deterministic BeamGuard planner."""

    num_beams: int = 64
    widths: Tuple[int, ...] = (1, 3, 5)
    width_gain: Tuple[float, ...] = (1.0, 0.95, 0.90)
    top_k_centers: int = 10
    outage_threshold: float = 0.40
    risk_budget: float = 0.10
    switch_penalty: float = 0.02
    width_penalty: float = 0.01
    risk_penalty: float = 0.50
    hard_risk_cap: float = 0.50

    def __post_init__(self) -> None:
        if self.num_beams <= 0:
            raise ValueError("num_beams must be positive")
        if not self.widths:
            raise ValueError("widths must not be empty")
        if len(self.width_gain) not in {len(self.widths), 3}:
            raise ValueError(
                "width_gain must either match widths or provide canonical gains for widths (1,3,5)"
            )
        if len(self.width_gain) == 3 and not set(self.widths).issubset({1, 3, 5}):
            raise ValueError(
                "three-entry width_gain is only valid when widths are drawn from (1,3,5)"
            )
        if any(width <= 0 or width % 2 == 0 for width in self.widths):
            raise ValueError("all virtual beamwidths must be positive odd integers")
        if any(width > self.num_beams for width in self.widths):
            raise ValueError("virtual beamwidth cannot exceed num_beams")
        if self.top_k_centers <= 0:
            raise ValueError("top_k_centers must be positive")
        if not 0.0 <= self.risk_budget <= 1.0:
            raise ValueError("risk_budget must lie in [0, 1]")
        if not 0.0 <= self.hard_risk_cap <= 1.0:
            raise ValueError("hard_risk_cap must lie in [0, 1]")
        if any(scale < 0.0 for scale in self.width_gain):
            raise ValueError("width_gain values must be non-negative")


def ordered_cover(center: int, width: int, num_beams: int) -> List[int]:
    """Return finite ordered-codebook coverage, clipped at the FoV boundaries.

    The codebook is not circular. For example, with ``num_beams=64``, width 3
    around center 0 covers [0, 1], never beam 63.
    """

    if num_beams <= 0:
        raise ValueError("num_beams must be positive")
    if not 0 <= int(center) < num_beams:
        raise ValueError(f"center must lie in [0, {num_beams - 1}], got {center}")
    if width <= 0 or width % 2 == 0:
        raise ValueError("width must be a positive odd integer")
    if width > num_beams:
        raise ValueError("width cannot exceed num_beams")

    radius = width // 2
    start = max(0, int(center) - radius)
    stop = min(num_beams, int(center) + radius + 1)
    return list(range(start, stop))


class RiskAwareBeamPlanner:
    """Deterministic one-step BeamGuard planner with receding-horizon output.

    At each forecast step, the planner independently constructs the union of
    posterior-ranked and auxiliary-power-ranked center candidates, evaluates
    all allowed virtual beamwidths, applies the hard risk screen, and maximizes
    the current-step BeamGuard score. It does not perform horizon-wide dynamic
    programming. ``plan`` returns a diagnostic sequence obtained by applying
    the same one-step rule successively across the supplied forecast horizon;
    ``first_action`` is the action executed by the receding-horizon controller.
    """

    def __init__(self, cfg: PlannerConfig) -> None:
        self.cfg = cfg
        if len(cfg.width_gain) == len(cfg.widths):
            self._gain_by_width = dict(zip(cfg.widths, cfg.width_gain))
        else:
            # Width-ablation configs may retain the canonical three gains even
            # when only one or two widths are active. Map by width identity,
            # not by the position inside the reduced width tuple.
            canonical = dict(zip((1, 3, 5), cfg.width_gain))
            self._gain_by_width = {width: canonical[width] for width in cfg.widths}

    @staticmethod
    def _to_numpy(x: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def _validate_vector(self, values: np.ndarray, name: str) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        if arr.shape != (self.cfg.num_beams,):
            raise ValueError(
                f"{name} must contain {self.cfg.num_beams} entries, got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values")
        return arr

    def _candidate_centers(
        self,
        probs_t: np.ndarray,
        power_t: np.ndarray,
    ) -> List[int]:
        """Unique union of posterior and predicted-power top-K center indices."""

        probs = self._validate_vector(probs_t, "probs_t")
        power = self._validate_vector(power_t, "power_t")
        k = min(self.cfg.top_k_centers, self.cfg.num_beams)

        # Stable sorting makes tie handling reproducible: lower beam indices are
        # retained first when values are equal.
        from_probs = np.argsort(-probs, kind="mergesort")[:k]
        from_power = np.argsort(-power, kind="mergesort")[:k]

        centers: List[int] = []
        seen: set[int] = set()
        for raw_center in np.concatenate((from_probs, from_power)):
            center = int(raw_center)
            if center not in seen:
                seen.add(center)
                centers.append(center)
        return centers

    def _action_risk(self, probs_t: np.ndarray, center: int, width: int) -> float:
        probs = self._validate_vector(probs_t, "probs_t")
        cover = ordered_cover(center=center, width=width, num_beams=self.cfg.num_beams)
        covered = float(probs[cover].sum())
        return float(np.clip(1.0 - covered, 0.0, 1.0))

    def _action_gain(self, power_t: np.ndarray, center: int, width: int) -> float:
        power = self._validate_vector(power_t, "power_t")
        if width not in self._gain_by_width:
            raise ValueError(f"unsupported width {width}; expected one of {self.cfg.widths}")
        cover = ordered_cover(center=center, width=width, num_beams=self.cfg.num_beams)
        raw_gain = float(np.max(power[cover]))
        return float(self._gain_by_width[width] * raw_gain)

    def _action_score(
        self,
        probs_t: np.ndarray,
        power_t: np.ndarray,
        center: int,
        width: int,
        prev_center: Optional[int],
    ) -> float:
        risk = self._action_risk(probs_t, center, width)
        score = self._action_gain(power_t, center, width)
        score -= self.cfg.width_penalty * float(width - 1)
        score -= self.cfg.risk_penalty * max(0.0, risk - self.cfg.risk_budget)
        if prev_center is not None and center != prev_center:
            score -= self.cfg.switch_penalty
        return float(score)

    def _select_action(
        self,
        probs_t: np.ndarray,
        power_t: np.ndarray,
        prev_center: Optional[int],
    ) -> Tuple[Tuple[int, int], float, float, float]:
        centers = self._candidate_centers(probs_t, power_t)
        if not centers:
            raise RuntimeError("candidate-center construction returned no centers")

        records: List[Tuple[int, int, float, float, float]] = []
        for center in centers:
            for width in self.cfg.widths:
                risk = self._action_risk(probs_t, center, width)
                gain = self._action_gain(power_t, center, width)
                score = self._action_score(
                    probs_t,
                    power_t,
                    center,
                    width,
                    prev_center,
                )
                records.append((center, width, risk, gain, score))

        feasible = [r for r in records if r[2] <= self.cfg.hard_risk_cap]
        if feasible:
            # Maximize score; deterministic ties favor lower risk, narrower
            # coverage, and then lower center index.
            chosen = max(feasible, key=lambda r: (r[4], -r[2], -r[1], -r[0]))
        else:
            # Required fallback: select the minimum-risk candidate. Ties favor
            # higher score, then narrower coverage and lower center index.
            chosen = min(records, key=lambda r: (r[2], -r[4], r[1], r[0]))

        center, width, risk, gain, score = chosen
        return (center, width), float(risk), float(gain), float(score)

    def plan(
        self,
        beam_probs: np.ndarray | torch.Tensor,
        power_pred: np.ndarray | torch.Tensor,
        prev_center: Optional[int] = None,
    ) -> Dict[str, np.ndarray | List[Tuple[int, int]] | Tuple[int, int]]:
        q = np.asarray(self._to_numpy(beam_probs), dtype=np.float64)
        p = np.asarray(self._to_numpy(power_pred), dtype=np.float64)
        if q.ndim != 2 or p.ndim != 2:
            raise ValueError(f"Expected [T,M] arrays, got q={q.shape}, p={p.shape}")
        if q.shape != p.shape:
            raise ValueError(f"beam_probs and power_pred shapes differ: {q.shape} vs {p.shape}")
        if q.shape[0] < 1:
            raise ValueError("forecast horizon must contain at least one step")
        if q.shape[1] != self.cfg.num_beams:
            raise ValueError(
                f"Planner configured for {self.cfg.num_beams} beams, but got {q.shape[1]}"
            )
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(p)):
            raise ValueError("planner inputs contain non-finite values")

        sequence: List[Tuple[int, int]] = []
        risks: List[float] = []
        pred_gains: List[float] = []
        scores: List[float] = []
        current_prev = prev_center

        for step in range(q.shape[0]):
            action, risk, gain, score = self._select_action(
                probs_t=q[step],
                power_t=p[step],
                prev_center=current_prev,
            )
            sequence.append(action)
            risks.append(risk)
            pred_gains.append(gain)
            scores.append(score)
            current_prev = action[0]

        return {
            "sequence": sequence,
            "risk_per_step": np.asarray(risks, dtype=np.float32),
            "pred_gain_per_step": np.asarray(pred_gains, dtype=np.float32),
            "score_per_step": np.asarray(scores, dtype=np.float32),
            "first_action": sequence[0],
        }

    def evaluate_realized(
        self,
        sequence: Sequence[Tuple[int, int]],
        power_true: np.ndarray | torch.Tensor,
    ) -> Dict[str, float | np.ndarray]:
        p = np.asarray(self._to_numpy(power_true), dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != self.cfg.num_beams:
            raise ValueError(
                f"power_true must have shape [T,{self.cfg.num_beams}], got {p.shape}"
            )
        if len(sequence) < 1:
            raise ValueError("sequence must contain at least one action")
        if len(sequence) > p.shape[0]:
            raise ValueError(
                f"sequence has {len(sequence)} actions but power_true has only {p.shape[0]} steps"
            )
        if not np.all(np.isfinite(p)):
            raise ValueError("power_true contains non-finite values")

        gains: List[float] = []
        outages: List[float] = []
        coverage_misses: List[float] = []
        centers: List[int] = []
        selected_widths: List[int] = []

        for step, (center, width) in enumerate(sequence):
            cover = ordered_cover(
                center=center,
                width=width,
                num_beams=self.cfg.num_beams,
            )
            gain = self._gain_by_width[width] * float(np.max(p[step, cover]))
            oracle = float(np.max(p[step]))
            gains.append(gain / max(oracle, 1e-8))
            outages.append(1.0 if gain < self.cfg.outage_threshold * oracle else 0.0)
            best_beam = int(np.argmax(p[step]))
            coverage_misses.append(1.0 if best_beam not in cover else 0.0)
            centers.append(int(center))
            selected_widths.append(int(width))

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
            switch_rate = float(
                np.mean(
                    [
                        1.0 if centers[index] != centers[index - 1] else 0.0
                        for index in range(1, len(centers))
                    ]
                )
            )

        return {
            "outage": float(np.mean(outages)),
            "longest_outage_streak": float(longest),
            "gain_ratio": float(np.mean(gains)),
            "switch_rate": switch_rate,
            "coverage_miss_rate": float(np.mean(coverage_misses)),
            "mean_selected_width": float(np.mean(selected_widths)),
            "outage_flags": np.asarray(outages, dtype=np.float32),
            "coverage_miss_flags": np.asarray(coverage_misses, dtype=np.float32),
            "gain_ratios": np.asarray(gains, dtype=np.float32),
        }
