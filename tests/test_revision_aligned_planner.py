from __future__ import annotations

import numpy as np

from beamguard.baselines.planner_baselines import evaluate_planner_baselines
from beamguard.models.planner import PlannerConfig, RiskAwareBeamPlanner, ordered_cover


def test_ordered_cover_clips_boundaries() -> None:
    assert ordered_cover(0, 3, 64) == [0, 1]
    assert ordered_cover(63, 3, 64) == [62, 63]
    assert ordered_cover(32, 5, 64) == [30, 31, 32, 33, 34]


def test_candidate_union_contains_both_top_k_sets() -> None:
    planner = RiskAwareBeamPlanner(PlannerConfig())
    q = np.zeros(64)
    p = np.zeros(64)
    q[:10] = np.arange(100.0, 90.0, -1.0)
    p[10:20] = np.arange(100.0, 90.0, -1.0)
    centers = planner._candidate_centers(q, p)
    assert set(range(20)).issubset(set(centers))


def test_hard_screen_and_minimum_risk_fallback() -> None:
    cfg = PlannerConfig(hard_risk_cap=0.0, risk_budget=0.0)
    planner = RiskAwareBeamPlanner(cfg)
    q = np.full((1, 64), 1.0 / 64.0)
    p = np.linspace(0.0, 1.0, 64)[None, :]
    result = planner.plan(q, p)
    assert len(result["sequence"]) == 1
    assert tuple(result["first_action"]) in result["sequence"]


def test_planner_and_baselines_smoke() -> None:
    planner = RiskAwareBeamPlanner(PlannerConfig())
    q = np.full((5, 64), 1.0 / 64.0)
    p = np.tile(np.linspace(0.0, 1.0, 64), (5, 1))
    plan = planner.plan(q, p, prev_center=10)
    assert len(plan["sequence"]) == 5
    assert len(plan["risk_per_step"]) == 5

    out = evaluate_planner_baselines(
        [
            "greedy_top1_width1",
            "greedy_top1_fixed_width3",
            "widest_safe_heuristic",
            "no_risk_greedy",
            "risk_aware_planner",
        ],
        q,
        p,
        p,
        prev_center=10,
        planner=planner,
    )
    assert set(out) == {
        "greedy_top1_width1",
        "greedy_top1_fixed_width3",
        "widest_safe_heuristic",
        "no_risk_greedy",
        "risk_aware_planner",
    }


def test_realized_coverage_does_not_wrap() -> None:
    planner = RiskAwareBeamPlanner(PlannerConfig())
    power = np.zeros((1, 64))
    power[0, 63] = 1.0
    realized = planner.evaluate_realized([(0, 3)], power)
    assert realized["coverage_miss_rate"] == 1.0


def test_fixed_width_config_uses_canonical_gain_mapping() -> None:
    planner = RiskAwareBeamPlanner(
        PlannerConfig(widths=(3,), width_gain=(1.0, 0.95, 0.90))
    )
    power = np.ones(64)
    assert np.isclose(planner._action_gain(power, center=10, width=3), 0.95)
