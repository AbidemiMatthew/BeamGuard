#!/usr/bin/env python3
"""Repository-wide audit for the revision-aligned BeamGuard planner.

Checks:
- M=64, widths=(1,3,5), K_c=10
- finite ordered codebook coverage without wrap-around
- posterior/power top-K candidate union
- soft risk budget plus hard screen and minimum-risk fallback
- no active circular-cover or horizon-DP implementation
- planner baseline helpers use the same ordered coverage
- planner YAML files use top_k_centers: 10
- one-step and baseline smoke tests
"""
from __future__ import annotations

import argparse
import importlib
import re
import sys
from pathlib import Path

import numpy as np


def fail(messages: list[str]) -> None:
    print("\nREVISION-ALIGNMENT AUDIT V2: FAIL")
    for message in messages:
        print(f"  - {message}")
    raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    args = parser.parse_args()
    repo = args.repo.expanduser().resolve()
    planner_path = repo / "beamguard" / "models" / "planner.py"
    baseline_path = repo / "beamguard" / "baselines" / "planner_baselines.py"

    problems: list[str] = []
    if not planner_path.is_file():
        fail([f"Planner source not found: {planner_path}"])
    if not baseline_path.is_file():
        problems.append(f"Planner baseline source not found: {baseline_path}")

    planner_source = planner_path.read_text(encoding="utf-8", errors="replace")
    baseline_source = (
        baseline_path.read_text(encoding="utf-8", errors="replace")
        if baseline_path.is_file()
        else ""
    )

    forbidden = {
        "obsolete circular-cover implementation remains": r"\bcircular_cover\b",
        "modulo-based beam wrap-around remains in planner": r"%\s*(?:num_beams|self\.cfg\.num_beams|m\b)",
        "horizon-wide dynamic-programming planner remains": r"dynamic programming over the short horizon|\bdp\s*:\s*list|\bdp\s*=",
    }
    combined = planner_source + "\n" + baseline_source
    for description, pattern in forbidden.items():
        if re.search(pattern, combined, flags=re.IGNORECASE):
            problems.append(description)

    if "ordered_cover" not in planner_source:
        problems.append("ordered_cover is not defined in planner.py")
    if baseline_path.is_file() and "ordered_cover" not in baseline_source:
        problems.append("planner baselines do not use ordered_cover")

    # All committed experiment configs that specify K_c must use the locked value 10.
    for cfg_path in sorted((repo / "configs").rglob("*.y*ml")) if (repo / "configs").is_dir() else []:
        text = cfg_path.read_text(encoding="utf-8", errors="replace")
        for match in re.finditer(r"^\s*top_k_centers\s*:\s*(\d+)\s*(?:#.*)?$", text, flags=re.MULTILINE):
            value = int(match.group(1))
            if value != 10:
                problems.append(f"{cfg_path.relative_to(repo)} sets top_k_centers={value}; expected 10")

    # Import repository code, not an installed package.
    sys.path.insert(0, str(repo))
    try:
        planner_mod = importlib.import_module("beamguard.models.planner")
        baseline_mod = importlib.import_module("beamguard.baselines.planner_baselines")
        PlannerConfig = getattr(planner_mod, "PlannerConfig")
        Planner = getattr(planner_mod, "RiskAwareBeamPlanner")
        ordered_cover = getattr(planner_mod, "ordered_cover")
        cfg = PlannerConfig()
        planner = Planner(cfg)
    except Exception as exc:  # noqa: BLE001
        problems.append(f"could not import revised planner: {exc!r}")
        fail(problems)

    if cfg.num_beams != 64:
        problems.append(f"PlannerConfig.num_beams={cfg.num_beams!r}; expected 64")
    if tuple(cfg.widths) != (1, 3, 5):
        problems.append(f"PlannerConfig.widths={cfg.widths!r}; expected (1, 3, 5)")
    if cfg.top_k_centers != 10:
        problems.append(f"PlannerConfig.top_k_centers={cfg.top_k_centers!r}; expected 10")
    if abs(float(cfg.hard_risk_cap) - 0.50) > 1e-12:
        problems.append(f"PlannerConfig.hard_risk_cap={cfg.hard_risk_cap!r}; expected 0.50")

    try:
        if ordered_cover(0, 3, 64) != [0, 1]:
            problems.append("width-3 coverage at center 0 is not [0, 1]")
        if ordered_cover(63, 3, 64) != [62, 63]:
            problems.append("width-3 coverage at center 63 is not [62, 63]")
        if ordered_cover(32, 5, 64) != [30, 31, 32, 33, 34]:
            problems.append("interior width-5 coverage is incorrect")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"ordered-cover test failed: {exc!r}")

    q = np.zeros(64, dtype=np.float64)
    p = np.zeros(64, dtype=np.float64)
    q[:10] = np.arange(100.0, 90.0, -1.0)
    p[10:20] = np.arange(100.0, 90.0, -1.0)
    try:
        centers = list(planner._candidate_centers(q, p))
        if not set(range(20)).issubset(set(centers)):
            problems.append("candidate set is not the posterior/power top-K union")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"candidate-union test failed: {exc!r}")

    try:
        probs = np.full((5, 64), 1.0 / 64.0, dtype=np.float64)
        power = np.tile(np.linspace(0.0, 1.0, 64), (5, 1))
        result = planner.plan(probs, power, prev_center=10)
        if len(result.get("sequence", [])) != 5:
            problems.append("planner does not return one independently selected action per forecast step")
        if "first_action" not in result:
            problems.append("planner.plan does not return first_action")

        names = [
            "greedy_top1_width1",
            "greedy_top1_fixed_width3",
            "widest_safe_heuristic",
            "no_risk_greedy",
            "risk_aware_planner",
        ]
        baseline_out = baseline_mod.evaluate_planner_baselines(
            names,
            probs,
            power,
            power,
            prev_center=10,
            planner=planner,
        )
        if set(baseline_out) != set(names):
            problems.append("planner baseline smoke test returned an incomplete set")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"planner/baseline smoke test failed: {exc!r}")

    if problems:
        fail(problems)

    print("REVISION-ALIGNMENT AUDIT V2: PASS")
    print(f"  repo: {repo}")
    print("  M=64, widths=(1,3,5), K_c=10, rho_max=0.50")
    print("  finite ordered coverage confirmed")
    print("  posterior/power top-K candidate union confirmed")
    print("  hard screen and one-step receding policy import successfully")
    print("  planner baselines use ordered coverage")
    print("  no active circular-cover or horizon-DP implementation found")


if __name__ == "__main__":
    main()
