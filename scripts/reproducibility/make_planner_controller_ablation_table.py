from __future__ import annotations

from pathlib import Path
import json
import math
import re

import numpy as np
import pandas as pd


INPUT_CSV = Path(
    "/path/to/BeamGuard_cache/results/"
    "planner_controller_ablation_anchor/"
    "planner_controller_ablation_anchor.csv"
)

INPUT_JSON = Path(
    "/path/to/BeamGuard_cache/results/"
    "planner_controller_ablation_anchor/"
    "planner_controller_ablation_anchor.json"
)

OUTDIR = INPUT_CSV.parent
OUT_DISPLAY = OUTDIR / "planner_controller_ablation_display.csv"
OUT_TEX = OUTDIR / "planner_controller_ablation_table.tex"
OUT_AUDIT = OUTDIR / "planner_controller_ablation_audit.json"


def normalize(value: object) -> str:
    """Normalize a controller name for robust matching."""
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def canonical_controller(value: object) -> str:
    """
    Map possible controller-name variants to the five canonical names used
    in the manuscript.
    """
    name = normalize(value)

    exact_aliases = {
        "greedy_top1_width1": "greedy_top1_width1",
        "greedy_top1_w1": "greedy_top1_width1",
        "greedy_width1": "greedy_top1_width1",
        "greedy_w1": "greedy_top1_width1",

        "greedy_top1_fixed_width3": "greedy_top1_fixed_width3",
        "greedy_top1_width3": "greedy_top1_fixed_width3",
        "greedy_top1_w3": "greedy_top1_fixed_width3",
        "greedy_width3": "greedy_top1_fixed_width3",
        "greedy_w3": "greedy_top1_fixed_width3",

        "widest_safe_heuristic": "widest_safe_heuristic",
        "widest_safe": "widest_safe_heuristic",
        "safe_widest": "widest_safe_heuristic",

        "no_risk_greedy": "no_risk_greedy",
        "no_risk": "no_risk_greedy",
        "norisk_greedy": "no_risk_greedy",
        "risk_ablated": "no_risk_greedy",
        "risk_ablated_adaptive": "no_risk_greedy",

        "risk_aware_planner": "risk_aware_planner",
        "risk_aware": "risk_aware_planner",
        "beamguard_risk_aware": "risk_aware_planner",
    }

    if name in exact_aliases:
        return exact_aliases[name]

    # Conservative pattern matching for minor naming variations.
    if "widest" in name and "safe" in name:
        return "widest_safe_heuristic"

    if "no_risk" in name or "norisk" in name or "risk_ablated" in name:
        return "no_risk_greedy"

    if "risk_aware" in name and "no_risk" not in name:
        return "risk_aware_planner"

    if "greedy" in name and (
        "width1" in name or name.endswith("_w1") or "fixed_1" in name
    ):
        return "greedy_top1_width1"

    if "greedy" in name and (
        "width3" in name or name.endswith("_w3") or "fixed_3" in name
    ):
        return "greedy_top1_fixed_width3"

    return name


if not INPUT_CSV.exists():
    raise FileNotFoundError(INPUT_CSV)

df = pd.read_csv(INPUT_CSV)

required_columns = [
    "predictor",
    "planner_baseline",
    "checkpoint",
    "n_windows_test",
    "predictor_top1_step1",
    "planner_outage",
    "planner_gain_ratio",
    "planner_switch_rate",
]

missing_columns = [c for c in required_columns if c not in df.columns]
if missing_columns:
    raise KeyError(
        f"Missing required CSV columns: {missing_columns}. "
        f"Available columns: {list(df.columns)}"
    )

df["_controller_key"] = df["planner_baseline"].map(canonical_controller)

expected_order = [
    "greedy_top1_width1",
    "greedy_top1_fixed_width3",
    "widest_safe_heuristic",
    "no_risk_greedy",
    "risk_aware_planner",
]

present = set(df["_controller_key"])
missing_controllers = [x for x in expected_order if x not in present]
extra_controllers = sorted(present - set(expected_order))

print("\n============================================================")
print("CONTROLLER NAME AUDIT")
print("============================================================")
print(
    df[["planner_baseline", "_controller_key"]]
    .drop_duplicates()
    .to_string(index=False)
)
print("\nMissing expected controllers:", missing_controllers)
print("Additional controllers:", extra_controllers)

if missing_controllers:
    raise RuntimeError(
        "Controller comparison is incomplete. Missing rows: "
        f"{missing_controllers}"
    )

# Each expected controller must occur once.
controller_counts = df["_controller_key"].value_counts()
bad_counts = {
    key: int(controller_counts.get(key, 0))
    for key in expected_order
    if int(controller_counts.get(key, 0)) != 1
}

if bad_counts:
    raise RuntimeError(
        "Each expected controller must occur exactly once. "
        f"Unexpected counts: {bad_counts}"
    )

# Retain and order only the five required controllers.
df = (
    df.drop_duplicates(subset=["_controller_key"], keep="last")
    .set_index("_controller_key")
    .loc[expected_order]
    .reset_index()
)

# ------------------------------------------------------------------
# Same-forecaster audit
# ------------------------------------------------------------------
for column in ["predictor", "checkpoint", "n_windows_test"]:
    unique_values = df[column].dropna().astype(str).unique()

    if len(unique_values) != 1:
        raise RuntimeError(
            f"Controller rows do not use one common {column}: "
            f"{list(unique_values)}"
        )

top1_values = pd.to_numeric(
    df["predictor_top1_step1"], errors="coerce"
).to_numpy()

if not np.isfinite(top1_values).all():
    raise RuntimeError("Non-finite predictor Top-1 values were found.")

if float(np.max(top1_values) - np.min(top1_values)) > 1e-12:
    raise RuntimeError(
        "Predictor Top-1 differs across controller rows. "
        "The comparison therefore does not use identical forecaster outputs."
    )

metric_columns = [
    "planner_outage",
    "planner_gain_ratio",
    "planner_switch_rate",
]

for column in metric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

    if not np.isfinite(df[column].to_numpy()).all():
        raise RuntimeError(
            f"Non-finite values were found in {column}."
        )

# Optional outage-streak metrics are retained in the audit if available.
optional_metric_columns = [
    "planner_longest_outage_streak_slots",
    "planner_longest_outage_streak_ms",
]

for column in optional_metric_columns:
    if column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

# ------------------------------------------------------------------
# Manuscript labels
# ------------------------------------------------------------------
controller_labels = {
    "greedy_top1_width1": "Greedy Top-1",
    "greedy_top1_fixed_width3": "Greedy Top-1",
    "widest_safe_heuristic": "Widest-safe heuristic",
    "no_risk_greedy": "Adaptive no-risk",
    "risk_aware_planner": "Risk-aware BeamGuard",
}

controller_rules = {
    "greedy_top1_width1": r"Top-1 center, fixed \(w=1\)",
    "greedy_top1_fixed_width3": r"Top-1 center, fixed \(w=3\)",
    "widest_safe_heuristic": "Widest risk-feasible action",
    "no_risk_greedy": "Adaptive action, risk term removed",
    "risk_aware_planner": "Complete risk-aware planner",
}

display = pd.DataFrame(
    {
        "Controller": df["_controller_key"].map(controller_labels),
        "Controller rule": df["_controller_key"].map(controller_rules),
        "P_out(0.40)": df["planner_outage"].map(
            lambda x: f"{x:.4f}"
        ),
        "R_gain": df["planner_gain_ratio"].map(
            lambda x: f"{x:.4f}"
        ),
        "R_sw": df["planner_switch_rate"].map(
            lambda x: f"{x:.4f}"
        ),
    }
)

# Save a compact display CSV.
display.to_csv(OUT_DISPLAY, index=False)

# ------------------------------------------------------------------
# Create LaTeX table
# ------------------------------------------------------------------
latex_lines = [
    r"\begin{table*}[!t]",
    r"\caption{Same-Forecaster Greedy and Risk-Ablation Controller Comparison}",
    r"\label{tab:planner_controller_ablation}",
    r"\centering",
    r"\footnotesize",
    r"\setlength{\tabcolsep}{3pt}",
    r"\renewcommand{\arraystretch}{1.08}",
    r"\begin{tabular}{|l|l|c|c|c|}",
    r"\hline",
    r"\textbf{Controller} & \textbf{Controller Rule} & "
    r"\(\boldsymbol{P_{\mathrm{out}}(0.40)\downarrow}\) & "
    r"\(\boldsymbol{R_{\mathrm{gain}}\uparrow}\) & "
    r"\(\boldsymbol{R_{\mathrm{sw}}\downarrow}\) \\",
    r"\hline",
]

for _, row in display.iterrows():
    latex_lines.extend(
        [
            f"{row['Controller']} & {row['Controller rule']} & "
            f"{row['P_out(0.40)']} & {row['R_gain']} & "
            f"{row['R_sw']} \\\\",
            r"\hline",
        ]
    )

latex_lines.extend(
    [
        r"\end{tabular}",
        "",
        r"\vspace{2pt}",
        r"\begin{minipage}{0.97\textwidth}",
        r"\footnotesize",
        r"\textit{Note:} All controller variants use the same trained "
        r"forecaster, checkpoint, test windows, selected beam posterior, "
        r"and auxiliary power prediction. Only the controller decision "
        r"rule is changed. \(P_{\mathrm{out}}(0.40)\) is the "
        r"threshold-based empirical outage probability, "
        r"\(R_{\mathrm{gain}}\) is the normalized covered-power gain "
        r"ratio, and \(R_{\mathrm{sw}}\) is the beam-center switching rate.",
        r"\end{minipage}",
        r"\end{table*}",
    ]
)

OUT_TEX.write_text(
    "\n".join(latex_lines) + "\n",
    encoding="utf-8",
)

# ------------------------------------------------------------------
# Save reproducibility audit
# ------------------------------------------------------------------
audit = {
    "input_csv": str(INPUT_CSV),
    "input_json": str(INPUT_JSON) if INPUT_JSON.exists() else None,
    "n_controller_rows": int(len(df)),
    "controller_order": expected_order,
    "common_predictor": str(df["predictor"].iloc[0]),
    "common_checkpoint": str(df["checkpoint"].iloc[0]),
    "common_n_windows_test": int(df["n_windows_test"].iloc[0]),
    "common_predictor_top1_step1": float(top1_values[0]),
    "all_required_metrics_finite": True,
    "extra_controller_names": extra_controllers,
}

if "planner_longest_outage_streak_slots" in df.columns:
    audit["longest_outage_streak_slots"] = {
        str(key): float(value)
        for key, value in zip(
            df["_controller_key"],
            df["planner_longest_outage_streak_slots"],
        )
        if math.isfinite(float(value))
    }

if "planner_longest_outage_streak_ms" in df.columns:
    audit["longest_outage_streak_ms"] = {
        str(key): float(value)
        for key, value in zip(
            df["_controller_key"],
            df["planner_longest_outage_streak_ms"],
        )
        if math.isfinite(float(value))
    }

OUT_AUDIT.write_text(
    json.dumps(audit, indent=2),
    encoding="utf-8",
)

print("\n============================================================")
print("PLANNER-CONTROLLER ABLATION")
print("============================================================")
print(display.to_string(index=False))

print("\nSame-forecaster audit:")
print("  predictor:", audit["common_predictor"])
print("  checkpoint:", audit["common_checkpoint"])
print("  n_windows_test:", audit["common_n_windows_test"])
print(
    "  predictor_top1_step1:",
    f"{audit['common_predictor_top1_step1']:.6f}",
)

print("\nSUCCESS: All five controller baselines are present.")
print("SUCCESS: All controllers use identical predictor/test inputs.")
print("SUCCESS: All planner metrics are finite.")

print("\nSaved:")
print(OUT_DISPLAY)
print(OUT_TEX)
print(OUT_AUDIT)
