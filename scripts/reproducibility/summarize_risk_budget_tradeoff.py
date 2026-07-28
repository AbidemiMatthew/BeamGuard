from pathlib import Path
import pandas as pd
import numpy as np

# ------------------------------------------------------------
# Locate the completed Stage-7 risk-sweep summary
# ------------------------------------------------------------
candidates = [
    Path(
        "/path/to/BeamGuard_cache/results/"
        "stage7_risk_sweep_merged/suite_summary.csv"
    ),
    Path(
        "/path/to/BeamGuard_cache/results/"
        "publication_evidence_v1/summaries/"
        "stage7_risk_sweep_merged__suite_summary.csv"
    ),
]

csv_path = next(
    (p for p in candidates if p.exists() and p.stat().st_size > 0),
    None,
)

if csv_path is None:
    raise FileNotFoundError(
        "Could not find the completed Stage-7 risk-sweep summary.\nChecked:\n"
        + "\n".join(str(p) for p in candidates)
    )

df = pd.read_csv(csv_path)

print("Loaded:", csv_path)
print("Rows:", len(df))


def find_col(candidates):
    for name in candidates:
        if name in df.columns:
            return name

    lower_map = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lower_map:
            return lower_map[name.lower()]

    return None


protocol_col = find_col(["protocol"])
modalities_col = find_col(["modalities", "modality_set"])
budget_col = find_col(["power_budget_L", "L"])
risk_col = find_col(["risk_budget", "beta"])
seed_col = find_col(["seed"])

outage_col = find_col([
    "planner_outage",
    "planner_outage_prob",
    "outage",
    "P_out",
])

gain_col = find_col([
    "planner_gain_ratio",
    "gain_ratio",
    "R_gain",
])

switch_col = find_col([
    "planner_switch_rate",
    "switch_rate",
    "switching_rate",
    "R_sw",
])

required = {
    "modalities": modalities_col,
    "risk budget": risk_col,
    "seed": seed_col,
    "outage": outage_col,
    "gain ratio": gain_col,
    "switching rate": switch_col,
}

missing = [name for name, col in required.items() if col is None]
if missing:
    raise KeyError(
        f"Missing required columns: {missing}\n"
        f"Available columns: {list(df.columns)}"
    )

# ------------------------------------------------------------
# Normalize and filter the intended risk-sweep rows
# ------------------------------------------------------------
for col in [risk_col, outage_col, gain_col, switch_col]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df[seed_col] = pd.to_numeric(df[seed_col], errors="coerce")

if budget_col is not None:
    df[budget_col] = pd.to_numeric(df[budget_col], errors="coerce")

if protocol_col is not None:
    df = df[df[protocol_col].astype(str) == "joint_day_night"].copy()

valid_modalities = [
    "gps+lidar+power",
    "image+radar+lidar+gps+power",
]

df = df[df[modalities_col].isin(valid_modalities)].copy()
df = df[df[risk_col].round(2).isin([0.05, 0.10, 0.15])].copy()

if budget_col is not None:
    df = df[df[budget_col].astype(int) == 64].copy()

# Remove duplicate experiment rows if overlapping summaries exist.
dedup_cols = [modalities_col, risk_col, seed_col]
df = (
    df.drop_duplicates(subset=dedup_cols, keep="last")
      .sort_values(dedup_cols)
      .reset_index(drop=True)
)

for col in [outage_col, gain_col, switch_col]:
    if not np.isfinite(df[col].to_numpy()).all():
        raise RuntimeError(f"Non-finite values found in {col}")

# ------------------------------------------------------------
# Aggregate mean, standard deviation, and seed count
# ------------------------------------------------------------
summary = (
    df.groupby([modalities_col, risk_col], dropna=False)
      .agg(
          outage_mean=(outage_col, "mean"),
          outage_std=(outage_col, "std"),
          gain_mean=(gain_col, "mean"),
          gain_std=(gain_col, "std"),
          switch_mean=(switch_col, "mean"),
          switch_std=(switch_col, "std"),
          n_seeds=(seed_col, "nunique"),
      )
      .reset_index()
)

def pretty_regime(value):
    mapping = {
        "gps+lidar+power": "G+Lid+Pwr",
        "image+radar+lidar+gps+power": "C+R+Lid+G+Pwr",
    }
    return mapping.get(str(value), str(value))

summary["Regime"] = summary[modalities_col].map(pretty_regime)
summary["beta"] = summary[risk_col]

regime_order = {
    "G+Lid+Pwr": 0,
    "C+R+Lid+G+Pwr": 1,
}

summary["regime_order"] = summary["Regime"].map(regime_order).fillna(99)
summary = (
    summary.sort_values(["regime_order", "beta"])
           .drop(columns=["regime_order"])
           .reset_index(drop=True)
)

def fmt(mean, std):
    return f"{mean:.4f} ± {std:.4f}"

display = pd.DataFrame({
    "Regime": summary["Regime"],
    "beta": summary["beta"].map(lambda x: f"{x:.2f}"),
    "P_out(0.40)": [
        fmt(m, s)
        for m, s in zip(summary["outage_mean"], summary["outage_std"])
    ],
    "R_gain": [
        fmt(m, s)
        for m, s in zip(summary["gain_mean"], summary["gain_std"])
    ],
    "R_sw": [
        fmt(m, s)
        for m, s in zip(summary["switch_mean"], summary["switch_std"])
    ],
    "Seeds": summary["n_seeds"].astype(int),
})

# ------------------------------------------------------------
# Quantify the endpoint changes: beta = 0.05 -> beta = 0.15
# ------------------------------------------------------------
change_rows = []

for regime, group in summary.groupby("Regime"):
    group = group.sort_values("beta")

    low = group[np.isclose(group["beta"], 0.05)]
    high = group[np.isclose(group["beta"], 0.15)]

    if low.empty or high.empty:
        continue

    low = low.iloc[0]
    high = high.iloc[0]

    switch_reduction = (
        100.0 * (low["switch_mean"] - high["switch_mean"])
        / low["switch_mean"]
        if low["switch_mean"] != 0
        else np.nan
    )

    change_rows.append({
        "Regime": regime,
        "P_out_beta005": low["outage_mean"],
        "P_out_beta015": high["outage_mean"],
        "P_out_absolute_change": (
            high["outage_mean"] - low["outage_mean"]
        ),
        "R_gain_beta005": low["gain_mean"],
        "R_gain_beta015": high["gain_mean"],
        "R_gain_absolute_change": (
            high["gain_mean"] - low["gain_mean"]
        ),
        "R_sw_beta005": low["switch_mean"],
        "R_sw_beta015": high["switch_mean"],
        "R_sw_reduction_percent": switch_reduction,
    })

changes = pd.DataFrame(change_rows)

# ------------------------------------------------------------
# Save outputs
# ------------------------------------------------------------
outdir = Path(
    "/path/to/BeamGuard_cache/results/"
    "stage7_risk_sweep_merged/quantitative_tradeoff"
)
outdir.mkdir(parents=True, exist_ok=True)

summary.to_csv(
    outdir / "risk_budget_tradeoff_raw.csv",
    index=False,
)

display.to_csv(
    outdir / "risk_budget_tradeoff_display.csv",
    index=False,
)

changes.to_csv(
    outdir / "risk_budget_endpoint_changes.csv",
    index=False,
)

print("\n============================================================")
print("RISK-BUDGET QUANTITATIVE SUMMARY")
print("============================================================")
print(display.to_string(index=False))

print("\n============================================================")
print("BETA 0.05 TO 0.15 ENDPOINT CHANGES")
print("============================================================")
print(changes.to_string(index=False))

# ------------------------------------------------------------
# Check whether fallback/screening diagnostics were logged
# ------------------------------------------------------------
diagnostic_tokens = [
    "fallback",
    "screen",
    "feasible",
    "selected_risk",
    "selected_rho",
    "risk_active",
    "penalty_active",
    "avg_width",
    "mean_width",
    "width_count",
]

diagnostic_cols = [
    col for col in df.columns
    if any(token in col.lower() for token in diagnostic_tokens)
]

print("\n============================================================")
print("AVAILABLE FALLBACK / SCREEN / WIDTH DIAGNOSTICS")
print("============================================================")

if diagnostic_cols:
    for col in diagnostic_cols:
        print(" ", col)
else:
    print(
        "No fallback/screen-activation or selected-width diagnostics "
        "are stored in the Stage-7 summary."
    )
    print(
        "Do not claim a measured fallback activation rate unless a "
        "planner-only diagnostic is run."
    )

print("\nSaved:")
print(outdir / "risk_budget_tradeoff_raw.csv")
print(outdir / "risk_budget_tradeoff_display.csv")
print(outdir / "risk_budget_endpoint_changes.csv")
