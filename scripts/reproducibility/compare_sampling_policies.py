import pandas as pd
from pathlib import Path

uniform_candidates = [
    Path("/path/to/BeamGuard_cache/results/stage5_multiseed_budget_sweep_merged/suite_summary.csv"),
    Path("/path/to/BeamGuard_cache/results/publication_evidence_v1/summaries/stage5_multiseed_budget_sweep_merged__suite_summary.csv"),
]

local_candidates = [
    Path("/path/to/BeamGuard_cache/results/stage5_sampling_policy_local_merged/suite_summary.csv"),
    Path("/path/to/BeamGuard_cache/results/stage5_sampling_policy_local/suite_summary.csv"),
]

def first_existing(paths):
    for p in paths:
        if p.exists() and p.stat().st_size > 0:
            return p
    return None

uniform_csv = first_existing(uniform_candidates)
local_csv = first_existing(local_candidates)

if uniform_csv is None:
    raise FileNotFoundError("Could not find uniform Stage-5 summary.")
if local_csv is None:
    raise FileNotFoundError("Could not find local sampling-policy summary.")

print("Uniform:", uniform_csv)
print("Local:  ", local_csv)

u = pd.read_csv(uniform_csv)
l = pd.read_csv(local_csv)

u["sampling_policy"] = "uniform"
l["sampling_policy"] = "local"

df = pd.concat([u, l], ignore_index=True)

def find_col(candidates):
    for c in candidates:
        if c in df.columns:
            return c
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    return None

top1_col = find_col(["test_calibrated.top1", "test_selected.top1", "top1", "predictor_top1"])
top3_col = find_col(["test_calibrated.top3", "test_selected.top3", "top3", "predictor_top3"])
top5_col = find_col(["test_calibrated.top5", "test_selected.top5", "top5", "predictor_top5"])
out_col = find_col(["planner_outage", "outage", "planner_outage_prob"])
gain_col = find_col(["planner_gain_ratio", "gain_ratio"])
sw_col = find_col(["planner_switch_rate", "switch_rate"])

rename = {
    top1_col: "Top-1",
    top3_col: "Top-3",
    top5_col: "Top-5",
    out_col: "P_out",
    gain_col: "R_gain",
    sw_col: "R_sw",
}
rename = {k: v for k, v in rename.items() if k is not None}

metric_cols = list(rename.keys())
for c in metric_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.rename(columns=rename)

valid_modalities = [
    "gps+power",
    "gps+lidar+power",
    "image+radar+lidar+gps+power",
]

df = df[
    df["modalities"].isin(valid_modalities)
    & df["power_budget_L"].isin([8, 16, 32])
].copy()

metrics = [m for m in ["Top-1", "Top-3", "Top-5", "P_out", "R_gain", "R_sw"] if m in df.columns]

summary = (
    df.groupby(["sampling_policy", "modalities", "power_budget_L"], dropna=False)[metrics]
    .agg(["mean", "std", "count"])
    .reset_index()
)

summary.columns = [
    "_".join([str(x) for x in col if str(x) != ""]).rstrip("_")
    if isinstance(col, tuple)
    else str(col)
    for col in summary.columns
]

def pretty_mod(s):
    return {
        "gps+power": "G+Pwr",
        "gps+lidar+power": "G+Lid+Pwr",
        "image+radar+lidar+gps+power": "C+R+Lid+G+Pwr",
    }.get(s, s)

display_rows = []
for _, r in summary.iterrows():
    row = {
        "Policy": r["sampling_policy"],
        "Regime": pretty_mod(r["modalities"]),
        "L": int(r["power_budget_L"]),
    }
    for m in metrics:
        mean = r[f"{m}_mean"]
        std = r[f"{m}_std"]
        if pd.isna(std):
            row[m] = f"{mean:.4f}"
        else:
            row[m] = f"{mean:.4f} ± {std:.4f}"
    display_rows.append(row)

display = pd.DataFrame(display_rows)
display = display.sort_values(["L", "Regime", "Policy"]).reset_index(drop=True)

outdir = Path("/path/to/BeamGuard_cache/results/sampling_policy_sensitivity")
outdir.mkdir(parents=True, exist_ok=True)

summary.to_csv(outdir / "sampling_policy_sensitivity_raw.csv", index=False)
display.to_csv(outdir / "sampling_policy_sensitivity_display.csv", index=False)

print("\n============================================================")
print("SAMPLING POLICY SENSITIVITY")
print("============================================================")
print(display.to_string(index=False))

print("\nSaved:")
print(outdir / "sampling_policy_sensitivity_raw.csv")
print(outdir / "sampling_policy_sensitivity_display.csv")
