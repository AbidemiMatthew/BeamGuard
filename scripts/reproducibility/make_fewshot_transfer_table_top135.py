import pandas as pd
from pathlib import Path

# ------------------------------------------------------------
# Locate Stage-6 final summary
# ------------------------------------------------------------
candidates = [
    Path("/path/to/BeamGuard_cache/results/stage6_transfer_fewshot_final/suite_summary.csv"),
    Path("/path/to/BeamGuard_cache/results/publication_evidence_v1/summaries/stage6_transfer_fewshot_final__suite_summary.csv"),
]

csv_path = None
for p in candidates:
    if p.exists() and p.stat().st_size > 0:
        csv_path = p
        break

if csv_path is None:
    raise FileNotFoundError(
        "Could not find Stage-6 final summary. Checked:\n"
        + "\n".join(str(p) for p in candidates)
    )

df = pd.read_csv(csv_path)
print(f"Loaded: {csv_path}")
print(f"Rows: {len(df)}")

# ------------------------------------------------------------
# Robust metric-column discovery
# Prefer calibrated/selected test metrics for Top-1/Top-3/Top-5.
# ------------------------------------------------------------
def find_col(candidates):
    for c in candidates:
        if c in df.columns:
            return c
    lower_map = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None

top1_col = find_col([
    "test_calibrated.top1",
    "test_selected.top1",
    "test_auto.top1",
    "test_uncalibrated.top1",
    "predictor_top1_step1",
    "predictor_top1",
    "top1",
])

top3_col = find_col([
    "test_calibrated.top3",
    "test_selected.top3",
    "test_auto.top3",
    "test_uncalibrated.top3",
    "predictor_top3_step1",
    "predictor_top3",
    "top3",
])

top5_col = find_col([
    "test_calibrated.top5",
    "test_selected.top5",
    "test_auto.top5",
    "test_uncalibrated.top5",
    "predictor_top5_step1",
    "predictor_top5",
    "top5",
])

outage_col = find_col([
    "planner_outage",
    "outage",
    "planner_outage_prob",
    "test_planner.outage",
])

gain_col = find_col([
    "planner_gain_ratio",
    "gain_ratio",
    "planner_gain",
    "test_planner.gain_ratio",
])

needed = {
    "Top-1": top1_col,
    "Top-3": top3_col,
    "Top-5": top5_col,
    "Outage": outage_col,
    "Gain": gain_col,
}

print("\nDetected metric columns:")
for k, v in needed.items():
    print(f"  {k}: {v}")

missing = [k for k, v in needed.items() if v is None]
if missing:
    print("\nERROR: Missing metric columns:", missing)
    print("\nAvailable columns are:")
    for c in df.columns:
        print(" ", c)
    raise SystemExit(1)

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def norm_shot(x):
    if x is None:
        return "None"
    try:
        if pd.isna(x):
            return "None"
    except TypeError:
        pass
    s = str(x).strip()
    if s.lower() in {"none", "nan", ""}:
        return "None"
    return f"{float(s):.2f}"

def pretty_modality(s):
    mapping = {
        "image+radar+lidar+gps": "C+R+Lid+G",
        "gps+lidar+power": "G+Lid+Pwr",
        "image+radar+lidar+gps+power": "C+R+Lid+G+Pwr",
    }
    return mapping.get(str(s), str(s))

def direction_from_protocol(p):
    p = str(p)
    if "32_to_33" in p:
        return "S32→S33"
    if "33_to_32" in p:
        return "S33→S32"
    return p

def setting_from_row(r):
    protocol = str(r["protocol"])
    if protocol.startswith("zero_shot"):
        return "Zero-shot"
    if protocol.startswith("few_shot"):
        frac = norm_shot(r["target_shot_frac"])
        pct = int(round(float(frac) * 100))
        return f"Few-shot {pct}%"
    return protocol

def fmt_mean_std(mean, std, digits=4):
    if pd.isna(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"

# ------------------------------------------------------------
# Filter to zero-shot and 20% few-shot rows
# ------------------------------------------------------------
df["shot_norm"] = df["target_shot_frac"].map(norm_shot)
df["direction"] = df["protocol"].map(direction_from_protocol)
df["setting"] = df.apply(setting_from_row, axis=1)
df["regime"] = df["modalities"].map(pretty_modality)

valid_modalities = [
    "gps+lidar+power",
    "image+radar+lidar+gps+power",
]

paper_rows = df[
    (
        df["protocol"].isin(["zero_shot_32_to_33", "zero_shot_33_to_32"])
        | (
            df["protocol"].isin(["few_shot_32_to_33", "few_shot_33_to_32"])
            & (df["shot_norm"] == "0.20")
        )
    )
    & df["modalities"].isin(valid_modalities)
    & (df["power_budget_L"].astype(int) == 64)
].copy()

if paper_rows.empty:
    raise RuntimeError("No zero-shot / 20% few-shot rows found. Check Stage-6 summary.")

for c in [top1_col, top3_col, top5_col, outage_col, gain_col]:
    paper_rows[c] = pd.to_numeric(paper_rows[c], errors="coerce")

# ------------------------------------------------------------
# Report seed coverage
# ------------------------------------------------------------
seed_check = (
    paper_rows
    .groupby(["direction", "regime", "setting"])["seed"]
    .apply(lambda x: sorted(set(map(int, x))))
    .reset_index(name="seeds_used")
)

print("\nSeed coverage by row:")
print(seed_check.to_string(index=False))

# ------------------------------------------------------------
# Aggregate
# ------------------------------------------------------------
group_cols = ["direction", "regime", "setting"]

agg = (
    paper_rows
    .groupby(group_cols, dropna=False)
    .agg(
        top1_mean=(top1_col, "mean"),
        top1_std=(top1_col, "std"),
        top3_mean=(top3_col, "mean"),
        top3_std=(top3_col, "std"),
        top5_mean=(top5_col, "mean"),
        top5_std=(top5_col, "std"),
        outage_mean=(outage_col, "mean"),
        outage_std=(outage_col, "std"),
        gain_mean=(gain_col, "mean"),
        gain_std=(gain_col, "std"),
        seeds=("seed", "count"),
    )
    .reset_index()
)

direction_order = {"S32→S33": 0, "S33→S32": 1}
regime_order = {"G+Lid+Pwr": 0, "C+R+Lid+G+Pwr": 1}
setting_order = {"Zero-shot": 0, "Few-shot 20%": 1}

agg["direction_order"] = agg["direction"].map(direction_order).fillna(99)
agg["regime_order"] = agg["regime"].map(regime_order).fillna(99)
agg["setting_order"] = agg["setting"].map(setting_order).fillna(99)

agg = agg.sort_values(["direction_order", "regime_order", "setting_order"]).reset_index(drop=True)

display = pd.DataFrame({
    "Direction": agg["direction"],
    "Regime": agg["regime"],
    "Setting": agg["setting"],
    "Seeds": agg["seeds"],
    "Top-1 ↑": [fmt_mean_std(m, s) for m, s in zip(agg["top1_mean"], agg["top1_std"])],
    "Top-3 ↑": [fmt_mean_std(m, s) for m, s in zip(agg["top3_mean"], agg["top3_std"])],
    "Top-5 ↑": [fmt_mean_std(m, s) for m, s in zip(agg["top5_mean"], agg["top5_std"])],
    "P_out ↓": [fmt_mean_std(m, s) for m, s in zip(agg["outage_mean"], agg["outage_std"])],
    "R_gain ↑": [fmt_mean_std(m, s) for m, s in zip(agg["gain_mean"], agg["gain_std"])],
})

print("\n============================================================")
print("FEW-SHOT TRANSFER TABLE: ZERO-SHOT VS 20% FEW-SHOT")
print("WITH TOP-1 / TOP-3 / TOP-5")
print("============================================================")
print(display.to_string(index=False))

# ------------------------------------------------------------
# Save outputs
# ------------------------------------------------------------
agg.to_csv("fewshot_transfer_zero_vs_20_top135_raw.csv", index=False)
display.to_csv("fewshot_transfer_zero_vs_20_top135_display.csv", index=False)

latex = display.drop(columns=["Seeds"]).to_latex(index=False, escape=False)
Path("fewshot_transfer_zero_vs_20_top135.tex").write_text(latex)

print("\nSaved:")
print("fewshot_transfer_zero_vs_20_top135_raw.csv")
print("fewshot_transfer_zero_vs_20_top135_display.csv")
print("fewshot_transfer_zero_vs_20_top135.tex")
