import pandas as pd
from pathlib import Path

p = Path("/path/to/BeamGuard_cache/results/stage8_heldout_s31_s34_merged/suite_summary.csv")
if not p.exists():
    raise FileNotFoundError(p)

df = pd.read_csv(p)

def find_col(candidates):
    for c in candidates:
        if c in df.columns:
            return c
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    return None

top1 = find_col(["test_calibrated.top1", "test_selected.top1", "top1", "predictor_top1"])
top3 = find_col(["test_calibrated.top3", "test_selected.top3", "top3", "predictor_top3"])
top5 = find_col(["test_calibrated.top5", "test_selected.top5", "top5", "predictor_top5"])
outage = find_col(["planner_outage", "outage", "planner_outage_prob"])
gain = find_col(["planner_gain_ratio", "gain_ratio"])

needed = {"Top-1": top1, "Top-3": top3, "Top-5": top5, "P_out": outage, "R_gain": gain}
missing = [k for k, v in needed.items() if v is None]
if missing:
    print("Missing metric columns:", missing)
    print("Available columns:")
    for c in df.columns:
        print(" ", c)
    raise SystemExit(1)

for c in [top1, top3, top5, outage, gain]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

def target_from_protocol(p):
    p = str(p)
    if "31" in p:
        return "S31"
    if "34" in p:
        return "S34"
    return p

def pretty_mod(s):
    return {
        "image+radar+lidar+gps": "C+R+Lid+G",
        "gps+power": "G+Pwr",
        "gps+lidar+power": "G+Lid+Pwr",
        "image+radar+lidar+gps+power": "C+R+Lid+G+Pwr",
    }.get(str(s), str(s))

df["Target"] = df["protocol"].map(target_from_protocol)
df["Regime"] = df["modalities"].map(pretty_mod)

agg = (
    df.groupby(["Target", "Regime", "power_budget_L"], dropna=False)
    .agg(
        top1_mean=(top1, "mean"),
        top1_std=(top1, "std"),
        top3_mean=(top3, "mean"),
        top3_std=(top3, "std"),
        top5_mean=(top5, "mean"),
        top5_std=(top5, "std"),
        out_mean=(outage, "mean"),
        out_std=(outage, "std"),
        gain_mean=(gain, "mean"),
        gain_std=(gain, "std"),
        seeds=("seed", "count"),
    )
    .reset_index()
)

target_order = {"S31": 0, "S34": 1}
regime_order = {
    "C+R+Lid+G": 0,
    "G+Pwr": 1,
    "G+Lid+Pwr": 2,
    "C+R+Lid+G+Pwr": 3,
}

agg["target_order"] = agg["Target"].map(target_order).fillna(99)
agg["regime_order"] = agg["Regime"].map(regime_order).fillna(99)
agg = agg.sort_values(["target_order", "regime_order", "power_budget_L"]).reset_index(drop=True)

def fmt(m, s):
    return f"{m:.4f} ± {s:.4f}"

display = pd.DataFrame({
    "Target": agg["Target"],
    "Regime": agg["Regime"],
    "L": agg["power_budget_L"].astype(int),
    "Top-1": [fmt(m, s) for m, s in zip(agg["top1_mean"], agg["top1_std"])],
    "Top-3": [fmt(m, s) for m, s in zip(agg["top3_mean"], agg["top3_std"])],
    "Top-5": [fmt(m, s) for m, s in zip(agg["top5_mean"], agg["top5_std"])],
    "P_out": [fmt(m, s) for m, s in zip(agg["out_mean"], agg["out_std"])],
    "R_gain": [fmt(m, s) for m, s in zip(agg["gain_mean"], agg["gain_std"])],
    "Seeds": agg["seeds"],
})

out_dir = Path("/path/to/BeamGuard_cache/results/stage8_heldout_s31_s34_merged")
display.to_csv(out_dir / "heldout_s31_s34_display.csv", index=False)
agg.to_csv(out_dir / "heldout_s31_s34_raw.csv", index=False)

print("\n============================================================")
print("HELD-OUT S31/S34 DISPLAY TABLE")
print("============================================================")
print(display.to_string(index=False))

print("\nSaved:")
print(out_dir / "heldout_s31_s34_display.csv")
print(out_dir / "heldout_s31_s34_raw.csv")
