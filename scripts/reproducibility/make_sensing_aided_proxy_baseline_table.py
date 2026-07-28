import pandas as pd
from pathlib import Path

p = Path("/path/to/BeamGuard_cache/results/stage9_sensing_aided_proxy_baselines_merged/suite_summary.csv")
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
nll = find_col(["test_calibrated.nll", "test_selected.nll", "nll"])
ece = find_col(["test_calibrated.ece", "test_selected.ece", "ece"])
outage = find_col(["planner_outage", "outage", "planner_outage_prob"])
gain = find_col(["planner_gain_ratio", "gain_ratio"])

needed = {"Top-1": top1, "Top-3": top3, "Top-5": top5, "NLL": nll, "ECE": ece}
missing = [k for k,v in needed.items() if v is None]
if missing:
    print("Missing metric columns:", missing)
    print("Available columns:")
    for c in df.columns:
        print(" ", c)
    raise SystemExit(1)

for c in [top1, top3, top5, nll, ece]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

for c in [outage, gain]:
    if c is not None:
        df[c] = pd.to_numeric(df[c], errors="coerce")

def pretty_mod(s):
    return {
        "image+gps": "C+G",
        "lidar+gps": "Lid+G",
    }.get(str(s), str(s))

df["Input"] = df["modalities"].map(pretty_mod)

agg_dict = {
    "top1_mean": (top1, "mean"),
    "top1_std": (top1, "std"),
    "top3_mean": (top3, "mean"),
    "top3_std": (top3, "std"),
    "top5_mean": (top5, "mean"),
    "top5_std": (top5, "std"),
    "nll_mean": (nll, "mean"),
    "nll_std": (nll, "std"),
    "ece_mean": (ece, "mean"),
    "ece_std": (ece, "std"),
    "seeds": ("seed", "count"),
}

if outage is not None:
    agg_dict["out_mean"] = (outage, "mean")
    agg_dict["out_std"] = (outage, "std")
if gain is not None:
    agg_dict["gain_mean"] = (gain, "mean")
    agg_dict["gain_std"] = (gain, "std")

agg = df.groupby(["Input", "power_budget_L"], dropna=False).agg(**agg_dict).reset_index()

order = {"C+G": 0, "Lid+G": 1}
agg["order"] = agg["Input"].map(order).fillna(99)
agg = agg.sort_values(["order", "power_budget_L"]).drop(columns=["order"]).reset_index(drop=True)

def fmt(m, s):
    return f"{m:.4f} ± {s:.4f}"

display = pd.DataFrame({
    "Model": ["Vision-position proxy" if x == "C+G" else "LiDAR-position proxy" for x in agg["Input"]],
    "Input": agg["Input"],
    "L": agg["power_budget_L"].astype(int),
    "Top-1": [fmt(m, s) for m, s in zip(agg["top1_mean"], agg["top1_std"])],
    "Top-3": [fmt(m, s) for m, s in zip(agg["top3_mean"], agg["top3_std"])],
    "Top-5": [fmt(m, s) for m, s in zip(agg["top5_mean"], agg["top5_std"])],
    "NLL": [fmt(m, s) for m, s in zip(agg["nll_mean"], agg["nll_std"])],
    "ECE": [fmt(m, s) for m, s in zip(agg["ece_mean"], agg["ece_std"])],
    "Seeds": agg["seeds"],
})

if "out_mean" in agg.columns:
    display["P_out"] = [fmt(m, s) for m, s in zip(agg["out_mean"], agg["out_std"])]
if "gain_mean" in agg.columns:
    display["R_gain"] = [fmt(m, s) for m, s in zip(agg["gain_mean"], agg["gain_std"])]

out_dir = Path("/path/to/BeamGuard_cache/results/stage9_sensing_aided_proxy_baselines_merged")
display.to_csv(out_dir / "sensing_aided_proxy_baselines_display.csv", index=False)
agg.to_csv(out_dir / "sensing_aided_proxy_baselines_raw.csv", index=False)

print("\n============================================================")
print("SENSING-AIDED PROXY BASELINE DISPLAY")
print("============================================================")
print(display.to_string(index=False))

print("\nSaved:")
print(out_dir / "sensing_aided_proxy_baselines_display.csv")
print(out_dir / "sensing_aided_proxy_baselines_raw.csv")
