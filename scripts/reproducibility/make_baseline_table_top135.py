import pandas as pd
import re
from pathlib import Path

# ------------------------------------------------------------
# Locate metric audit CSV
# ------------------------------------------------------------
candidates = [
    Path("metric_audit_brier_distance_powermae.csv"),
    Path("/path/to/BeamGuard_cache/results/publication_evidence_v1/reports/metric_audit_brier_distance_powermae.csv"),
]

csv_path = None
for p in candidates:
    if p.exists() and p.stat().st_size > 0:
        csv_path = p
        break

if csv_path is None:
    raise FileNotFoundError(
        "Could not find metric_audit_brier_distance_powermae.csv. Checked:\n"
        + "\n".join(str(p) for p in candidates)
    )

df = pd.read_csv(csv_path)
print(f"Loaded: {csv_path}")
print(f"Rows: {len(df)}")

for c in ["top1", "top3", "top5", "nll", "ece"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")


def fmt(x):
    return f"{float(x):.3f}"


# ------------------------------------------------------------
# Helper: get direct baseline metric row
# ------------------------------------------------------------
def get_baseline(folder):
    m = (
        df["source_file"].str.contains(f"/results/baselines/{folder}/predictor_metrics.json", regex=False, na=False)
    )
    rows = df[m].copy()
    if rows.empty:
        raise RuntimeError(f"Could not find baseline metrics for: {folder}")
    return rows.iloc[0]


# ------------------------------------------------------------
# Helper: extract Stage-5 full-hybrid rows
# ------------------------------------------------------------
def extract_meta(exp):
    exp = str(exp)
    out = {}
    m = re.search(r"modalities=([^|]+)", exp)
    if m:
        out["modalities"] = m.group(1).strip()
    m = re.search(r"__L=(\d+)__", exp)
    if m:
        out["L"] = int(m.group(1))
    m = re.search(r"seed=(\d+)", exp)
    if m:
        out["seed"] = int(m.group(1))
    return out


stage5 = df[
    df["source_file"].str.contains(
        "stage5_multiseed_budget_sweep_merged__suite_summary.csv",
        regex=False,
        na=False,
    )
].copy()

meta = stage5["experiment"].apply(extract_meta)
stage5["modalities"] = meta.apply(lambda x: x.get("modalities"))
stage5["L"] = meta.apply(lambda x: x.get("L"))

def get_stage5_mean(modalities, L):
    rows = stage5[(stage5["modalities"] == modalities) & (stage5["L"] == L)].copy()
    if rows.empty:
        raise RuntimeError(f"Could not find Stage-5 rows for modalities={modalities}, L={L}")
    return rows[["top1", "top3", "top5", "nll", "ece"]].mean()


# ------------------------------------------------------------
# Build table rows
# ------------------------------------------------------------
rows = []

def add_row(model, inp, L, source):
    if isinstance(source, pd.Series):
        vals = source
    else:
        vals = source
    rows.append({
        "Model": model,
        "Input": inp,
        "L": L,
        "Top-1": fmt(vals["top1"]),
        "Top-3": fmt(vals["top3"]),
        "Top-5": fmt(vals["top5"]),
        "NLL": fmt(vals["nll"]),
        "ECE": fmt(vals["ece"]),
    })

add_row("Persistence", "Beam history", "--", get_baseline("last_beam_persistence"))
add_row("Sensor CNN", "C+R+Lid+G", "0", get_baseline("sensor_only_temporal_cnn"))
add_row("Pwr MLP", "Pwr", "16", get_baseline("power_only_mlp_L16"))
add_row("Pwr MLP", "Pwr", "64", get_baseline("power_only_mlp_L64"))
add_row("GPS+Pwr GRU", "GPS+Pwr", "16", get_baseline("gps_power_gru_L16"))
add_row("GPS+Pwr GRU", "GPS+Pwr", "64", get_baseline("gps_power_gru_L64"))
add_row("GPS+Pwr LSTM", "GPS+Pwr", "16", get_baseline("gps_power_lstm_L16"))
add_row("GPS+Pwr LSTM", "GPS+Pwr", "64", get_baseline("gps_power_lstm_L64"))
add_row("GPS+Pwr CNN", "GPS+Pwr", "64", get_baseline("gps_power_temporal_cnn_L64"))
add_row("BeamGuard GPS+Pwr", "GPS+Pwr", "64", get_baseline("beamguard_gps_power_L64"))

add_row(
    "BeamGuard full hybrid",
    "C+R+Lid+G+Pwr",
    "16",
    get_stage5_mean("image+radar+lidar+gps+power", 16),
)
add_row(
    "BeamGuard full hybrid",
    "C+R+Lid+G+Pwr",
    "64",
    get_stage5_mean("image+radar+lidar+gps+power", 64),
)

out = pd.DataFrame(rows)

print("\n============================================================")
print("UPDATED BASELINE TABLE WITH TOP-1 / TOP-3 / TOP-5")
print("============================================================")
print(out.to_string(index=False))

out.to_csv("baseline_table_top135_values.csv", index=False)

# ------------------------------------------------------------
# Save a LaTeX helper table without bolding.
# Add bolding manually in the manuscript for BeamGuard GPS+Pwr.
# ------------------------------------------------------------
latex = out.to_latex(index=False, escape=False)
Path("baseline_table_top135_values.tex").write_text(latex)

print("\nSaved:")
print("baseline_table_top135_values.csv")
print("baseline_table_top135_values.tex")
